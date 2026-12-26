"""Real-time streaming benchmark of every rep counter on MM-Fit.

Stage ``tune`` chooses everything on the tuning workouts only: signal-processing parameters under
streaming conditions (train + val), IMU-RepNet post-processing, seed and variant (val), and the
activity gates. It writes selection.json. Stage ``eval`` replays the held-out workouts causally,
once, with that selection frozen:

  * Protocol A, set-gated: each set is streamed from its labelled start to its labelled end;
  * Protocol B, continuous: whole sessions are streamed and each method finds the sets itself.

Writes selection.json, tuning.csv, per_set_protocol_{a,b}.csv, per_seed.csv, per_hop_counts.csv.gz,
false_alarms.csv, summary.csv, stats.json, compute.csv and report.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from repcount.config import REPO_ROOT, load_config, load_repnet_config
from repcount.data.mmfit import MMFitSet, load_labels, session_imu, session_sets
from repcount.eval.methods import (
    band_key,
    build_combos,
    fmt_table,
    metrics_by,
    predict,
    wilcoxon_vs,
    with_overrides,
)
from repcount.eval.metrics import bootstrap_by_subject, count_metrics
from repcount.repnet.infer import (
    ReplayOutput,
    RepNetStreamer,
    TokenAggregator,
    aggregate_upto,
    hybrid_count,
    hybrid_trace,
    infer_spec,
    replay_model,
    running_counts,
    to_int_count,
)
from repcount.repnet.model import IMURepNet
from repcount.repnet.train import build_model, pick_device
from repcount.signal.period import local_period_tsm
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import IMU_IDX, preprocess_recording
from repcount.stream.adapters import BatchAdapter, ConstantCounter, buffer_count
from repcount.stream.gate import Segment, acf_gate, activity_scores, causal_gate_signal, periodicity_gate
from repcount.stream.metrics import (
    SetSpan,
    attribute_segments,
    downward_revisions,
    rep_update_delays,
    running_error_at,
)
from repcount.stream.simulator import replay
from repcount.viz.plots import plot_heatmap

NAMES = {
    "B0": "B0 constant (train median)",
    "B1": "B1 naive peaks",
    "B2": "B2 spectral count",
    "B3": "B3 moving average",
    "B4": "B4 reference counter",
    "S1-v1": "S1 v1",
    "S1-v1-tuned": "S1 v1 re-tuned",
    "S1-v2": "S1 v2",
    "S1-v2-TSM": "S1 v2 + self-similarity period (no training)",
    "RepNet-noTSM": "1D-CNN, no self-similarity (ablation)",
    "RepNet-noSynth": "IMU-RepNet, no synthetic data (ablation)",
    "RepNet": "IMU-RepNet (density sum)",
    "RepNet+S1": "IMU-RepNet + Stage 1 peaks",
}
METHODS = list(NAMES)
BATCH = ["B1", "B2", "B3", "B4", "S1-v1", "S1-v1-tuned", "S1-v2", "S1-v2-TSM"]
VARIANT = {"repnet": "RepNet", "no_tsm": "RepNet-noTSM", "no_synth": "RepNet-noSynth"}


@dataclass
class SetStream:
    workout: str
    device: str
    set_id: int
    exercise: str
    reps: int
    raw: np.ndarray


def iter_streams(wid: str, cfg: dict[str, Any]):
    """``(device, x, sets)`` of every watch of one workout."""
    d = cfg["data"]
    fs, root = d["fs"], Path(cfg["paths"]["root"])
    labels = load_labels(root, wid)
    for device in d["devices"]:
        loaded = session_imu(root, wid, device, fs)
        if loaded is not None:
            frame, x = loaded
            yield device, x, session_sets(labels, frame, wid, int(d["min_set_seconds"] * fs))


def load_set_streams(wids: list[str], cfg: dict[str, Any], limit: int | None = None) -> list[SetStream]:
    out = []
    for wid in wids:
        for device, x, sets in iter_streams(wid, cfg):
            out += [SetStream(wid, device, s.set_id, s.exercise, s.reps, x[s.start : s.stop])
                    for s in (sets[:limit] if limit else sets)]
    return out


def same_hand(s: SetStream, cfg: dict[str, Any]) -> bool:
    return s.exercise not in cfg["data"]["other_hand_exercises"]


# ------------------------------------------------------------------------------------- tuning
def tune_task(wid: str, cfg: dict[str, Any], combos: list[tuple[str, dict, dict]], limit: int | None) -> tuple[list[dict], np.ndarray]:
    """Final streaming count of every combo on one workout's sets, with buffer-only preprocessing."""
    fs = cfg["data"]["fs"]
    rows, preds = [], []
    for device, x, sets in iter_streams(wid, cfg):
        for s in sets[:limit] if limit else sets:
            raw = x[s.start : s.stop]
            pre: dict[tuple, np.ndarray] = {}
            periods: dict[tuple, np.ndarray] = {}
            row = []
            for method, _, p in combos:
                key = band_key(method, p)
                if key is not None and key not in pre:
                    pre[key] = preprocess_recording(raw, np.zeros(len(raw)), fs, {"signal": p}, mask=None)
                pi = pre[key] if key is not None else None
                if method == "S1-v2-TSM":  # the period only depends on the dominance ratio
                    k2 = (key, p["period"]["dominance_ratio"])
                    if k2 not in periods:
                        periods[k2] = local_period_tsm(pi[:, IMU_IDX], fs, p["period"])[0]
                    row.append(len(run_stage1(pi, fs, {"signal": p}, period_override=periods[k2]).cand))
                else:
                    row.append(predict(method, p, raw, pi, fs))
            preds.append(row)
            rows.append({"workout": wid, "device": device, "set_id": s.set_id, "exercise": s.exercise, "reps": s.reps})
    return rows, np.array(preds, dtype=int).reshape(len(rows), len(combos))


def tune_batch_methods(cfg: dict[str, Any], v1: dict[str, Any], workers: int, wids: list[str], limit: int | None) -> dict[str, Any]:
    """Grid search of the signal-processing methods under streaming conditions."""
    tsm_base = with_overrides(cfg["signal"], {"period.method": "tsm", "period.tsm": cfg["tsm_period"]})
    c = {**cfg, "tuning": {**cfg["tuning"], "grids": {**cfg["tuning"]["grids"], **cfg["tuning_extra"]}}}
    combos = build_combos(c, v1, extra_bases={"S1-v2-TSM": tsm_base})
    print(f"tuning {len(combos)} combinations on {len(wids)} workouts", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(tune_task, wids, itertools.repeat(cfg), itertools.repeat(combos), itertools.repeat(limit)))
    sets = pd.DataFrame([r for rows, _ in res for r in rows])
    preds = np.vstack([p for _, p in res])
    keep = (~sets["exercise"].isin(cfg["data"]["other_hand_exercises"])).to_numpy()
    reps = sets.loc[keep, "reps"].to_numpy()
    table = pd.DataFrame([{"method": m, "overrides": json.dumps(o), "col": k, **count_metrics(reps, preds[keep, k])}
                          for k, (m, o, _) in enumerate(combos)])
    best = {m: int(g.sort_values(["MAE", "Exact"], ascending=[True, False], kind="stable").iloc[0]["col"])
            for m, g in table.groupby("method", sort=False)}
    chosen = {m: {"overrides": combos[k][1], "params": combos[k][2], "tune_MAE": float(table.loc[table.col == k, "MAE"].iloc[0])}
              for m, k in best.items()}
    return {"constant": int(np.median(reps)), "methods": chosen, "table": table.drop(columns="col")}


def load_model(cfg: dict[str, Any], train_run: str, variant: str, seed: int, device: str) -> IMURepNet:
    use_tsm = cfg["repnet"]["train"]["variants"][variant]["use_tsm"]
    path = cfg["paths"]["results_dir"] / train_run / "models" / f"{variant}-seed{seed}.pt"
    model = build_model(cfg, use_tsm)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def choose_post(outs: list[ReplayOutput], reps: np.ndarray, cfg: dict[str, Any]) -> dict[str, float]:
    """Periodicity threshold and rounding offset with the lowest validation MAE (ties: higher exact)."""
    spec = infer_spec(cfg)
    post = cfg["repnet"]["post"]
    best: tuple | None = None
    for theta in post["theta"]:
        finals = np.array([running_counts(o, spec, theta)[-1] for o in outs])
        for offset in post["offset"]:
            m = count_metrics(reps, np.floor(finals + offset))
            key = (m["MAE"], -m["Exact"], theta, offset)
            if best is None or key < best:
                best = key
    return {"val_MAE": best[0], "val_Exact": -best[1], "theta": best[2], "offset": best[3]}


def hybrid_grid_task(args: tuple) -> list[int]:
    raw, period, dt, fs, signals = args
    return [hybrid_count(raw, period, dt, fs, s) for s in signals]


def choose_hybrid(outs: list[ReplayOutput], streams: list[SetStream], cfg: dict[str, Any], base: dict[str, Any], workers: int) -> dict[str, Any]:
    """Peak-rule parameters of IMU-RepNet+S1 with the lowest validation MAE."""
    spec = infer_spec(cfg)
    space = cfg["repnet"]["post"]["hybrid_grid"]
    grid = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    signals = [with_overrides(base, o) for o in grid]
    tasks = [(s.raw, aggregate_upto(o, len(o.ends) - 1, spec).period_s(), spec.token_dt, cfg["data"]["fs"], signals)
             for s, o in zip(streams, outs)]
    with ProcessPoolExecutor(workers) as ex:
        counts = np.array(list(ex.map(hybrid_grid_task, tasks, chunksize=8)))
    reps = np.array([s.reps for s in streams])
    ms = [count_metrics(reps, counts[:, k]) for k in range(len(grid))]
    k = min(range(len(grid)), key=lambda i: (ms[i]["MAE"], -ms[i]["Exact"]))
    return {"overrides": grid[k], "val_MAE": ms[k]["MAE"], "val_Exact": ms[k]["Exact"]}


def segments_objective(rows: list[dict], fa_reps: float, rest_min: float, fa_weight: float) -> float:
    err = np.array([abs(r["pred"] - r["reps"]) for r in rows if r["same_hand"]])
    return float(err.mean() + fa_weight * fa_reps / max(rest_min, 1e-6))


def set_spans(sets: list[MMFitSet]) -> list[SetSpan]:
    return [SetSpan(s.set_id, s.start, s.stop) for s in sets]


def score_segments(segs: list[Segment], counts: list[int], sets: list[MMFitSet], n_raw: int, fs: float, others: list[str]) -> tuple[list[dict], dict[str, float]]:
    """Per-set predictions and false alarms of one stream, given each segment's count."""
    att = attribute_segments(segs, set_spans(sets))
    rows = []
    for s in sets:
        got = att.by_set[s.set_id]
        rows.append({"set_id": s.set_id, "exercise": s.exercise, "reps": s.reps, "seconds": s.n_samples / fs,
                     "pred": int(sum(counts[k] for k in got)), "detected": len(got) > 0,
                     "covered": att.set_covered[s.set_id], "same_hand": s.exercise not in others})
    in_set = sum(s.n_samples for s in sets)
    fa = {"fa_reps": float(sum(counts[k] for k in att.unattributed)), "rest_min": (n_raw - in_set) / fs / 60.0,
          "n_segments": len(segs), "n_precise": int(sum(att.segment_precise)),
          "n_sets": len(sets), "n_recalled": int(sum(att.set_covered[s.set_id] >= 0.5 for s in sets))}
    return rows, fa


def gate_points(g: dict[str, Any]) -> list[dict[str, float]]:
    return [dict(zip(g["grid"], v)) for v in itertools.product(*g["grid"].values())]


def gate_tune_task(wid: str, cfg: dict[str, Any], s1: dict[str, Any], limit: int | None) -> list[tuple[list[dict], float, float]]:
    """Per grid point: per-set predictions, false-alarm reps and rest minutes of this workout, with S1 v2 counting."""
    g = cfg["stream"]["gate"]
    fs = cfg["data"]["fs"]
    others = cfg["data"]["other_hand_exercises"]
    points = gate_points(g)
    agg: list[tuple[list[dict], float, float]] = [([], 0.0, 0.0) for _ in points]
    for _, x, sets in iter_streams(wid, cfg):
        if limit:
            x = x[: limit * int(60 * fs)]
            sets = [s for s in sets if s.stop <= len(x)]
        xg = causal_gate_signal(x, fs, g)
        scores = {r: activity_scores(xg, g, cfg["signal"]["period"]["lag_range_s"], r) for r in g["grid"]["min_rms"]}
        cache: dict[tuple[int, int], int] = {}
        for k, pt in enumerate(points):
            score, ends = scores[pt["min_rms"]]
            segs = acf_gate(score, ends, g, pt["on_thresh"], pt["backfill_s"], pt["tail_s"], fs, len(x))
            counts = []
            for seg in segs:
                key = (seg.start, seg.stop)
                if key not in cache:
                    cache[key] = buffer_count("S1-v2", s1, x[seg.start : seg.stop], fs)
                counts.append(cache[key])
            rows, fa = score_segments(segs, counts, sets, len(x), fs, others)
            agg[k] = (agg[k][0] + rows, agg[k][1] + fa["fa_reps"], agg[k][2] + fa["rest_min"])
    return agg


def tune_gate(cfg: dict[str, Any], s1: dict[str, Any], wids: list[str], workers: int, limit: int | None) -> dict[str, Any]:
    g = cfg["stream"]["gate"]
    points = gate_points(g)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(gate_tune_task, wids, itertools.repeat(cfg), itertools.repeat(s1), itertools.repeat(limit)))
    scored = []
    for k, pt in enumerate(points):
        rows = [r for w in res for r in w[k][0]]
        fa, rest = sum(w[k][1] for w in res), sum(w[k][2] for w in res)
        scored.append({**pt, "objective": segments_objective(rows, fa, rest, g["fa_weight"]), "fa_per_min": fa / max(rest, 1e-6)})
    return min(scored, key=lambda s: s["objective"])


def repnet_session_segments(out: ReplayOutput, spec, fs: float, g: dict[str, Any], pt: dict[str, float], n_raw: int) -> list[Segment]:
    ends_raw = out.ends[out.ran] * spec.step
    p_recent = out.p[:, -g["gate_tokens"] :].mean(axis=1)
    return periodicity_gate(p_recent, ends_raw, g, pt["on_thresh"], pt["backfill_s"], pt["tail_s"], fs, n_raw)


def segment_aggregator(out: ReplayOutput, seg: Segment, spec) -> tuple[TokenAggregator, int, int]:
    """Aggregator of the windows finished by the time the gate closed ``seg``, with the segment's token range."""
    ends_in = out.ends[out.ran]
    rate = spec.step * spec.spt
    a_tok, b_tok = seg.start // rate, seg.stop // rate
    agg = TokenAggregator(spec.token_dt)
    use = np.flatnonzero((ends_in * spec.step <= seg.decided) & (ends_in // spec.spt > a_tok))
    for k in use:
        agg.add(int(ends_in[k]) // spec.spt, out.p[k], out.rate[k])
    if len(agg.n) < b_tok:  # no window reached the end of the segment
        agg.add(b_tok, np.zeros(0), np.zeros(0))
    return agg, a_tok, b_tok


def tune_repnet_gate(cfg: dict[str, Any], sessions: list[tuple], outs: list[ReplayOutput], post: dict[str, float]) -> dict[str, Any]:
    """Periodicity-gate thresholds on the validation sessions, with the density-sum count."""
    g, fs, others = cfg["stream"]["repnet_gate"], cfg["data"]["fs"], cfg["data"]["other_hand_exercises"]
    spec = infer_spec(cfg)
    scored = []
    for pt in gate_points(g):
        rows, fa, rest = [], 0.0, 0.0
        for (_, _, x, sets), out in zip(sessions, outs):
            segs = repnet_session_segments(out, spec, fs, g, pt, len(x))
            counts = []
            for seg in segs:
                agg, a, b = segment_aggregator(out, seg, spec)
                counts.append(to_int_count(agg.count(post["theta"], a, b), post["offset"]))
            r, f = score_segments(segs, counts, sets, len(x), fs, others)
            rows += r
            fa, rest = fa + f["fa_reps"], rest + f["rest_min"]
        scored.append({**pt, "objective": segments_objective(rows, fa, rest, cfg["stream"]["gate"]["fa_weight"]),
                       "fa_per_min": fa / max(rest, 1e-6)})
    return min(scored, key=lambda s: s["objective"])


def stage_tune(cfg: dict[str, Any], run_dir: Path, train_run: str, workers: int, device: str, limit: int | None) -> dict[str, Any]:
    d, t = cfg["data"], cfg["repnet"]["train"]
    v1 = load_config(cfg["paths"]["stage1_v1_config"])["signal"]
    tune_wids = [w for s in d["tune_splits"] for w in d["splits"][s]]
    if limit:
        tune_wids = tune_wids[:2]
    batch = tune_batch_methods(cfg, v1, workers, tune_wids, limit)
    batch.pop("table").to_csv(run_dir / "tuning.csv", index=False)
    s1 = batch["methods"]["S1-v2"]["params"]

    spec = infer_spec(cfg)
    hop_raw = int(round(cfg["stream"]["hop_s"] * d["fs"]))
    val_wids = d["splits"]["val"][:1] if limit else d["splits"]["val"]
    val = [s for s in load_set_streams(val_wids, cfg, limit) if same_hand(s, cfg)]
    reps = np.array([s.reps for s in val])
    repnet: dict[str, Any] = {}
    outs_by: dict[tuple[str, int], list[ReplayOutput]] = {}
    for variant in VARIANT:
        seeds = {}
        for seed in t["seeds"]:
            model = load_model(cfg, train_run, variant, seed, device)
            outs = [replay_model(model, s.raw, hop_raw, spec, device) for s in val]
            outs_by[(variant, seed)] = outs
            record = cfg["paths"]["results_dir"] / train_run / "models" / f"{variant}-seed{seed}.json"
            seeds[seed] = {**choose_post(outs, reps, cfg), "val_score": json.loads(record.read_text())["best_val_score"]}
        best = min(seeds, key=lambda k: seeds[k]["val_score"])  # the criterion that selected each checkpoint
        repnet[variant] = {"seeds": seeds, "best_seed": best}
        print(variant, json.dumps(repnet[variant]), flush=True)
    hybrid = {seed: choose_hybrid(outs_by[("repnet", seed)], val, cfg, s1, workers) for seed in t["seeds"]}
    best_seed = repnet["repnet"]["best_seed"]
    density, hyb = repnet["repnet"]["seeds"][best_seed], hybrid[best_seed]
    proposed = "RepNet" if (density["val_MAE"], -density["val_Exact"]) <= (hyb["val_MAE"], -hyb["val_Exact"]) else "RepNet+S1"

    gate = tune_gate(cfg, s1, tune_wids, workers, limit)
    model = load_model(cfg, train_run, "repnet", best_seed, device)
    sessions = [(wid, dev, x[: limit * 6000] if limit else x, [s for s in sets if not limit or s.stop <= limit * 6000])
                for wid in val_wids for dev, x, sets in iter_streams(wid, cfg)]
    outs = [replay_model(model, x, hop_raw, spec, device) for _, _, x, _ in sessions]
    rgate = tune_repnet_gate(cfg, sessions, outs, density)

    selection = {"constant": batch["constant"], "batch": batch["methods"], "repnet": repnet, "hybrid": hybrid,
                 "proposed": proposed, "gate": gate, "repnet_gate": rgate, "train_run": train_run}
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    print("proposed:", proposed, "gate:", gate, "repnet gate:", rgate, flush=True)
    return selection


# ------------------------------------------------------------------------------------- evaluation
def stream_task(wid: str, cfg: dict[str, Any], methods: list[tuple[str, dict]], constant: int, limit: int | None) -> list[dict]:
    """Protocol A for the signal-processing methods: every set of one workout, through the replay engine."""
    fs, st = cfg["data"]["fs"], cfg["stream"]
    out = []
    for device, x, sets in iter_streams(wid, cfg):
        for s in sets[:limit] if limit else sets:
            raw = x[s.start : s.stop]
            traces = {"B0": replay(ConstantCounter(constant), raw, fs, st["hop_s"])}
            for name, p in methods:
                traces[name] = replay(BatchAdapter(name, p, fs, st["min_buffer_s"]), raw, fs, st["hop_s"])
            out.append({"workout": wid, "device": device, "set_id": s.set_id, "exercise": s.exercise, "reps": s.reps,
                        "seconds": s.n_samples / fs, "t_s": traces["B0"].t_s,
                        "counts": {k: v.count for k, v in traces.items()}})
    return out


def hybrid_trace_task(args: tuple) -> np.ndarray:
    raw, out, hop_raw, spec, fs, signal_cfg, min_samples = args
    return hybrid_trace(raw, out, hop_raw, spec, fs, signal_cfg, min_samples)


def hybrid_final_task(args: tuple) -> int:
    raw, period, dt, fs, signal_cfg = args
    return hybrid_count(raw, period, dt, fs, signal_cfg)


def gate_eval_task(wid: str, cfg: dict[str, Any], methods: list[tuple[str, dict]], constant: int, pt: dict[str, float], limit: int | None) -> tuple[list[dict], list[dict]]:
    """Protocol B for the signal-processing methods on one workout."""
    g, fs, others = cfg["stream"]["gate"], cfg["data"]["fs"], cfg["data"]["other_hand_exercises"]
    set_rows, fa_rows = [], []
    for device, x, sets in iter_streams(wid, cfg):
        if limit:
            x = x[: limit * int(60 * fs)]
            sets = [s for s in sets if s.stop <= len(x)]
        score, ends = activity_scores(causal_gate_signal(x, fs, g), g, cfg["signal"]["period"]["lag_range_s"], pt["min_rms"])
        segs = acf_gate(score, ends, g, pt["on_thresh"], pt["backfill_s"], pt["tail_s"], fs, len(x))
        for name, p in [("B0", None), *methods]:
            counts = [constant if name == "B0" else buffer_count(name, p, x[s.start : s.stop], fs) for s in segs]
            rows, fa = score_segments(segs, counts, sets, len(x), fs, others)
            base = {"workout": wid, "device": device, "method": name}
            set_rows += [{**base, **r} for r in rows]
            fa_rows.append({**base, **fa})
    return set_rows, fa_rows


def eval_repnet_protocol_a(cfg: dict[str, Any], sel: dict[str, Any], streams: list[SetStream], device: str, workers: int) -> tuple[dict[str, list[np.ndarray]], list[dict]]:
    """Running counts of the best-val seed of each variant, and final counts of every seed."""
    spec = infer_spec(cfg)
    fs, st, t = cfg["data"]["fs"], cfg["stream"], cfg["repnet"]["train"]
    hop_raw, min_samples = int(round(st["hop_s"] * fs)), int(st["min_buffer_s"] * fs)
    s1 = sel["batch"]["S1-v2"]["params"]
    traces: dict[str, list[np.ndarray]] = {}
    seed_rows = []
    for variant, name in VARIANT.items():
        info = sel["repnet"][variant]
        for seed in t["seeds"]:
            post = info["seeds"][str(seed)]
            model = load_model(cfg, sel["train_run"], variant, seed, device)
            outs = [replay_model(model, s.raw, hop_raw, spec, device) for s in streams]
            finals = [running_counts(o, spec, post["theta"]) for o in outs]
            counts = [np.floor(f + post["offset"]).astype(int) for f in finals]
            seed_rows += [{"workout": s.workout, "device": s.device, "set_id": s.set_id, "exercise": s.exercise,
                           "reps": s.reps, "method": name, "seed": seed, "count": int(c[-1])}
                          for s, c in zip(streams, counts)]
            is_best = int(seed) == int(info["best_seed"])
            if is_best:
                traces[name] = counts
            if variant == "repnet":
                sig = with_overrides(s1, sel["hybrid"][str(seed)]["overrides"])
                with ProcessPoolExecutor(workers) as ex:
                    if is_best:
                        tasks = [(s.raw, o, hop_raw, spec, fs, sig, min_samples) for s, o in zip(streams, outs)]
                        trs = list(ex.map(hybrid_trace_task, tasks, chunksize=8))
                        traces["RepNet+S1"] = trs
                        finals_h = [int(tr[-1]) for tr in trs]
                    else:
                        tasks2 = [(s.raw, aggregate_upto(o, len(o.ends) - 1, spec).period_s(), spec.token_dt, fs, sig)
                                  for s, o in zip(streams, outs)]
                        finals_h = list(ex.map(hybrid_final_task, tasks2, chunksize=8))
                seed_rows += [{"workout": s.workout, "device": s.device, "set_id": s.set_id, "exercise": s.exercise,
                               "reps": s.reps, "method": "RepNet+S1", "seed": seed, "count": c}
                              for s, c in zip(streams, finals_h)]
            print(f"protocol A {name} seed {seed} done", flush=True)
    return traces, seed_rows


def eval_repnet_protocol_b(cfg: dict[str, Any], sel: dict[str, Any], wids: list[str], device: str, limit: int | None) -> tuple[list[dict], list[dict]]:
    """Protocol B for IMU-RepNet (best-val seed): density sum and Stage 1 peaks with the learned period."""
    spec = infer_spec(cfg)
    fs, st, others = cfg["data"]["fs"], cfg["stream"], cfg["data"]["other_hand_exercises"]
    hop_raw = int(round(st["hop_s"] * fs))
    seed = sel["repnet"]["repnet"]["best_seed"]
    post = sel["repnet"]["repnet"]["seeds"][str(seed)]
    sig = with_overrides(sel["batch"]["S1-v2"]["params"], sel["hybrid"][str(seed)]["overrides"])
    model = load_model(cfg, sel["train_run"], "repnet", seed, device)
    g, pt = st["repnet_gate"], sel["repnet_gate"]
    set_rows, fa_rows = [], []
    for wid in wids:
        for dev, x, sets in iter_streams(wid, cfg):
            if limit:
                x = x[: limit * int(60 * fs)]
                sets = [s for s in sets if s.stop <= len(x)]
            out = replay_model(model, x, hop_raw, spec, device)
            segs = repnet_session_segments(out, spec, fs, g, pt, len(x))
            density, hyb = [], []
            for seg in segs:
                agg, a, b = segment_aggregator(out, seg, spec)
                density.append(to_int_count(agg.count(post["theta"], a, b), post["offset"]))
                hyb.append(hybrid_count(x[seg.start : seg.stop], agg.period_s()[a:b], spec.token_dt, fs, sig))
            for name, counts in (("RepNet", density), ("RepNet+S1", hyb)):
                rows, fa = score_segments(segs, counts, sets, len(x), fs, others)
                base = {"workout": wid, "device": dev, "method": name}
                set_rows += [{**base, **r} for r in rows]
                fa_rows.append({**base, **fa})
            print(f"protocol B {wid} {dev}: {len(segs)} segments", flush=True)
    return set_rows, fa_rows


def profile_compute(cfg: dict[str, Any], sel: dict[str, Any], streams: list[SetStream], methods: list[tuple[str, dict]]) -> pd.DataFrame:
    """Per-hop compute time of the real streaming counters, in one process and one CPU thread."""
    torch.set_num_threads(1)
    fs, st = cfg["data"]["fs"], cfg["stream"]
    rng = np.random.default_rng(cfg["seed"])
    picks = [streams[i] for i in sorted(rng.choice(len(streams), min(st["n_profile_sets"], len(streams)), replace=False))]
    seed = sel["repnet"]["repnet"]["best_seed"]
    post = sel["repnet"]["repnet"]["seeds"][str(seed)]
    sig = with_overrides(sel["batch"]["S1-v2"]["params"], sel["hybrid"][str(seed)]["overrides"])
    model = load_model(cfg, sel["train_run"], "repnet", seed, "cpu")
    counters: dict[str, Any] = {name: BatchAdapter(name, p, fs, st["min_buffer_s"]) for name, p in methods}
    counters["RepNet"] = RepNetStreamer(model, cfg, post["theta"], post["offset"])
    counters["RepNet+S1"] = RepNetStreamer(model, cfg, post["theta"], post["offset"], hybrid_signal=sig)
    rows = []
    for name, c in counters.items():
        times = np.concatenate([replay(c, s.raw, fs, st["hop_s"]).compute_s for s in picks])
        rows.append({"method": NAMES[name], "hops": len(times), "p50 ms": 1e3 * np.median(times),
                     "p99 ms": 1e3 * np.percentile(times, 99), "max ms": 1e3 * times.max(),
                     "p99 share of hop %": 100 * np.percentile(times, 99) / st["hop_s"]})
    return pd.DataFrame(rows)


def add_meta(df: pd.DataFrame, cfg: dict[str, Any], split_of: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["split"] = df["workout"].map(split_of)
    df["other_hand"] = df["exercise"].isin(cfg["data"]["other_hand_exercises"])
    df["group"] = np.where(df["other_hand"], "other-hand", "same-hand")
    df["err"] = df["count"] - df["reps"]
    return df


def stage_eval(cfg: dict[str, Any], run_dir: Path, sel: dict[str, Any], splits: list[str], workers: int, device: str, limit: int | None) -> None:
    d, st = cfg["data"], cfg["stream"]
    split_of = {w: s for s in splits for w in d["splits"][s]}
    wids = sorted(split_of)
    hs = cfg["report"]["headline_split"] if cfg["report"]["headline_split"] in splits else splits[0]
    tuned = {n: sel["batch"][n]["params"] for n in sel["batch"]}
    fixed = {"B2": cfg["signal"], "B4": cfg["methods"]["B4"], "S1-v1": load_config(cfg["paths"]["stage1_v1_config"])["signal"]}
    params = {**fixed, **tuned}
    methods = [(m, params[m]) for m in BATCH]

    # ---- Protocol A
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(stream_task, wids, itertools.repeat(cfg), itertools.repeat(methods), itertools.repeat(sel["constant"]), itertools.repeat(limit)))
    records = [r for w in res for r in w]
    print(f"protocol A signal-processing methods done: {len(records)} set-watch pairs", flush=True)
    streams = load_set_streams(wids, cfg, limit)
    assert [(s.workout, s.device, s.set_id) for s in streams] == [(r["workout"], r["device"], r["set_id"]) for r in records]
    traces, seed_rows = eval_repnet_protocol_a(cfg, sel, streams, device, workers)
    for name, tr in traces.items():
        for rec, c in zip(records, tr):
            rec["counts"][name] = c

    rows, hop_rows, delays = [], [], {}
    for r in records:
        base = {k: r[k] for k in ("workout", "device", "set_id", "exercise", "reps", "seconds")}
        for m, c in r["counts"].items():
            row = {**base, "method": m, "count": int(c[-1]), "revisions": downward_revisions(c)}
            for f in st["checkpoints"]:
                row[f"e{int(f * 100)}"] = running_error_at(r["t_s"], c, r["reps"], r["seconds"], f)
            rows.append(row)
            hop_rows.append(pd.DataFrame({"workout": r["workout"], "device": r["device"], "set_id": r["set_id"], "method": m,
                                          "t_s": r["t_s"], "count": c}))
            if split_of[r["workout"]] == hs and r["exercise"] not in d["other_hand_exercises"]:
                delays.setdefault(m, []).append(rep_update_delays(r["t_s"], c, r["reps"], r["seconds"]))
    per_set_a = add_meta(pd.DataFrame(rows), cfg, split_of)
    per_set_a.to_csv(run_dir / "per_set_protocol_a.csv", index=False)
    pd.concat(hop_rows, ignore_index=True).to_csv(run_dir / "per_hop_counts.csv.gz", index=False)
    seeds = add_meta(pd.DataFrame(seed_rows), cfg, split_of)
    seeds.to_csv(run_dir / "per_seed.csv", index=False)

    # ---- Protocol B
    with ProcessPoolExecutor(workers) as ex:
        res_b = list(ex.map(gate_eval_task, wids, itertools.repeat(cfg), itertools.repeat(methods), itertools.repeat(sel["constant"]), itertools.repeat(sel["gate"]), itertools.repeat(limit)))
    set_b = [r for w in res_b for r in w[0]]
    fa_b = [r for w in res_b for r in w[1]]
    s2, f2 = eval_repnet_protocol_b(cfg, sel, wids, device, limit)
    per_set_b = add_meta(pd.DataFrame(set_b + s2).rename(columns={"pred": "count"}), cfg, split_of)
    per_set_b.to_csv(run_dir / "per_set_protocol_b.csv", index=False)
    fa = pd.DataFrame(fa_b + f2)
    fa["split"] = fa["workout"].map(split_of)
    fa.to_csv(run_dir / "false_alarms.csv", index=False)

    # ---- compute
    compute = profile_compute(cfg, sel, streams, methods)
    compute.to_csv(run_dir / "compute.csv", index=False)

    write_report(cfg, run_dir, sel, per_set_a, per_set_b, fa, seeds, delays, compute, splits)


# ------------------------------------------------------------------------------------- report
def ordered(methods: pd.Index | list[str]) -> list[str]:
    return [m for m in METHODS if m in set(methods)]


def count_table(ps: pd.DataFrame, cis: dict | None = None, pvals: dict | None = None, ref: str | None = None) -> pd.DataFrame:
    rows = []
    for m in ordered(ps["method"].unique()):
        g = ps[ps["method"] == m]
        s = count_metrics(g["reps"], g["count"])
        row = {"method": NAMES[m], "n": int(s["n_sets"])}
        row["MAE [95% CI]" if cis else "MAE"] = (f"{s['MAE']:.3f} [{cis[m]['MAE'][0]:.2f}, {cis[m]['MAE'][1]:.2f}]" if cis else s["MAE"])
        row.update({"RMSE": s["RMSE"], "MAPE %": s["MAPE"], "OBO": s["OBO"], "Exact": s["Exact"], "bias": s["bias"]})
        if pvals is not None:
            row[f"p vs {ref} (Holm)"] = "—" if m == ref else f"{pvals[m]:.1e}" if m in pvals else "identical"
        rows.append(row)
    return pd.DataFrame(rows)


def running_table(ps: pd.DataFrame, checkpoints: list[float]) -> pd.DataFrame:
    rows = []
    for m in ordered(ps["method"].unique()):
        g = ps[ps["method"] == m]
        row = {"method": NAMES[m]}
        for f in checkpoints:
            e = g[f"e{int(f * 100)}"].abs()
            row[f"MAE at {int(f * 100)}%"] = e.mean()
            row[f"OBO at {int(f * 100)}%"] = (e <= 1).mean()
        row["revisions per set"] = g["revisions"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def delay_table(delays: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    rows = []
    for m in ordered(list(delays)):
        d = np.concatenate(delays[m])
        hit = d[~np.isnan(d)]
        rows.append({"method": NAMES[m], "reps": len(d), "never reached %": 100 * float(np.isnan(d).mean()),
                     "median delay s": float(np.median(hit)) if len(hit) else float("nan"),
                     "p90 delay s": float(np.percentile(hit, 90)) if len(hit) else float("nan")})
    return pd.DataFrame(rows)


def continuous_table(ps: pd.DataFrame, fa: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ordered(ps["method"].unique()):
        g, f = ps[ps["method"] == m], fa[fa["method"] == m]
        s = count_metrics(g["reps"], g["count"])
        rows.append({"method": NAMES[m], "n": int(s["n_sets"]), "MAE": s["MAE"], "OBO": s["OBO"], "Exact": s["Exact"],
                     "bias": s["bias"], "missed sets %": 100 * float(1 - g["detected"].mean()),
                     "false reps / rest min": f["fa_reps"].sum() / max(f["rest_min"].sum(), 1e-6),
                     "segment precision": f["n_precise"].sum() / max(f["n_segments"].sum(), 1),
                     "set recall": f["n_recalled"].sum() / max(f["n_sets"].sum(), 1)})
    return pd.DataFrame(rows)


def seed_table(seeds: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    g = seeds[(seeds["split"] == split) & (seeds["group"] == "same-hand")]
    for m in ordered(g["method"].unique()):
        per = [count_metrics(x["reps"], x["count"]) for _, x in g[g["method"] == m].groupby("seed")]
        rows.append({"method": NAMES[m], "seeds": len(per),
                     "MAE mean ± SD": f"{np.mean([p['MAE'] for p in per]):.3f} ± {np.std([p['MAE'] for p in per]):.3f}",
                     "OBO mean ± SD": f"{np.mean([p['OBO'] for p in per]):.3f} ± {np.std([p['OBO'] for p in per]):.3f}",
                     "Exact mean ± SD": f"{np.mean([p['Exact'] for p in per]):.3f} ± {np.std([p['Exact'] for p in per]):.3f}"})
    return pd.DataFrame(rows)


def write_report(cfg, run_dir, sel, a, b, fa, seeds, delays, compute, splits) -> None:
    rep, st = cfg["report"], cfg["stream"]
    hs = rep["headline_split"] if rep["headline_split"] in splits else splits[0]
    proposed = sel["proposed"]
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    head = a[(a["split"] == hs) & (a["group"] == "same-hand")]
    pvals = wilcoxon_vs(head, proposed, ordered(head["method"].unique()))
    ci = {m: {"MAE": bootstrap_by_subject(g, lambda x: x["err"].abs().mean(), rep["n_bootstrap"], cfg["seed"], "workout"),
              "OBO": bootstrap_by_subject(g, lambda x: (x["err"].abs() <= 1).mean(), rep["n_bootstrap"], cfg["seed"], "workout")}
          for m, g in head.groupby("method", sort=False)}
    stats = {"proposed": proposed, f"wilcoxon_vs_{proposed}_holm": pvals, "bootstrap_95ci_by_workout": ci}
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    both_a = metrics_by(a.assign(protocol="A"), ["protocol", "split", "group", "method"])
    both_b = metrics_by(b.assign(protocol="B"), ["protocol", "split", "group", "method"])
    pd.concat([both_a, both_b], ignore_index=True).to_csv(run_dir / "summary.csv", index=False)

    all_ex = a[a["split"] == hs]
    ex = all_ex.assign(ae=all_ex["err"].abs()).pivot_table(index="method", columns="exercise", values="ae").reindex(ordered(all_ex["method"].unique()))
    ex.columns = [f"{c} †" if c in cfg["data"]["other_hand_exercises"] else c for c in ex.columns]
    plot_heatmap(ex, f"Streaming MAE per exercise ({hs}, both watches; † other-hand)",
                 fig_dir / "heatmap_streaming_mae.png", "{:.2f}")
    ex_md = ex.rename(index=NAMES).reset_index().rename(columns={"index": "method"})

    other = a[(a["split"] == hs) & a["other_hand"]]
    oh_rows = [{"method": NAMES[m], "n": len(g), "MAE vs labelled reps": g["err"].abs().mean(),
                "MAE vs own-arm reps (reps/2)": (g["count"] - g["reps"] / 2).abs().mean()}
               for m, g in ((m, other[other["method"] == m]) for m in ordered(other["method"].unique())) if len(g)]

    off_lines = ["Offline run not available."]
    try:
        off = pd.read_csv(cfg["paths"]["results_dir"] / st["offline_run"] / "per_set.csv")
        off = off[(off["split"] == hs) & (off["group"] == "same-hand") & off["method"].isin(METHODS)]
        o = off.groupby("method")["err"].apply(lambda x: x.abs().mean())
        s = head.groupby("method")["err"].apply(lambda x: x.abs().mean())
        tb = pd.DataFrame([{"method": NAMES[m], "offline MAE": o[m], "streaming MAE": s[m], "change": s[m] - o[m]}
                           for m in ordered(list(o.index)) if m in s.index])
        off_lines = [fmt_table(tb)]
    except FileNotFoundError:
        pass

    extra_a, extra_b = [], []
    for sp in [s for s in splits if s != hs]:
        extra_a += [f"### {sp.capitalize()} split, same-hand, both watches", "", fmt_table(count_table(a[(a["split"] == sp) & (a["group"] == "same-hand")])), ""]
        extra_b += [f"### {sp.capitalize()} split, same-hand, both watches", "", fmt_table(continuous_table(b[(b["split"] == sp) & (b["group"] == "same-hand")], fa[fa["split"] == sp])), ""]
    sp = hs
    ep = [f"## Protocol B: continuous sessions ({hs}, same-hand, both watches)", "",
          "Whole sessions streamed with no labelled boundaries. Counts belong to the labelled set each detected segment overlaps most. "
          "Rep counts outside every labelled set are false alarms.", "",
          fmt_table(continuous_table(b[(b["split"] == sp) & (b["group"] == "same-hand")], fa[fa["split"] == sp])), "", *extra_b]

    lines = [
        "# Real-time streaming benchmark: IMU-RepNet vs every counter", "",
        f"> Selection was made on the tuning workouts only and frozen before this evaluation. Held-out splits: {', '.join(splits)}. "
        f"Chosen as the proposed variant on validation: **{NAMES[proposed]}**.", "",
        "## How the streams were simulated", "",
        f"- Samples arrive in hops of {st['hop_s']} s and a method can only read samples already delivered.",
        "- Signal-processing methods re-run on the samples received so far, with no whole-session statistics or filtering.",
        f"- IMU-RepNet reads the trailing {cfg['repnet']['window_samples'] / cfg['repnet']['input_fs']:.1f} s window, and each token averages all windows seen so far.",
        "- Every tunable method was re-tuned under these conditions.", "",
        f"## Protocol A: set-gated, final count ({hs}, same-hand, both watches)", "",
        fmt_table(count_table(head, ci, pvals, proposed)), "",
        f"OBO: |error| ≤ 1. 95% CIs resample workouts. p: paired Wilcoxon on per-set |error| against {NAMES[proposed]}, Holm-adjusted.", "",
        *extra_a,
        f"## Protocol A: running count during the set ({hs}, same-hand)", "",
        "Error of the running count at a fraction of the set. **Approximate truth**: reps are assumed evenly paced within a set, "
        "because MM-Fit has no per-rep timestamps. The constant baseline can't win here.", "",
        fmt_table(running_table(head, st["checkpoints"])), "",
        f"## Protocol A: rep-update delay ({hs}, same-hand)", "",
        "Time from the moment uniform pacing says a rep ended until the running count first reaches it. **Approximate truth**, as above. "
        "Negative values mean the count rose before that nominal moment, for example at a mid-rep peak.", "",
        fmt_table(delay_table(delays)), "",
        f"## Per exercise, streaming MAE ({hs}, both watches)", "", fmt_table(ex_md, 2), "", "![](figures/heatmap_streaming_mae.png)", "",
        "## Other-hand sets (bicep curls)", "", "A watch sees only its own arm. IMU-RepNet never trained on these sets.", "",
        fmt_table(pd.DataFrame(oh_rows)), "",
        f"## Offline vs streaming, MAE ({hs}, same-hand)", "", *off_lines, "",
        f"## IMU-RepNet across seeds ({hs}, same-hand, final count)", "", fmt_table(seed_table(seeds, hs)), "",
        *ep,
        "## Compute per hop", "",
        f"One process, one CPU thread, Apple M3; {st['n_profile_sets']} sets. A hop lasts {st['hop_s'] * 1000:.0f} ms. These are not watch numbers.", "",
        fmt_table(compute, 2), "",
        "## Selection (tuning workouts only)", "", "```json",
        json.dumps({k: sel[k] for k in ("constant", "proposed", "gate", "repnet_gate", "hybrid", "repnet")}, indent=2), "```", "",
        "## Limitations", "",
        "- Test-split errors were looked at while developing Stage 1, so that split is not perfectly pristine; nothing here was chosen on it.",
        "- 92% of same-hand sets have 10 reps, so final counts are weakly discriminative and B0 stays strong on them.",
        "- Running-count and delay truth assume uniform pacing within a set.",
        "- Stage 1 pseudo-events shaped the training labels on most train sets; labelled counts fix the total.",
        "- Compute was measured on a laptop CPU.",
    ]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(fmt_table(count_table(head, ci, pvals, proposed)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "repnet.yaml"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--train-run", required=True, help="results/<train-run>/models holds the checkpoints")
    ap.add_argument("--stage", choices=["tune", "eval", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-splits", help="comma-separated; default: headline and extra splits of the config")
    ap.add_argument("--limit", type=int, help="dry run: only this many sets per stream and minutes per session")
    args = ap.parse_args()
    cfg = load_repnet_config(args.config)
    run_dir = cfg["paths"]["results_dir"] / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    snap = {**cfg, "paths": {k: str(v) for k, v in cfg["paths"].items()}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False))
    device = pick_device()
    if args.stage in ("tune", "all"):
        sel = stage_tune(cfg, run_dir, args.train_run, args.workers, device, args.limit)
    if args.stage in ("eval", "all"):
        sel = json.loads((run_dir / "selection.json").read_text())
        rep = cfg["report"]
        splits = args.eval_splits.split(",") if args.eval_splits else [rep["headline_split"], *rep["extra_splits"]]
        stage_eval(cfg, run_dir, sel, splits, args.workers, device, args.limit)
        print("run:", args.run, flush=True)


if __name__ == "__main__":
    main()
