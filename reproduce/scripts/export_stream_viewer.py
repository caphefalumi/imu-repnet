"""Record a causal, hop-by-hop run of IMU-RepNet on held-out sessions and build the stream viewer page.

Each hop runs the model on one CPU thread on the samples delivered so far, updates the periodicity
gate and the live count, and records how long that took. Thresholds come from the frozen
``selection.json``. Final per-set counts are compared with the benchmark's Protocol B results.

Writes results/<run>/stream_viewer.html, a single file that opens without a server.

    python scripts/export_stream_viewer.py --run stream-v1
"""
from __future__ import annotations

import argparse
import base64
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from repcount.config import REPO_ROOT, load_repnet_config
from repcount.repnet.data import block_average
from repcount.repnet.infer import InferSpec, ReplayOutput, build_window, forward_windows, hop_ends, infer_spec, to_int_count
from repcount.stream.gate import Segment, runs_to_segments
from repcount.stream.metrics import attribute_segments
from streaming_benchmark import iter_streams, load_model, segment_aggregator, set_spans

TEMPLATE = REPO_ROOT / "demo" / "stream_viewer.template.html"
RESTING, CHECKING, COUNTING = 0, 1, 2


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.tobytes()).decode("ascii")


def cpu_name() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def segment_count(out: ReplayOutput, seg: Segment, spec: InferSpec, post: dict[str, float]) -> int:
    agg, a, b = segment_aggregator(out, seg, spec)
    return to_int_count(agg.count(post["theta"], a, b), post["offset"])


def stream_session(model: torch.nn.Module, x: np.ndarray, sets: list, cfg: dict[str, Any], sel: dict[str, Any]) -> dict[str, Any]:
    """One session delivered hop by hop; every recorded value uses only samples already delivered."""
    spec = infer_spec(cfg)
    fs = cfg["data"]["fs"]
    hop_raw = int(round(cfg["stream"]["hop_s"] * fs))
    g, pt = cfg["stream"]["repnet_gate"], sel["repnet_gate"]
    post = sel["repnet"]["repnet"]["seeds"][str(sel["repnet"]["repnet"]["best_seed"])]
    on, off = pt["on_thresh"], pt["on_thresh"] - g["off_margin"]

    n_raw = len(x)
    marks = np.r_[np.arange(hop_raw, n_raw, hop_raw), n_raw]
    ends = hop_ends(n_raw, hop_raw, spec)
    ran = np.r_[ends[0] > 0, ends[1:] > ends[:-1]]
    x_in = block_average(x, spec.step).astype(np.float32)

    n_win, n_hop = int(ran.sum()), len(marks)
    p_all, rate_all = np.zeros((n_win, model.n_tokens)), np.zeros((n_win, model.n_tokens))
    ends_in, active = ends[ran], np.zeros(n_win, dtype=bool)
    raw_ends = ends_in * spec.step
    out_p, out_state, out_count, out_ms, out_period = (np.zeros(n_hop) for _ in range(5))

    k, gate_on, was_alive, shown, p_recent, period = 0, False, False, 0, 0.0, 0.0
    pieces: list[dict[str, Any]] = []
    piece: dict[str, Any] | None = None
    segs: list[Segment] = []

    def so_far() -> ReplayOutput:
        return ReplayOutput(ends_in[:k], np.ones(k, dtype=bool), p_all[:k], rate_all[:k])

    for i in range(n_hop):
        t0 = time.perf_counter()
        was_on = gate_on
        if ran[i]:
            p, r = forward_windows(model, build_window(x_in, int(ends[i]), spec)[None], "cpu")
            p_all[k], rate_all[k] = p[0], r[0]
            p_recent = float(p[0, -g["gate_tokens"] :].mean())
            period = 1.0 / max(float(r[0, -g["gate_tokens"] :].mean()), 1e-6)
            gate_on = p_recent >= on if not gate_on else p_recent >= off
            active[k] = gate_on
            k += 1
            if gate_on and not was_on:
                piece = {"a": max(int(raw_ends[k - 1] - pt["backfill_s"] * fs), 0), "seen": None}
        if k:
            segs = runs_to_segments(active[:k], raw_ends[:k], fs, pt["backfill_s"], pt["tail_s"], int(marks[i]),
                                    g["merge_gap_s"], g["min_duration_s"])
        alive = gate_on and bool(segs) and segs[-1].stop == int(min(raw_ends[k - 1] - pt["tail_s"] * fs, marks[i]))
        if alive:
            shown = segment_count(so_far(), segs[-1], spec, post)
            if piece is not None and piece["seen"] is None:
                piece["seen"] = marks[i] / fs
                pieces.append(piece)
        elif was_on and not gate_on:
            if was_alive and segs:
                shown = segment_count(so_far(), segs[-1], spec, post)
            if piece is not None:
                piece["b"] = int(raw_ends[k - 2] - pt["tail_s"] * fs)
                piece["closed"] = marks[i] / fs
            piece = None
        was_alive = alive
        out_ms[i] = (time.perf_counter() - t0) * 1e3
        out_p[i], out_state[i], out_count[i], out_period[i] = p_recent, COUNTING if alive else CHECKING if gate_on else RESTING, shown, period

    if piece is not None:
        piece.update(b=int(raw_ends[k - 1] - pt["tail_s"] * fs), closed=None)

    final = so_far()
    counts = [segment_count(final, s, spec, post) for s in segs]
    seen = [min((p["seen"] for p in pieces if p["a"] < s.stop and p["b"] > s.start), default=s.decided / fs) for s in segs]
    att = attribute_segments(segs, set_spans(sets))
    others = cfg["data"]["other_hand_exercises"]

    set_rows = []
    for number, s in enumerate(sets, 1):
        got = att.by_set[s.set_id]
        det_t = min((seen[j] for j in got), default=None)
        decided = max((segs[j].decided / fs for j in got), default=None)
        set_rows.append({"id": int(s.set_id), "n": number, "ex": s.exercise, "reps": int(s.reps), "other": s.exercise in others,
                         "start": round(s.start / fs, 2), "stop": round(s.stop / fs, 2), "counted": int(sum(counts[j] for j in got)),
                         "det_t": det_t, "det": None if det_t is None else round(det_t - s.start / fs, 2),
                         "fin": None if decided is None else round(decided - s.stop / fs, 2),
                         "reveal": round(s.stop / fs if decided is None else max(decided, s.stop / fs), 2)})
    false_segs = [{"start": segs[j].start / fs, "stop": segs[j].stop / fs, "decided": segs[j].decided / fs, "count": counts[j]} for j in att.unattributed]
    for p in pieces:
        p["false"] = any(f["start"] * fs < p["b"] and f["stop"] * fs > p["a"] for f in false_segs)
    drawn = [{"a": round(p["a"] / fs, 2), "b": round(p["b"] / fs, 2), "seen": p["seen"], "closed": p["closed"], "false": p["false"]} for p in pieces]

    acc_scale, gyr_scale = 32000.0 / float(np.abs(x_in[:, :3]).max()), 32000.0 / float(np.abs(x_in[:, 3:]).max())
    sig = np.round(x_in * np.r_[[acc_scale] * 3, [gyr_scale] * 3]).astype(np.int16)
    return {
        "duration": n_raw / fs, "display_fs": cfg["repnet"]["input_fs"],
        "acc_scale": acc_scale, "gyr_scale": gyr_scale,
        "sig": b64(sig),
        "hops": {"p": b64(np.round(out_p * 255).astype(np.uint8)), "state": b64(out_state.astype(np.uint8)),
                 "count": b64(out_count.astype(np.int16)), "ms": b64(np.minimum(np.round(out_ms * 100), 65535).astype(np.uint16)),
                 "period": b64(np.minimum(np.round(out_period * 100), 65535).astype(np.uint16))},
        "sets": set_rows, "false": false_segs, "pieces": drawn,
        "ms_p50": float(np.percentile(out_ms, 50)), "ms_p99": float(np.percentile(out_ms, 99)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "repnet.yaml"))
    ap.add_argument("--run", required=True, help="finished streaming benchmark in results/")
    ap.add_argument("--sessions", default="w00:sw_l,w09:sw_l", help="workout:watch pairs, comma-separated")
    args = ap.parse_args()

    cfg = load_repnet_config(args.config)
    run_dir = cfg["paths"]["results_dir"] / args.run
    sel = json.loads((run_dir / "selection.json").read_text())
    bench = pd.read_csv(run_dir / "per_set_protocol_b.csv")
    bench = bench[bench.method == "RepNet"]

    torch.set_num_threads(1)
    seed = sel["repnet"]["repnet"]["best_seed"]
    model = load_model(cfg, sel["train_run"], "repnet", seed, "cpu")
    splits = {w: s for s, ws in cfg["data"]["splits"].items() for w in ws}

    sessions, matched, total = [], 0, 0
    for pair in args.sessions.split(","):
        wid, device = pair.split(":")
        x, sets = next((v, st) for d, v, st in iter_streams(wid, cfg) if d == device)
        t0 = time.perf_counter()
        rec = stream_session(model, x, sets, cfg, sel)
        ref = bench[(bench.workout == wid) & (bench.device == device)].set_index("set_id")["count"]
        same = sum(int(ref[r["id"]]) == r["counted"] for r in rec["sets"])
        matched, total = matched + same, total + len(rec["sets"])
        rec.update(id=f"{wid}-{device}", workout=wid, device=device, split=splits[wid])
        sessions.append(rec)
        norm = np.linalg.norm(block_average(x, 5)[:, :3], axis=1)
        print(f"{wid} {device}: {len(sets)} sets, {rec['duration'] / 60:.1f} min, {time.perf_counter() - t0:.0f} s to record, "
              f"p50 {rec['ms_p50']:.2f} ms, p99 {rec['ms_p99']:.2f} ms, counts equal to benchmark {same}/{len(sets)}, "
              f"median |acc| {np.median(norm):.2f}", flush=True)

    g, pt = cfg["stream"]["repnet_gate"], sel["repnet_gate"]
    data = {"hop_s": cfg["stream"]["hop_s"], "window_s": cfg["repnet"]["window_samples"] / cfg["repnet"]["input_fs"], "sessions": sessions,
            "meta": {"seed": seed, "on": pt["on_thresh"], "off": round(pt["on_thresh"] - g["off_margin"], 3), "tail_s": pt["tail_s"], "backfill_s": pt["backfill_s"],
                     "cpu": cpu_name(), "matched": matched, "total": total}}
    page = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = run_dir / "stream_viewer.html"
    out.write_text(page)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); counts equal to benchmark {matched}/{total}")


if __name__ == "__main__":
    main()
