"""MM-Fit benchmark: Stage 1 (original and improved) against baseline counters.

Each smartwatch is evaluated as a single-device counter on the labelled sets (oracle set
boundaries; ground truth is the labelled rep count). Every tunable method is grid-searched on the
tuning splits (train + val) using same-hand sets of both watches, frozen, and then evaluated on the
held-out splits. Sets of exercises done with alternating arms (``other_hand_exercises``) are
reported separately, because a watch only sees the reps of its own arm there; a per-set left/right
phase check backs up that list.

Writes config.yaml, tuning.csv, tuned_params.json, per_set.csv, summary.csv, stats.json,
report.md and figures/ into results/<run>/.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import yaml

from repcount.config import REPO_ROOT, load_config
from repcount.data.mmfit import load_labels, session_imu, session_sets
from repcount.eval.alternation import arm_phase_correlation, best_arm_lag
from repcount.eval.methods import (
    SET_KEYS,
    band_key,
    build_combos,
    fmt_table,
    metrics_by,
    predict,
    wilcoxon_vs,
    with_overrides,
)
from repcount.eval.metrics import bootstrap_by_subject, count_metrics
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording
from repcount.viz.plots import plot_heatmap, plot_set_candidates

NAMES = {
    "B0": "B0 constant (train median)",
    "B1": "B1 naive peaks (|acc|, fixed params)",
    "B2": "B2 spectral count (duration / ACF period)",
    "B3": "B3 moving average (|acc| mean crossings)",
    "B4": "B4 REP_COUNTING.md reference counter",
    "S1-v1": "S1 v1 (original Stage 1)",
    "S1-v1-tuned": "S1 v1 re-tuned (alpha, beta, ACF dominance)",
    "S1-v2": "**S1 v2 (proposed)**",
}
METHODS = list(NAMES)


def workout_task(wid: str, cfg: dict[str, Any], combos: list[tuple[str, dict, dict]]) -> tuple[list[dict], np.ndarray]:
    """Set metadata and counts (sets x combos) for every watch of one workout."""
    d, a = cfg["data"], cfg["alternation"]
    fs, root = d["fs"], cfg["paths"]["root"]
    labels = load_labels(root, wid)
    rows, preds, gyr = [], [], {}
    for device in d["devices"]:
        loaded = session_imu(root, wid, device, fs)
        if loaded is None:
            continue
        frame, x = loaded
        sets = session_sets(labels, frame, wid, int(d["min_set_seconds"] * fs))
        in_set = np.zeros(len(x), dtype=bool)
        for s in sets:
            in_set[s.start : s.stop] = True
        # session-level preprocessing (standardized over in-set samples), as in the RecGym oracle mode
        pre = {}
        for method, _, p in combos:
            key = band_key(method, p)
            if key is not None and key not in pre:
                pre[key] = preprocess_recording(x, np.zeros(len(x)), fs, {"signal": p}, mask=in_set)
        gyr[device] = {}
        for s in sets:
            raw = x[s.start : s.stop]
            preds.append([predict(m, p, raw, None if band_key(m, p) is None else pre[band_key(m, p)][s.start : s.stop], fs)
                          for m, _, p in combos])
            rows.append({"workout": wid, "device": device, "set_id": s.set_id, "exercise": s.exercise,
                         "reps": s.reps, "seconds": s.n_samples / fs})
            gyr[device][s.set_id] = raw[:, 3:6]
    left, right = (gyr.get(dev, {}) for dev in a["devices"])
    for r in rows:
        sid = r["set_id"]
        both_arms = sid in left and sid in right
        env = (fs, a["envelope_lowpass_hz"], a["order"])
        r["arm_corr"] = arm_phase_correlation(left[sid], right[sid], *env) if both_arms else np.nan
        r["arm_lag_s"] = best_arm_lag(left[sid], right[sid], *env, a["max_lag_s"]) if both_arms else np.nan
    return rows, np.array(preds, dtype=int).reshape(len(rows), len(combos))


def run_combos(wids: list[str], cfg: dict[str, Any], combos: list, workers: int) -> tuple[pd.DataFrame, np.ndarray]:
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(workout_task, wids, itertools.repeat(cfg), itertools.repeat(combos)))
    return pd.DataFrame([r for rows, _ in results for r in rows]), np.vstack([p for _, p in results])


def plot_sets(cfg: dict[str, Any], picks: pd.DataFrame, v2: dict[str, Any], fig_dir, prefix: str) -> list[str]:
    """Stage-1 v2 peak plots of the picked sets (reloads their sessions)."""
    d = cfg["data"]
    fs = d["fs"]
    lines = []
    for (wid, device), g in picks.groupby(["workout", "device"], sort=False):
        frame, x = session_imu(cfg["paths"]["root"], wid, device, fs)
        sets = {s.set_id: s for s in session_sets(load_labels(cfg["paths"]["root"], wid), frame, wid,
                                                  int(d["min_set_seconds"] * fs))}
        in_set = np.zeros(len(x), dtype=bool)
        for s in sets.values():
            in_set[s.start : s.stop] = True
        xp = preprocess_recording(x, np.zeros(len(x)), fs, {"signal": v2}, mask=in_set)
        for r in g.itertuples():
            s = sets[r.set_id]
            res = run_stage1(xp[s.start : s.stop], fs, {"signal": v2})
            name = f"{prefix}_{wid}_{device}_{s.set_id:02d}.png"
            plot_set_candidates(res.pc1, fs, res.cand.idx, f"{wid} {device} set {s.set_id} {s.exercise}: "
                                f"labelled {s.reps}, S1 v2 {len(res.cand)}", fig_dir / name)
            lines.append(f"![](figures/{name})")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "mmfit.yaml"))
    ap.add_argument("--run", help="run id (default: mmfit-<timestamp>)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, rep = cfg["data"], cfg["report"]
    run = args.run or "mmfit-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = cfg["paths"]["results_dir"] / run
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    snap = {**cfg, "paths": {k: str(v) for k, v in cfg["paths"].items()}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False))

    v1 = load_config(cfg["paths"]["stage1_v1_config"])["signal"]
    split_of = {w: s for s, ws in d["splits"].items() for w in ws}
    wids = sorted(split_of)

    # ---- every fixed method and grid point on every set
    combos = build_combos(cfg, v1)
    print(f"{len(combos)} method/parameter combinations on {len(wids)} workouts x {len(d['devices'])} watches")
    sets, preds = run_combos(wids, cfg, combos, args.workers)
    sets["split"] = sets["workout"].map(split_of)
    sets["other_hand"] = sets["exercise"].isin(d["other_hand_exercises"])
    tune = (sets["split"].isin(d["tune_splits"]) & ~sets["other_hand"]).to_numpy()

    # ---- tuning: chosen on the tuning splits only
    reps_tune = sets.loc[tune, "reps"].to_numpy()
    tuning = pd.DataFrame([{"method": m, "overrides": json.dumps(o), "col": k, **count_metrics(reps_tune, preds[tune, k])}
                           for k, (m, o, _) in enumerate(combos)])
    tuning.drop(columns="col").to_csv(run_dir / "tuning.csv", index=False)
    chosen = {m: int(g.sort_values(["MAE", "Exact"], ascending=[True, False], kind="stable").iloc[0]["col"])
              for m, g in tuning.groupby("method", sort=False)}
    constant = int(np.median(reps_tune))
    tuned = {"B0": {"count": constant}, **{m: combos[k][1] for m, k in chosen.items() if m in cfg["tuning"]["grids"]}}
    (run_dir / "tuned_params.json").write_text(json.dumps(tuned, indent=2))
    v2 = combos[chosen["S1-v2"]][2]

    # ---- ablations of the tuned S1-v2
    abl = [("S1-v2", {}, with_overrides(v2, o)) for o in cfg["ablations"].values()]
    abl_sets, abl_preds = run_combos(wids, cfg, abl, args.workers)
    assert abl_sets[SET_KEYS].equals(sets[SET_KEYS]), "set order differs between passes"

    counts = {"B0": np.full(len(sets), constant), **{m: preds[:, chosen[m]] for m in METHODS[1:]}}
    counts.update({f"S1-v2 {name}": col for name, col in zip(cfg["ablations"], abl_preds.T)})
    per_set = pd.concat([sets.assign(method=m, count=c) for m, c in counts.items()], ignore_index=True)
    per_set["err"] = per_set["count"] - per_set["reps"]
    per_set["group"] = np.where(per_set["other_hand"], "other-hand", "same-hand")
    per_set.to_csv(run_dir / "per_set.csv", index=False)

    both = pd.concat([per_set, per_set.assign(device="both")], ignore_index=True)
    summary = pd.concat([metrics_by(both, ["split", "group", "device", "method"]),
                         metrics_by(both.assign(group="all"), ["split", "group", "device", "method"])], ignore_index=True)
    summary.to_csv(run_dir / "summary.csv", index=False)

    # ---- headline statistics: held-out split, same-hand sets, both watches
    hs = rep["headline_split"]
    head = per_set[(per_set["split"] == hs) & (per_set["group"] == "same-hand") & per_set["method"].isin(METHODS)]
    pvals = wilcoxon_vs(head, "S1-v2", METHODS)
    ci = {m: {"MAE": bootstrap_by_subject(g, lambda x: x["err"].abs().mean(), rep["n_bootstrap"], cfg["seed"], "workout"),
              "OBO": bootstrap_by_subject(g, lambda x: (x["err"].abs() <= 1).mean(), rep["n_bootstrap"], cfg["seed"], "workout")}
          for m, g in head.groupby("method", sort=False)}
    # left/right evidence for the other-hand list, on sessions whose two watches are in sync
    one = sets.drop_duplicates(["workout", "set_id"])
    offset = one[~one["other_hand"]].groupby("workout")["arm_lag_s"].median()
    unsynced = {w: float(v) for w, v in offset.items() if abs(v) > cfg["alternation"]["offset_flag_s"]}
    synced = one[~one["workout"].isin(unsynced)]
    evidence = {g: {"n_sets": int(len(x)), "frac_arm_corr_below_0": float((x["arm_corr"] < 0).mean()),
                    "median_arm_corr": float(x["arm_corr"].median())}
                for g, x in synced.groupby(np.where(synced["other_hand"], "other-hand", "same-hand"))}
    stats = {"wilcoxon_vs_S1-v2_holm": pvals, "bootstrap_95ci_by_workout": ci, "arm_phase_evidence": evidence,
             "watch_clock_offset_s": {w: float(v) for w, v in offset.items()}, "unsynced_workouts": unsynced}
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    write_report(cfg, run_dir, per_set, summary, tuned, stats, v2)
    print(fmt_table(main_table(summary, hs, "both", stats)))
    print(f"run: {run}")


def main_table(summary: pd.DataFrame, split: str, device: str, stats: dict[str, Any] | None) -> pd.DataFrame:
    s = summary[(summary["split"] == split) & (summary["group"] == "same-hand") & (summary["device"] == device)]
    s = s.set_index("method").reindex(METHODS)
    t = pd.DataFrame({"method": [NAMES[m] for m in METHODS], "n": s["n_sets"].astype(int).to_numpy()})
    if stats:
        ci = stats["bootstrap_95ci_by_workout"]
        t["MAE [95% CI]"] = [f"{s.at[m, 'MAE']:.3f} [{ci[m]['MAE'][0]:.2f}, {ci[m]['MAE'][1]:.2f}]" for m in METHODS]
    else:
        t["MAE"] = s["MAE"].to_numpy()
    for c in ["RMSE", "MAPE", "OBO", "Exact", "bias"]:
        t[c] = s[c].to_numpy()
    if stats:
        p = stats["wilcoxon_vs_S1-v2_holm"]
        t["p vs S1 v2 (Holm)"] = [("—" if m == "S1-v2" else f"{p[m]:.1e}" if m in p else "identical") for m in METHODS]
    return t.rename(columns={"MAPE": "MAPE %", "bias": "bias (pred − true)"})


def write_report(cfg, run_dir, per_set, summary, tuned, stats, v2) -> None:
    d, rep = cfg["data"], cfg["report"]
    hs, fig_dir = rep["headline_split"], run_dir / "figures"
    oh = ", ".join(d["other_hand_exercises"])
    ev = stats["arm_phase_evidence"]

    def sel(split: str, group: str, device: str) -> pd.DataFrame:
        return summary[(summary["split"] == split) & (summary["group"] == group)
                       & (summary["device"] == device)].set_index("method")

    # per watch
    per_dev = pd.DataFrame({"method": [NAMES[m] for m in METHODS]})
    for dev in d["devices"]:
        s = sel(hs, "same-hand", dev).reindex(METHODS)
        per_dev[f"MAE {dev}"], per_dev[f"OBO {dev}"] = s["MAE"].to_numpy(), s["OBO"].to_numpy()

    # per exercise, both watches, all sets of the headline split
    ps = per_set[(per_set["split"] == hs) & per_set["method"].isin(METHODS)]
    ex = ps.assign(ae=ps["err"].abs()).pivot_table(index="method", columns="exercise", values="ae").reindex(METHODS)
    ex.columns = [f"{c} †" if c in d["other_hand_exercises"] else c for c in ex.columns]
    plot_heatmap(ex.rename(index=lambda m: NAMES[m].strip("*")), f"MAE per exercise ({hs}, both watches; † other-hand)",
                 fig_dir / "heatmap_mae_per_exercise.png", "{:.2f}")
    ex_md = ex.reset_index().assign(method=lambda x: x["method"].map(NAMES))

    # other-hand sets: against labelled reps and against the reps of the watch's own arm
    oh_rows = []
    for m in METHODS:
        g = ps[(ps["method"] == m) & ps["other_hand"]]
        if len(g):
            own = count_metrics(g["reps"] / 2, g["count"])
            oh_rows.append({"method": NAMES[m], "n": len(g), "MAE vs labelled reps": g["err"].abs().mean(),
                            "MAE vs own-arm reps (reps/2)": own["MAE"], "OBO vs own-arm reps": own["OBO"]})

    # held-out same-hand sets whose labelled count differs from the constant baseline's answer
    held = [hs, *rep["extra_splits"]]
    const = tuned["B0"]["count"]
    odd = per_set[per_set["split"].isin(held) & (per_set["group"] == "same-hand") & per_set["method"].isin(METHODS)
                  & (per_set["reps"] != const)]
    odd_rows = pd.DataFrame([{"method": NAMES[m], "n": len(g), **{k: v for k, v in count_metrics(g["reps"], g["count"]).items()
                                                                  if k in ("MAE", "OBO", "Exact", "bias")}}
                             for m, g in odd.groupby("method", sort=False)])
    all_same = per_set[(per_set["method"] == "B0") & (per_set["group"] == "same-hand")]
    share_const = float((all_same["reps"] == const).mean())

    # ablations
    abl_names =["S1-v2", *[f"S1-v2 {n}" for n in cfg["ablations"]], "S1-v1-tuned", "S1-v1"]
    ab = sel(hs, "same-hand", "both").reindex(abl_names)
    abl = pd.DataFrame({"variant": ["S1 v2 (tuned)", *[f"S1 v2 {n}" for n in cfg["ablations"]], NAMES["S1-v1-tuned"],
                                    NAMES["S1-v1"]],
                        **{c: ab[c].to_numpy() for c in ["MAE", "OBO", "Exact", "bias"]}})

    # sanity check against the number published in REP_COUNTING.md
    b4 = sel(hs, "all", "sw_l").loc["B4"] if "sw_l" in d["devices"] else None

    # figures: one example set per exercise, and the worst S1-v2 sets
    v2_sets = ps[(ps["method"] == "S1-v2")]
    examples = (v2_sets[v2_sets["device"] == rep["example_device"]].groupby("exercise", sort=True)
                .sample(1, random_state=cfg["seed"]))
    worst = (v2_sets[v2_sets["group"] == "same-hand"].assign(ae=lambda x: x["err"].abs())
             .sort_values(["ae", "workout", "device", "set_id"], ascending=[False, True, True, True])
             .head(rep["n_worst_sets"]))
    ex_lines = plot_sets(cfg, examples, v2, fig_dir, "example")
    worst_lines = plot_sets(cfg, worst, v2, fig_dir, "worst")

    extra = []
    for sp in rep["extra_splits"]:
        extra += [f"### {sp.capitalize()} split ({', '.join(d['splits'][sp])}), same-hand sets, both watches", "",
                  fmt_table(main_table(summary, sp, "both", None)), ""]

    n_held = per_set[(per_set["method"] == "S1-v2") & (per_set["split"] == hs)]
    lines = [
        "# MM-Fit rep counting: Stage 1 v2 vs baselines",
        "",
        f"> Every tunable method was grid-searched on the {' + '.join(d['tune_splits'])} workouts (same-hand sets only) "
        f"and frozen; unless stated otherwise the numbers are on the held-out **{hs}** workouts "
        f"({', '.join(d['splits'][hs])}). Ground truth is the labelled rep count per set; set boundaries are the "
        "labelled ones (oracle segmentation).",
        "",
        "## Setup",
        "",
        f"- **Devices:** {', '.join(d['devices'])} (smartwatch accelerometer + gyroscope, resampled to {d['fs']:.0f} Hz). "
        "Each watch is a separate single-device counter; tables pool both watches (each set counted once per watch) "
        "unless stated.",
        f"- **Other-hand sets ({oh}, marked †):** done with alternating arms, so a watch sees only the reps of its own "
        f"arm, about half of the labelled count. In sessions whose two watches are in sync, the left/right rotation "
        f"envelopes are anti-correlated in {ev['other-hand']['frac_arm_corr_below_0']:.0%} of these sets (median r = "
        f"{ev['other-hand']['median_arm_corr']:+.2f}) and in {ev['same-hand']['frac_arm_corr_below_0']:.1%} of all "
        f"other sets (median r = {ev['same-hand']['median_arm_corr']:+.2f}). They are excluded from the main numbers "
        "and reported in their own section.",
        "- **Watch clock offsets:** in "
        + (", ".join(f"{w} ({v:+.2f} s)" for w, v in stats["unsynced_workouts"].items()) or "no session")
        + " the right watch's motion lines up with the left watch's only after this shift (median over sets where "
        "both arms move together). One of the two watches is out of sync with the video there, so its set "
        "boundaries are shifted by up to that much; those sessions stay in the evaluation.",
        f"- **Held-out {hs} split:** {len(n_held)} set-watch pairs, "
        f"{int((n_held['group'] == 'same-hand').sum())} same-hand and {int((n_held['group'] == 'other-hand').sum())} other-hand.",
        "",
        "## Methods",
        "",
        "- **B0 constant**: always the median count of the tuning sets.",
        "- **B1 naive peaks**: `find_peaks` on the low-passed accelerometer magnitude with fixed spacing and prominence.",
        "- **B2 spectral count**: `round(duration / T)` with `T` from the ACF of PC1 (no peaks).",
        "- **B3 moving average**: moving average of the accelerometer magnitude; count upward crossings of its mean "
        "with a hysteresis band.",
        "- **B4 REP_COUNTING.md**: the guide's reference counter, as published (accelerometer PC1, 1 Hz low-pass, "
        "ACF period, peaks spaced 0.6·T, larger count of both polarities).",
        "- **S1 v1**: the original Stage 1 with its RecGym settings (`configs/default.yaml`): z-scoring, "
        "0.1–3 Hz band-pass, PC1 of acc + gyro, local ACF period, adaptive `find_peaks` (0.5·T, 0.3·IQR), "
        "sign from the largest excursion. *S1 v1 re-tuned* only re-tunes its peak and ACF parameters.",
        "- **S1 v2 (proposed)**: S1 v1 plus (1) **physical-unit channels**: only mean-centered, not z-scored, so "
        "PC1 weights each axis by how much it actually moves instead of inflating quiet axes; (2) an **adaptive "
        f"low-pass** of PC1 at {v2['lowpass_harmonics']}× the set's rep frequency, which removes sub-movements while "
        "keeping fast reps (a fixed 1 Hz cut-off attenuates jumping jacks); (3) **max-count polarity** from "
        "REP_COUNTING.md: a rep is an excursion away from rest, so the excursion side has N peaks and the rest side "
        f"N − 1; (4) peak spacing {v2['peaks']['alpha']}·T, prominence {v2['peaks']['beta']}·IQR and ACF dominance "
        f"{v2['period']['dominance_ratio']}, tuned on the tuning splits.",
        "",
        f"## Main results ({hs}, same-hand sets, both watches)",
        "",
        fmt_table(main_table(summary, hs, "both", stats)),
        "",
        "OBO: share of sets with |error| ≤ 1. 95% CIs resample workouts (only "
        f"{len(d['splits'][hs])} in this split, so they are wide). p: paired Wilcoxon signed-rank of per-set "
        "|error| against S1 v2, Holm-adjusted.",
        "",
        "### Per watch",
        "",
        fmt_table(per_dev),
        "",
        *extra,
        f"## Per exercise ({hs}, both watches, MAE)",
        "",
        fmt_table(ex_md, 2),
        "",
        "![](figures/heatmap_mae_per_exercise.png)",
        "",
        f"## Other-hand sets ({oh}, {hs})",
        "",
        "Reported apart from the main numbers. *Own-arm reps* is half the labelled count: what a watch can see.",
        "",
        fmt_table(pd.DataFrame(oh_rows)),
        "",
        f"## Sets whose count is not {const} ({' + '.join(held)}, same-hand, both watches)",
        "",
        f"B0 is hard to beat on average because {share_const:.0%} of the same-hand sets have exactly {const} reps; "
        f"on the other sets it is wrong by construction. A counter has to work here. Only "
        f"{len(odd) // len(METHODS)} set-watch pairs, so read the differences with care.",
        "",
        fmt_table(odd_rows),
        "",
        f"## What each Stage-1 change adds ({hs}, same-hand, both watches)",
        "",
        fmt_table(abl),
        "",
        "Each row changes one thing in the tuned S1 v2. The harmonic check (double the period when all channels "
        "repeat clearly better at 2T) is not part of S1 v2: it never helped on the tuning splits, where it halves "
        "the count of alternating-leg lunges.",
        "",
        "## Tuned parameters (chosen on the tuning splits)",
        "",
        "```json",
        json.dumps(tuned, indent=2),
        "```",
        "",
        "Full grid results: `tuning.csv`.",
        "",
        "## Sanity check",
        "",
        (f"B4 on the left watch, {hs} split, all sets: MAE {b4['MAE']:.2f}, OBO {b4['OBO']:.1%} (REP_COUNTING.md "
         "reports MAE 0.95, OBO 86.3% from the raw streams; this run uses the common resampled grid)."
         if b4 is not None else "Left watch not evaluated."),
        "",
        f"## Examples ({rep['example_device']}, one set per exercise, S1 v2 peaks)",
        "",
        *ex_lines,
        "",
        f"## Largest S1 v2 errors ({hs}, same-hand)",
        "",
        *worst_lines,
        "",
        "## Limitations",
        "",
        "- Oracle set boundaries: segmentation errors are not part of these numbers.",
        "- 566 of 616 MM-Fit sets have exactly 10 reps, so B0 is a strong baseline on exact accuracy.",
        f"- The {hs} split has {len(d['splits'][hs])} workouts; differences of a few hundredths in MAE are within noise.",
    ]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
