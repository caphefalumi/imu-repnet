"""Generate ``report.md`` and figures for a benchmark run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repcount.config import REPO_ROOT, load_config
from repcount.data.loading import load_raw
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording
from repcount.viz.plots import plot_heatmap, plot_set_candidates

SET_KEYS = ["subject", "position", "session", "set_id"]
MAIN_COLS = {
    "FA_per_min_null_auto": "FA/min Null (auto)",
    "proxy_oracle_MAE": "MAE vs B2 (oracle)", "proxy_oracle_OBO": "OBO vs B2 (oracle)",
    "proxy_auto_MAE": "MAE vs B2 (auto)", "proxy_auto_OBO": "OBO vs B2 (auto)",
}


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_markdown(index=False)


def diagnose(r: pd.Series) -> str:
    """One-line heuristic diagnosis of a set where the Stage-1 count disagrees with B2."""
    err = r["count"] - r["b2_count"]
    if err < -1:
        return "Stage 1 under-detects (weak or merged peaks)"
    if err > 1:
        return "extra peaks per rep (double peaks or sub-movements)"
    if r["seconds"] > 0 and abs(err) > 0.25 * r["b2_count"]:
        return "B2 reference likely off (period harmonic or tempo change)"
    return "small disagreement; boundary reps at set start/end"


def failure_and_examples(cfg, per_set: pd.DataFrame, cands: pd.DataFrame, sets: pd.DataFrame,
                         fig_dir: Path) -> tuple[list[str], list[str]]:
    """Plots of the worst sets (largest |S1 - B2| on strong oracle sets) and of a few examples."""
    d = cfg["data"]
    fs = d["fs"]
    s1 = per_set[(per_set["method"] == "S1") & (per_set["mode"] == "oracle")]
    ps = s1[s1["strong"]].copy()
    ps["abs_err"] = ps["err_vs_b2"].abs()
    worst = ps.sort_values("abs_err", ascending=False).head(cfg["report"]["n_worst_sets"])
    hp = cfg["report"]["headline_position"]
    ex = (s1[(s1["position"] == hp) & ~s1["workout"].isin(["Riding", "Running", "Walking", "StairClimber"])]
          .groupby("workout").sample(1, random_state=cfg["seed"]))

    df = load_raw(cfg)
    oracle = cands["mode"] == "oracle"
    set_info = sets.set_index(SET_KEYS)

    def render(r: pd.Series, name: str) -> None:
        key = tuple(r[k] for k in SET_KEYS)
        si = set_info.loc[key]
        rec = df[(df["Subject"] == r["subject"]) & (df["Position"] == r["position"]) & (df["Session"] == r["session"])]
        lab = rec[d["label_col"]].astype(str).to_numpy()
        x = preprocess_recording(rec[d["imu_cols"]].to_numpy(np.float64), rec[d["extra_cols"][0]].to_numpy(np.float64),
                                 fs, cfg, mask=lab != d["null_label"])
        res = run_stage1(x[si["start"] : si["stop"]], fs, cfg)
        m = oracle & (cands["subject"] == r["subject"]) & (cands["position"] == r["position"]) & \
            (cands["session"] == r["session"]) & (cands["set_id"] == r["set_id"])
        idx = cands.loc[m, "rec_idx"].to_numpy() - si["start"]
        title = (f"S{r['subject']} {r['position']} sess{r['session']} set{r['set_id']} {r['workout']}: "
                 f"Stage1={len(idx)}, B2={int(r['b2_count'])}, ACF={r['acf_strength']:.2f}")
        plot_set_candidates(res.pc1, fs, idx, title, fig_dir / name)

    worst_lines = []
    for k, (_, r) in enumerate(worst.iterrows()):
        name = f"worst_{k:02d}.png"
        render(r, name)
        r = r.copy()
        r["seconds"] = set_info.loc[tuple(r[x] for x in SET_KEYS), "seconds"]
        worst_lines.append(f"{k + 1}. **S{r['subject']} {r['position']} {r['workout']}** (set {r['set_id']}): "
                           f"Stage 1 {int(r['count'])} vs B2 {int(r['b2_count'])} — "
                           f"{diagnose(r)}. ![](figures/{name})")
    ex_lines = []
    for _, r in ex.iterrows():
        name = f"example_{r['workout']}.png"
        render(r, name)
        ex_lines.append(f"![](figures/{name})")
    return worst_lines, ex_lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run_id> or just <run_id>")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_dir = Path(args.run) if Path(args.run).exists() else cfg["paths"]["results_dir"] / args.run
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    proc = cfg["paths"]["processed_dir"]
    hp = cfg["report"]["headline_position"]

    summary = pd.read_csv(run_dir / "summary.csv")
    per_set = pd.read_csv(run_dir / "per_set.csv")
    stats = json.loads((run_dir / "stats.json").read_text())
    eff = json.loads((run_dir / "efficiency.json").read_text()) if (run_dir / "efficiency.json").exists() else {}
    cands = pd.read_parquet(proc / "candidates.parquet")
    sets = pd.read_parquet(proc / "sets.parquet")

    # ---- main tables
    def main_table(pos: str) -> pd.DataFrame:
        return summary[summary["position"] == pos][["method", *MAIN_COLS]].rename(columns=MAIN_COLS)

    b2 = per_set[(per_set["method"] == "B2") & per_set["strong"]]
    b2_note = f"B2 is the reference for the proxy columns ({len(b2)} strong sets, all positions)."

    # ---- per-workout tables (oracle mode, all sets: mean count; strong sets: MAE vs B2)
    agg = per_set[per_set["mode"] == "oracle"]
    mean_count = agg.groupby(["method", "workout"])["count"].mean().unstack().reindex(["B2", "S1"])
    strong = agg[agg["strong"]].assign(abs_err=lambda d: d["err_vs_b2"].abs())
    mae_w = strong.groupby(["method", "workout"])["abs_err"].mean().unstack().reindex(["S1"])
    plot_heatmap(mae_w, "MAE vs B2 per workout (oracle, strongly periodic sets) — proxy", fig_dir / "heatmap_mae_vs_b2.png")
    plot_heatmap(mean_count, "Mean count per set (oracle, all sets)", fig_dir / "heatmap_mean_count.png", "{:.0f}")

    worst_lines, ex_lines = failure_and_examples(cfg, per_set, cands, sets, fig_dir)

    lines = [
        "# Rep counting: Stage-1 peak detection",
        "",
        "> **Read this first.** RecGym has no rep-count or rep-timestamp labels and **no manual annotation was "
        "done**. Every number below is either *label-free* (false alarms in `Null` time, runtime) or *proxy* "
        "(agreement with the spectral count B2). None of them is an accuracy against human ground truth. "
        "Columns derived from B2 are marked as such.",
        "",
        "## Method",
        "",
        "- **Stage 1 (S1)** — exercise-agnostic: per-recording z-scoring, 0.1–3 Hz zero-phase Butterworth, PCA → PC1 "
        "(sign-fixed), local period from the unbiased ACF (FFT cross-check, median-smoothed), adaptive "
        "`find_peaks` (distance 0.5·T, prominence 0.3·IQR; permissive, recall-oriented defaults). The count is "
        "the number of peaks.",
        "- **B2** — spectral count `round(duration / T_ACF)` per set (no timestamps).",
        "- **Segmentation** — `oracle` uses the `Workout` labels; `auto` uses a label-free sliding-window ACF "
        "detector with hysteresis.",
        "",
        "## Main results",
        "",
        f"### {hp.capitalize()} (headline)",
        "",
        md_table(main_table(hp)),
        "",
        "### All positions",
        "",
        md_table(main_table("all")),
        "",
        "Column meaning: *FA/min Null (auto)* — Stage-1 peaks per minute inside `Null` (no exercise) time after "
        "label-free segmentation; a real error rate. *MAE/OBO vs B2* — per-set count agreement with the "
        "spectral estimate on strongly periodic sets only (proxy). " + b2_note,
        "",
        "## Per-workout",
        "",
        "![](figures/heatmap_mae_vs_b2.png)",
        "",
        "![](figures/heatmap_mean_count.png)",
        "",
        "## Statistics (proxy reference B2, strong oracle sets)",
        "",
        "95% subject-bootstrap CIs of the Stage-1 |count − B2| (1000 resamples):",
        "",
        md_table(pd.DataFrame([{"method|position": k, "MAE CI": f"[{v['MAE'][0]:.2f}, {v['MAE'][1]:.2f}]",
                                "OBO CI": f"[{v['OBO'][0]:.3f}, {v['OBO'][1]:.3f}]"}
                               for k, v in stats.get("bootstrap_95ci", {}).items()])),
        "",
        "## Efficiency",
        "",
        "```json",
        json.dumps(eff, indent=2),
        "```",
        "",
        "## Examples (wrist, oracle)",
        "",
        "Dots are the Stage-1 candidate peaks.",
        "",
        *ex_lines,
        "",
        f"## Failure analysis: {len(worst_lines)} sets with the largest |S1 − B2| (strong sets)",
        "",
        "Diagnoses are automatic heuristics; check the plots.",
        "",
        *worst_lines,
        "",
        "## Limitations",
        "",
        "- No human rep labels: count accuracy is unknown. Annotating a subset (§1.3 option 2) is the only way to "
        "measure it.",
        "- B2 and Stage 1 share the same ACF period estimate, so proxy agreement with B2 is optimistic.",
        "- Cardio activities (Riding, Running, Walking, StairClimber) are counted as cycles.",
    ]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
