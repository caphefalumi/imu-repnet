"""Benchmark Stage 1 against the spectral count (B2), without human labels.

There is no rep ground truth, so the benchmark reports label-free and proxy metrics:
  * false alarms per minute inside Null time in auto mode (Null is rep-free by definition);
  * per-set count agreement with the spectral estimate (B2) on strongly periodic sets (proxy);
  * Stage-1 runtime per minute of signal.

Writes ``config.yaml``, ``per_set.csv``, ``summary.csv``, ``stats.json`` and ``efficiency.json``
into ``results/<run>/``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import yaml

from repcount.config import load_config
from repcount.data.loading import iter_recordings, load_raw
from repcount.eval.counting import counts_per_set
from repcount.eval.metrics import bootstrap_by_subject, count_metrics
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording
from repcount.signal.segment import detect_active_segments

SET_KEYS = ["subject", "position", "session", "set_id"]


def evaluate(
    cands: pd.DataFrame, sets: pd.DataFrame, recs: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage-1 summary rows (one per position) and per-set counts (mode x set)."""
    auto_null = ((cands["mode"] == "auto") & (cands["workout"] == cfg["data"]["null_label"])).to_numpy()

    base_sets = sets.set_index(SET_KEYS)
    per_set_rows, summary = [], []
    for mode in ["oracle", "auto"]:
        cnt = counts_per_set(cands, mode).reindex(base_sets.index, fill_value=0)
        per_set_rows.append(base_sets[["workout", "acf_strength", "b2_count", "s1_count"]].assign(
            method="S1", mode=mode, count=cnt.to_numpy()).reset_index())
    for pos in ["all", *sorted(cands["position"].unique())]:
        pm = np.ones(len(cands), bool) if pos == "all" else (cands["position"] == pos).to_numpy()
        rp = recs if pos == "all" else recs[recs["position"] == pos]
        summary.append({"method": "S1", "position": pos,
                        "FA_per_min_null_auto": (auto_null & pm).sum() / (rp["null_s"].sum() / 60)})
    per_set = pd.concat(per_set_rows, ignore_index=True)
    per_set["strong"] = per_set["acf_strength"] >= cfg["eval"]["strong_set_min_acf"]
    per_set["err_vs_b2"] = per_set["count"] - per_set["b2_count"]

    # proxy count agreement on strong sets
    summary_df = pd.DataFrame(summary)
    for mode in ["oracle", "auto"]:
        for i, r in summary_df.iterrows():
            ps = per_set[(per_set["mode"] == mode) & per_set["strong"]]
            if r["position"] != "all":
                ps = ps[ps["position"] == r["position"]]
            for k, v in count_metrics(ps["b2_count"], ps["count"]).items():
                summary_df.loc[i, f"proxy_{mode}_{k}"] = v
    return summary_df, per_set


def statistics(per_set: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Subject-bootstrap CIs of the Stage-1 |count - B2| on strong oracle sets."""
    seed, n_boot = cfg["seed"], 1000
    ps = per_set[(per_set["method"] == "S1") & (per_set["mode"] == "oracle") & per_set["strong"]].copy()
    ps["abs_err"] = ps["err_vs_b2"].abs()
    out: dict[str, Any] = {"reference": "B2 spectral count (proxy, not ground truth)", "sets": "strong, oracle"}
    out["bootstrap_95ci"] = {}
    for pos in ["all", cfg["report"]["headline_position"]]:
        d = ps if pos == "all" else ps[ps["position"] == pos]
        out["bootstrap_95ci"][f"S1|{pos}"] = {
            "MAE": bootstrap_by_subject(d, lambda x: x["abs_err"].mean(), n_boot, seed),
            "OBO": bootstrap_by_subject(d, lambda x: (x["abs_err"] <= 1).mean(), n_boot, seed),
        }
    return out


def efficiency(cfg: dict[str, Any], cands: pd.DataFrame, recs: pd.DataFrame) -> dict[str, Any]:
    """Stage-1 runtime per minute of signal (auto mode, end to end) and the auto-mode candidate rate."""
    e = cfg["efficiency"]
    df = load_raw(cfg)
    d = cfg["data"]
    fs = d["fs"]
    t_total, minutes = 0.0, 0.0
    for k, (_, rec) in enumerate(iter_recordings(df, cfg)):
        if k >= e["stage1_recordings"]:
            break
        imu, c1 = rec[d["imu_cols"]].to_numpy(np.float64), rec[d["extra_cols"][0]].to_numpy(np.float64)
        t0 = time.perf_counter()
        xa = preprocess_recording(imu, c1, fs, cfg)
        for a, b in detect_active_segments(xa[:, :6], fs, cfg):
            run_stage1(xa[a:b], fs, cfg)
        t_total += time.perf_counter() - t0
        minutes += len(rec) / fs / 60
    cand_per_min = (cands["mode"] == "auto").sum() / (recs["n"].sum() / fs / 60)
    return {
        "auto_candidates_per_min_signal": float(cand_per_min),
        "stage1_ms_per_min_signal": t_total / minutes * 1e3,
        "setup": f"wall time over the first {e['stage1_recordings']} recordings; preprocessing, "
                 "auto segmentation and Stage 1",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", help="run id (default: timestamp)")
    ap.add_argument("--skip-efficiency", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run = args.run or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = cfg["paths"]["results_dir"] / run
    run_dir.mkdir(parents=True, exist_ok=True)
    snap = {**cfg, "paths": {k: str(v) for k, v in cfg["paths"].items()}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False))
    proc = cfg["paths"]["processed_dir"]
    cands = pd.read_parquet(proc / "candidates.parquet")
    sets = pd.read_parquet(proc / "sets.parquet")
    recs = pd.read_parquet(proc / "recordings.parquet")

    summary, per_set = evaluate(cands, sets, recs, cfg)
    # B2 (spectral count) as its own method row in per_set
    b2 = per_set[per_set["method"] == "S1"].assign(method="B2", count=lambda d: d["b2_count"], err_vs_b2=0)
    per_set = pd.concat([per_set, b2[b2["mode"] == "oracle"]], ignore_index=True)
    per_set.to_csv(run_dir / "per_set.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    (run_dir / "stats.json").write_text(json.dumps(statistics(per_set, cfg), indent=2))
    if not args.skip_efficiency:
        (run_dir / "efficiency.json").write_text(json.dumps(efficiency(cfg, cands, recs), indent=2))

    cols = ["method", "position", "FA_per_min_null_auto", "proxy_oracle_MAE", "proxy_oracle_OBO", "proxy_auto_MAE"]
    print(summary[summary["position"].isin(["all", cfg["report"]["headline_position"]])][cols].round(3).to_string(index=False))
    print(f"run: {run}")


if __name__ == "__main__":
    main()
