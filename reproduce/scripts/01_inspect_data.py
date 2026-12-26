"""Milestone 1: schema, grouping, label distribution, set statistics and the fs sanity check.

Writes ``results/inspect/`` with ``summary.md``, CSV tables and example figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from repcount.config import load_config
from repcount.data.loading import SetSegment, extract_sets, iter_recordings, load_raw


def dominant_frequency(x: np.ndarray, fs: float, band: tuple[float, float]) -> float:
    """Peak of the channel-summed Welch PSD of mean-centered, z-scored data inside ``band``."""
    x = signal.detrend(x, axis=0)
    x = x / (x.std(axis=0, keepdims=True) + 1e-12)
    nperseg = min(len(x), int(fs * 20))
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, axis=0)
    p = p.sum(axis=1)
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(p[m])])


def acf_period(x: np.ndarray, fs: float, lag_range: tuple[float, float]) -> tuple[float, float]:
    """Period (s) and strength of the highest ACF peak of PC1 in ``lag_range``."""
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    pc = x @ vt[0]
    n = len(pc)
    full = np.correlate(pc, pc, mode="full")[n - 1 :]
    acf = full / (n - np.arange(n))  # unbiased
    acf = acf / acf[0]
    lo, hi = int(lag_range[0] * fs), min(int(lag_range[1] * fs), n // 2)
    if hi <= lo + 2:
        return float("nan"), float("nan")
    peaks, _ = signal.find_peaks(acf[lo:hi])
    if len(peaks) == 0:
        return float("nan"), float("nan")
    best = peaks[np.argmax(acf[lo:hi][peaks])]
    return (lo + best) / fs, float(acf[lo + best])


def plot_set(rec: pd.DataFrame, s: SetSegment, cfg: dict[str, Any], out: Path) -> None:
    """Raw IMU channels and C_1 around one set, with the set boundaries marked."""
    d = cfg["data"]
    fs = d["fs"]
    pad = int(5 * fs)
    lo = max(0, s.start - pad)
    hi = min(len(rec), min(s.stop, s.start + int(cfg["inspect"]["example_plot_seconds"] * fs)) + pad)
    seg = rec.iloc[lo:hi]
    t = (np.arange(lo, hi) - s.start) / fs
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for c in d["imu_cols"][:3]:
        axes[0].plot(t, seg[c] - seg[c].mean(), lw=0.8, label=c)
    for c in d["imu_cols"][3:]:
        axes[1].plot(t, seg[c] - seg[c].mean(), lw=0.8, label=c)
    for c in d["extra_cols"]:
        axes[2].plot(t, seg[c], lw=0.8, label=c)
    for ax in axes:
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.axvline((s.stop - s.start) / fs, color="k", ls="--", lw=0.8)
        ax.legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel(f"time from set start (s), fs={fs} Hz assumed")
    fig.suptitle(f"S{s.subject} {s.position} sess{s.session} set{s.set_id}: {s.workout}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, ins = cfg["data"], cfg["inspect"]
    fs = d["fs"]
    out = cfg["paths"]["results_dir"] / "inspect"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    df = load_raw(cfg)
    num_cols = d["imu_cols"] + d["extra_cols"]
    report: dict[str, Any] = {
        "n_rows": len(df),
        "columns": list(df.columns),
        "n_missing": {c: int(v) for c, v in df.isna().sum().items()},
        "ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].mean())] for c in num_cols},
        "positions": df["Position"].value_counts().to_dict(),
        "workout_rows": df[d["label_col"]].value_counts().to_dict(),
        "subjects": sorted(int(s) for s in df["Subject"].unique()),
    }

    # Is each recording one contiguous block of rows in the file?
    key_series = df[d["group_keys"]].astype(str).agg("|".join, axis=1)
    n_blocks = int((key_series != key_series.shift()).sum())
    report["n_recordings"] = int(key_series.nunique())
    report["n_contiguous_blocks"] = n_blocks

    rec_rows, set_rows = [], []
    recs: dict[tuple, pd.DataFrame] = {}
    for key, rec in iter_recordings(df, cfg):
        recs[key] = rec
        labels = rec[d["label_col"]].astype(str).to_numpy()
        x = rec[d["imu_cols"]].to_numpy(np.float64)
        jumps = np.abs(np.diff(x, axis=0)).max(axis=1)
        rec_rows.append(
            dict(
                Subject=key[0], Position=key[1], Session=key[2], n=len(rec),
                minutes=len(rec) / fs / 60, n_label_changes=int((labels[1:] != labels[:-1]).sum()),
                null_frac=float((labels == d["null_label"]).mean()),
                max_step=float(jumps.max()), p99_step=float(np.percentile(jumps, 99)),
            )
        )
        for s in extract_sets(rec, key, cfg):
            xs = rec[d["imu_cols"]].to_numpy(np.float64)[s.start : s.stop]
            f_dom = dominant_frequency(xs, fs, tuple(ins["search_band"]))
            t_acf, acf_strength = acf_period(xs, fs, (0.4, 6.0))
            set_rows.append(
                dict(**s.__dict__, seconds=s.n_samples / fs, f_dom_hz=f_dom,
                     acf_period_s=t_acf, acf_strength=acf_strength,
                     est_reps_acf=s.n_samples / fs / t_acf if t_acf == t_acf else np.nan)
            )

    # Short non-Null runs that extract_sets dropped
    short_runs = 0
    min_len = int(d["min_set_seconds"] * fs)
    for rec in recs.values():
        lab = rec[d["label_col"]].astype(str).to_numpy()
        ch = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        st, en = np.r_[0, ch], np.r_[ch, len(lab)]
        short_runs += int(sum((lab[a] != d["null_label"]) and (b - a < min_len) for a, b in zip(st, en)))
    report["n_short_runs_dropped"] = short_runs

    recs_df = pd.DataFrame(rec_rows)
    sets_df = pd.DataFrame(set_rows)
    recs_df.to_csv(out / "recordings.csv", index=False)
    sets_df.to_csv(out / "sets.csv", index=False)

    band = ins["expected_freq_band"]
    in_band = sets_df["f_dom_hz"].between(*band)
    report["fs_check"] = {
        "assumed_fs": fs,
        "frac_sets_dom_freq_in_band": float(in_band.mean()),
        "median_dom_freq_hz": float(sets_df["f_dom_hz"].median()),
        "median_acf_period_s": float(sets_df["acf_period_s"].median()),
        "pass": bool(in_band.mean() >= ins["freq_pass_fraction"]),
    }

    per_workout = sets_df.groupby("workout").agg(
        n_sets=("set_id", "size"), median_s=("seconds", "median"),
        median_f_hz=("f_dom_hz", "median"), median_T_s=("acf_period_s", "median"),
        median_acf=("acf_strength", "median"), median_est_reps=("est_reps_acf", "median"),
    )
    per_workout.to_csv(out / "per_workout.csv")
    per_pos = sets_df.groupby(["position", "workout"]).size().unstack(fill_value=0)
    per_pos.to_csv(out / "sets_per_position_workout.csv")
    combos = sets_df.groupby(["subject", "position", "workout"]).size()
    report["n_sets_total"] = len(sets_df)
    report["n_subject_position_workout_combos"] = len(combos)
    report["sets_per_combo"] = {"min": int(combos.min()), "median": float(combos.median()), "max": int(combos.max())}
    report["min_annotation_sets_for_2_per_combo"] = int(np.minimum(combos, 2).sum())

    # Example plots: one random set per workout, up to n_example_plots
    picks = sets_df.groupby("workout").sample(1, random_state=cfg["seed"]).head(ins["n_example_plots"])
    for _, r in picks.iterrows():
        s = SetSegment(r.subject, r.position, r.session, r.set_id, r.workout, r.start, r.stop)
        rec = recs[(r.subject, r.position, r.session)]
        plot_set(rec, s, cfg, out / "figures" / f"set_{r.workout}_S{r.subject}_{r.position}_{r.session}_{r.set_id}.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    for w, g in sets_df.groupby("workout"):
        ax.scatter(g["f_dom_hz"], g["acf_strength"], s=8, label=w, alpha=0.6)
    ax.axvspan(*band, color="grey", alpha=0.15)
    ax.set_xlabel(f"dominant frequency (Hz) at fs={fs}")
    ax.set_ylabel("ACF peak strength")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fs_check.png", dpi=110)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    md = [
        "# Data inspection", "",
        f"- Rows: {report['n_rows']:,}; recordings: {report['n_recordings']}; "
        f"contiguous row blocks in file: {n_blocks}",
        f"- Subjects: {report['subjects']}",
        f"- Positions (rows): {report['positions']}",
        f"- Missing values: {sum(report['n_missing'].values())}",
        f"- Sets (>= {d['min_set_seconds']} s): {report['n_sets_total']}; short non-Null runs dropped: {short_runs}",
        f"- Subject x position x workout combos: {report['n_subject_position_workout_combos']}, "
        f"sets/combo {report['sets_per_combo']}",
        "", "## fs check", "", "```", json.dumps(report["fs_check"], indent=2), "```",
        "", "## Per workout", "", per_workout.round(3).to_markdown(),
        "", "## Sets per position x workout", "", per_pos.to_markdown(),
        "", "## Recordings", "", recs_df.round(3).to_markdown(index=False),
        "", "## Channel ranges [min, max, mean]", "",
        *[f"- {c}: {v}" for c, v in report["ranges"].items()],
    ]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:12]))
    print(json.dumps(report["fs_check"], indent=2))
    print(per_workout.round(3).to_string())


if __name__ == "__main__":
    main()
