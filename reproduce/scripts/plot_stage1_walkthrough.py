"""Figure of Stage 1 v2 on one MM-Fit set, step by step (default: docs/figures/stage1_v2_walkthrough.png).

Recomputes the steps of :func:`repcount.signal.pipeline.run_stage1` to plot the intermediate
signals and checks that the final count matches ``run_stage1``. The original Stage 1 (v1) is
shown on the same set for contrast.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repcount.config import REPO_ROOT, load_config
from repcount.data.mmfit import load_labels, session_imu, session_sets
from repcount.signal.pca import pc1
from repcount.signal.peaks import detect_candidates
from repcount.signal.period import estimate_period, local_period, prefers_double_period, unbiased_acf
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import IMU_IDX, lowpass, preprocess_recording

AXES = ["x", "y", "z"]
COLORS = ["#2b6cb0", "#c05621", "#2f855a"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "mmfit.yaml"))
    ap.add_argument("--workout", default="w01")
    ap.add_argument("--device", default="sw_l")
    ap.add_argument("--set-id", type=int, default=6)
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "figures" / "stage1_v2_walkthrough.png"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    v1 = load_config(cfg["paths"]["stage1_v1_config"])
    d, s = cfg["data"], cfg["signal"]
    fs, root = d["fs"], cfg["paths"]["root"]

    frame, x = session_imu(root, args.workout, args.device, fs)
    sets = session_sets(load_labels(root, args.workout), frame, args.workout, int(d["min_set_seconds"] * fs))
    in_set = np.zeros(len(x), dtype=bool)
    for st in sets:
        in_set[st.start : st.stop] = True
    st = next(st for st in sets if st.set_id == args.set_id)
    raw = x[st.start : st.stop]
    seg = preprocess_recording(x, np.zeros(len(x)), fs, cfg, mask=in_set)[st.start : st.stop]
    t = np.arange(len(seg)) / fs

    # ---- the steps of run_stage1, kept separately for plotting
    p = pc1(seg[:, IMU_IDX])
    period, _, _ = local_period(p, fs, s["period"])
    if s["harmonic_margin"] is not None:
        xs = seg[:, IMU_IDX] - seg[:, IMU_IDX].mean(axis=0)
        if prefers_double_period(xs, float(np.nanmedian(period)), fs, s["period"], s["harmonic_margin"]):
            period = 2 * period
    cutoff = s["lowpass_harmonics"] / np.nanmedian(period)
    smooth = lowpass(p, fs, cutoff, s["lowpass_order"])
    pos = detect_candidates(smooth, period, fs, cfg)
    neg = detect_candidates(-smooth, period, fs, cfg)
    kept_neg = len(neg) > len(pos)
    count = len(neg) if kept_neg else len(pos)
    assert count == len(run_stage1(seg, fs, cfg).cand), "walkthrough no longer matches run_stage1"

    acf = unbiased_acf(p, int(len(p) * s["period"]["max_lag_frac"]))
    t_global, _ = estimate_period(p, fs, s["period"])
    seg_v1 = preprocess_recording(x, np.zeros(len(x)), fs, v1, mask=in_set)[st.start : st.stop]
    res_v1 = run_stage1(seg_v1, fs, v1)

    # ---- figure
    fig, axs = plt.subplots(8, 1, figsize=(11, 19),
                            gridspec_kw={"hspace": 0.62, "height_ratios": [1, 1, 1, 1, 1, 1, 1.2, 0.75]})
    fig.suptitle(f"Stage 1 v2, step by step: MM-Fit {args.workout}, {args.device} watch, set {st.set_id} "
                 f"({st.exercise}, {st.reps} labelled reps) → {count} counted", fontsize=12.5, y=0.995)

    def panel(ax, title: str) -> None:
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8.5)

    for i in range(3):
        axs[0].plot(t, raw[:, i], lw=0.8, color=COLORS[i], label=f"acc {AXES[i]}")
        axs[1].plot(t, raw[:, 3 + i], lw=0.8, color=COLORS[i], label=f"gyro {AXES[i]}")
    panel(axs[0], f"1. Input: accelerometer, resampled to {fs:.0f} Hz (gravity still included)")
    axs[0].set_ylabel("m/s²", fontsize=9)
    panel(axs[1], "1. Input: gyroscope, on the same grid")
    axs[1].set_ylabel("rad/s", fontsize=9)

    for i in range(3):
        axs[2].plot(t, seg[:, i], lw=0.8, color=COLORS[i], label=f"acc {AXES[i]}")
        axs[2].plot(t, seg[:, 3 + i], lw=0.8, color=COLORS[i], ls="--", label=f"gyro {AXES[i]}")
    panel(axs[2], f"2. Centered (physical units, not z-scored) and band-passed {s['bandpass'][0]}–{s['bandpass'][1]} Hz "
                  "over the whole session")

    axs[3].plot(t, p, lw=1.0, color="#4a5568", label="PC1")
    axs[3].set_ylabel("PC1", fontsize=9)
    tw = axs[3].twinx()
    tw.plot(t, period, color="#c05621", lw=1.4, label="local period T(t)")
    tw.set_ylabel("T (s)", fontsize=9, color="#c05621")
    tw.tick_params(labelsize=8.5, colors="#c05621")
    tw.set_ylim(0, max(2 * np.nanmax(period), 1.0))
    panel(axs[3], "3–4. PC1 of the six channels (one 1-D signal) and its local period T(t)")

    lags = np.arange(len(acf)) / fs
    lo, hi = s["period"]["lag_range_s"]
    in_range = (lags >= lo) & (lags <= hi)
    axs[4].plot(lags, acf, color="#4a5568", lw=1.0)
    axs[4].axvspan(lo, min(hi, lags[-1]), color="#bee3f8", alpha=0.35, label=f"lag range {lo}–{hi} s")
    top = acf[in_range].max() if in_range.any() else np.nan
    axs[4].axhline(s["period"]["dominance_ratio"] * top, color="#c05621", ls=":", lw=1.2,
                   label=f"{s['period']['dominance_ratio']} × highest peak")
    axs[4].axvline(t_global, color="#c05621", lw=1.4, label=f"period: first peak above it, T = {t_global:.2f} s")
    axs[4].axvline(st.n_samples / fs / st.reps, color="#2f855a", ls="--", lw=1.0,
                   label=f"reference: duration / labelled reps = {st.n_samples / fs / st.reps:.2f} s")
    axs[4].set_xlabel("lag (s)", fontsize=9)
    axs[4].set_ylabel("ACF", fontsize=9)
    panel(axs[4], "4. Unbiased autocorrelation of PC1 (whole set; the same rule runs in sliding windows for T(t))")

    axs[5].plot(t, p, lw=0.7, color="#a0aec0", label="PC1")
    axs[5].plot(t, smooth, lw=1.4, color="#2d3748", label=f"low-passed at {s['lowpass_harmonics']} / median T = {cutoff:.2f} Hz")
    panel(axs[5], "5. Adaptive low-pass (new in v2): keeps the rep rhythm, removes sub-movements within a rep")

    side = -smooth if kept_neg else smooth
    other = smooth if kept_neg else -smooth
    kept, dropped = (neg, pos) if kept_neg else (pos, neg)
    axs[6].plot(t, side, lw=1.2, color="#2d3748")
    axs[6].plot(t, other, lw=0.8, color="#a0aec0", ls="--")
    axs[6].scatter(kept.idx / fs, side[kept.idx], color="#2f855a", s=36, zorder=3,
                   label=f"peaks on the kept side: {len(kept)}")
    axs[6].scatter(dropped.idx / fs, other[dropped.idx], color="#c53030", marker="x", s=36, zorder=3,
                   label=f"peaks on the flipped side: {len(dropped)}")
    panel(axs[6], f"6–7. Peaks on both polarities (prominence ≥ {s['peaks']['beta']} × IQR, spacing ≥ "
                  f"{s['peaks']['alpha']} × T); max-count polarity keeps the side with more → {count} reps")
    axs[6].set_xlabel("time in set (s)", fontsize=9)

    for ax in axs[:7]:
        ax.legend(fontsize=7.5, loc="upper right", ncol=3, framealpha=0.85)
    tw.legend(fontsize=7.5, loc="upper left", framealpha=0.85)

    # v1 on the same set, for contrast
    axs[7].plot(t, res_v1.pc1, lw=0.8, color="#718096")
    axs[7].scatter(res_v1.cand.idx / fs, res_v1.pc1[res_v1.cand.idx], color="#c53030", s=18, zorder=3)
    panel(axs[7], f"For contrast, Stage 1 v1 on the same set (z-scored, no low-pass, largest-excursion sign, "
                  f"α {v1['signal']['peaks']['alpha']}, β {v1['signal']['peaks']['beta']}): {len(res_v1.cand)} reps")
    axs[7].set_xlabel("time in set (s)", fontsize=9)
    fig.subplots_adjust(top=0.965, bottom=0.035, left=0.07, right=0.93)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}: {count} counted, {st.reps} labelled, v1 {len(res_v1.cand)}")


if __name__ == "__main__":
    main()
