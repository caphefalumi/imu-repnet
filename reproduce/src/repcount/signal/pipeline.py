"""Stage 1 on one segment: PC1 projection, local period and candidate peaks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from repcount.signal.pca import pc1
from repcount.signal.peaks import Candidates, detect_candidates
from repcount.signal.period import local_period, local_period_tsm, prefers_double_period
from repcount.signal.preprocess import C1, IMU_IDX, lowpass


@dataclass
class Stage1Result:
    """Stage-1 output for one segment. ``cand.idx`` is relative to the segment start."""

    pc1: np.ndarray          # the 1-D signal the peaks were picked on
    period_s: np.ndarray
    acf_strength: float
    n_fft_disagree: int
    cand: Candidates


def run_stage1(x: np.ndarray, fs: float, cfg: dict[str, Any], period_override: np.ndarray | None = None) -> Stage1Result:
    """PCA projection, local period and candidate peaks for a preprocessed ``(N, 9)`` segment.

    Optional steps (``signal`` config):
      * ``harmonic_margin``: double the period when the PCA channels repeat clearly better at twice
        PC1's period (see :func:`prefers_double_period`), so two movements per rep count once;
      * ``lowpass_harmonics``: low-pass PC1 at that many times the segment's rep frequency, so
        sub-movements within a rep do not become extra peaks;
      * ``polarity: max_count``: pick peaks on PC1 and on -PC1 and keep the side with more. A rep
        is an excursion away from the rest position, so N reps give N peaks on the excursion side
        but only N - 1 returns to rest on the other. ``excursion`` keeps the sign of :func:`pc1`.
    """
    s = cfg["signal"]
    cols = IMU_IDX + ([C1] if s["use_c1_in_pca"] else [])
    p = pc1(x[:, cols])
    if period_override is not None:
        period, strength, n_dis = period_override, float("nan"), 0
    elif s["period"].get("method", "acf") == "tsm":
        period, strength, n_dis = local_period_tsm(x[:, cols], fs, s["period"])
    else:
        period, strength, n_dis = local_period(p, fs, s["period"])
    if s["harmonic_margin"] is not None and np.isfinite(period).any():
        xs = x[:, cols] - x[:, cols].mean(axis=0)
        if prefers_double_period(xs, float(np.nanmedian(period)), fs, s["period"], s["harmonic_margin"]):
            period = 2 * period
    if s["lowpass_harmonics"] and np.isfinite(period).any():
        cutoff = s["lowpass_harmonics"] / np.nanmedian(period)
        if cutoff < fs / 2:
            p = lowpass(p, fs, cutoff, s["lowpass_order"])
    cand = detect_candidates(p, period, fs, cfg)
    if s["polarity"] == "max_count":
        flipped = detect_candidates(-p, period, fs, cfg)
        if len(flipped) > len(cand):
            p, cand = -p, flipped
    return Stage1Result(p, period, strength, n_dis, cand)
