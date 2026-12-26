"""Adaptive candidate-peak detection on the PC1 signal."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


@dataclass
class Candidates:
    """Candidate rep peaks of one segment; all arrays share the same length."""

    idx: np.ndarray          # sample index within the segment
    period_s: np.ndarray     # local period at the peak
    prominence: np.ndarray
    width: np.ndarray        # samples, at ``width_rel_height``
    robust_amp: np.ndarray   # rolling IQR of PC1 at the peak

    def __len__(self) -> int:
        return len(self.idx)


def rolling_iqr(x: np.ndarray, win: int) -> np.ndarray:
    """Centered rolling inter-quartile range."""
    r = pd.Series(x).rolling(max(win, 2), center=True, min_periods=1)
    return (r.quantile(0.75) - r.quantile(0.25)).to_numpy()


def suppress_close_peaks(idx: np.ndarray, score: np.ndarray, min_dist: np.ndarray) -> np.ndarray:
    """Greedy non-maximum suppression with a per-peak minimum distance.

    Peaks are visited by decreasing ``score``; a peak is kept unless a kept peak lies closer than
    its own ``min_dist``. Returns a boolean keep mask.
    """
    keep = np.zeros(len(idx), dtype=bool)
    kept_pos: list[int] = []
    for i in np.argsort(-score, kind="stable"):
        j = bisect.bisect_left(kept_pos, idx[i])
        near = [kept_pos[k] for k in (j - 1, j) if 0 <= k < len(kept_pos)]
        if all(abs(p - idx[i]) >= min_dist[i] for p in near):
            keep[i] = True
            bisect.insort(kept_pos, int(idx[i]))
    return keep


def detect_candidates(
    x: np.ndarray, period_s: np.ndarray, fs: float, cfg: dict[str, Any]
) -> Candidates:
    """Find peaks of ``x`` with prominence >= beta * local IQR and spacing >= alpha * local period."""
    pk = cfg["signal"]["peaks"]
    idx, _ = signal.find_peaks(x)
    if len(idx) == 0:
        e = np.array([])
        return Candidates(idx.astype(int), e, e, e, e)
    prom = signal.peak_prominences(x, idx)[0]
    iqr = rolling_iqr(x, int(pk["iqr_window_s"] * fs))[idx]
    ok = prom >= pk["beta"] * iqr
    idx, prom, iqr = idx[ok], prom[ok], iqr[ok]
    keep = suppress_close_peaks(idx, prom, pk["alpha"] * period_s[idx] * fs)
    idx, prom, iqr = idx[keep], prom[keep], iqr[keep]
    order = np.argsort(idx)
    idx, prom, iqr = idx[order], prom[order], iqr[order]
    width = signal.peak_widths(x, idx, rel_height=pk["width_rel_height"])[0] if len(idx) else prom
    return Candidates(idx, period_s[idx], prom, width, iqr)
