"""Label-free activity segmentation from windowed autocorrelation strength."""

from __future__ import annotations

from typing import Any

import numpy as np

from repcount.signal.pca import batch_pc1
from repcount.signal.period import batch_unbiased_acf


def window_activity(x: np.ndarray, fs: float, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """ACF-strength score per sliding window of ``(N, C)`` data; returns ``(starts, score)``.

    The score is the highest ACF peak of the window's PC1 inside the plausible lag range, or 0 when
    the window's RMS is below ``min_rms``.
    """
    a = cfg["signal"]["auto"]
    lags = cfg["signal"]["period"]["lag_range_s"]
    win, hop = int(a["window_s"] * fs), int(a["hop_s"] * fs)
    if len(x) < win:
        return np.zeros(0, dtype=int), np.zeros(0)
    starts = np.arange(0, len(x) - win + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(x, win, axis=0)[starts]  # (B, C, W)
    frames = frames.transpose(0, 2, 1)
    rms = np.sqrt((frames**2).mean(axis=(1, 2)))
    acf = batch_unbiased_acf(batch_pc1(frames), win // 2)
    lo = int(np.ceil(lags[0] * fs))
    hi = min(int(lags[1] * fs), acf.shape[1] - 2)
    seg = acf[:, lo : hi + 1]
    left, mid, right = acf[:, lo - 1 : hi], seg, acf[:, lo + 1 : hi + 2]
    is_peak = (mid > left) & (mid >= right)
    score = np.where(is_peak, mid, 0.0).max(axis=1)
    score[rms < a["min_rms"]] = 0.0
    return starts, score


def hysteresis(score: np.ndarray, on: float, off: float) -> np.ndarray:
    """Boolean state that switches on at ``score >= on`` and off at ``score < off``."""
    state = np.zeros(len(score), dtype=bool)
    active = False
    for i, s in enumerate(score):
        active = s >= on if not active else s >= off
        state[i] = active
    return state


def mask_to_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/stop (exclusive) of every run of True."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def detect_active_segments(x: np.ndarray, fs: float, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """Active (repetitive-motion) segments of a recording as ``(start, stop)`` sample ranges."""
    a = cfg["signal"]["auto"]
    n = len(x)
    starts, score = window_activity(x, fs, cfg)
    state = hysteresis(score, a["on_thresh"], a["off_thresh"])
    win, hop, pad = int(a["window_s"] * fs), int(a["hop_s"] * fs), int(a["pad_s"] * fs)
    mask = np.zeros(n, dtype=bool)
    for s in starts[state]:
        c = s + win // 2
        mask[max(0, c - hop // 2 - pad) : min(n, c + hop - hop // 2 + pad)] = True
    runs = mask_to_runs(mask)
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] < a["merge_gap_s"] * fs:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(int(s), int(e)) for s, e in merged if e - s >= a["min_duration_s"] * fs]
