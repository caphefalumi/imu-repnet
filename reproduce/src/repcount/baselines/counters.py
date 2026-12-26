"""Baseline rep counters for one set.

B1, B3 and B4 take the raw ``(N, 6)`` set signal ``[acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z]``
at ``fs``; B2 takes a 1-D projection (PC1 of the preprocessed set). B0, the constant count,
needs no signal and lives in the benchmark script.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from repcount.signal.period import estimate_period
from repcount.signal.preprocess import lowpass


def acc_magnitude(x: np.ndarray) -> np.ndarray:
    """Mean-removed accelerometer magnitude: orientation-free, gravity's constant part removed."""
    m = np.linalg.norm(x[:, :3], axis=1)
    return m - m.mean()


def naive_peaks_count(x: np.ndarray, fs: float, p: dict[str, Any]) -> int:
    """B1: peaks of the low-passed accelerometer magnitude with fixed (non-adaptive) spacing and prominence."""
    m = lowpass(acc_magnitude(x), fs, p["lowpass_hz"], p["order"])
    idx, _ = signal.find_peaks(m, distance=max(int(p["distance_s"] * fs), 1),
                               prominence=p["prominence_std"] * m.std())
    return len(idx)


def spectral_count(sig: np.ndarray, fs: float, period_cfg: dict[str, Any]) -> int:
    """B2: set duration divided by the ACF period of the whole set (no peak timestamps)."""
    t, _ = estimate_period(sig, fs, period_cfg)
    return int(round(len(sig) / fs / t)) if np.isfinite(t) and t > 0 else 0


def moving_average_count(x: np.ndarray, fs: float, p: dict[str, Any]) -> int:
    """B3: upward crossings of the moving-averaged accelerometer magnitude through its mean.

    A crossing counts only after the signal has gone below ``-h`` and then above ``+h``, with
    ``h = hysteresis_std`` standard deviations, so jitter around the mean is not counted.
    """
    w = max(int(p["window_s"] * fs), 1)
    s = np.convolve(acc_magnitude(x), np.ones(w) / w, mode="same")
    h = p["hysteresis_std"] * s.std()
    state = np.sign(s) * (np.abs(s) > h)  # -1 below the band, +1 above, 0 inside
    state = state[state != 0]
    return int(np.sum((state[1:] > 0) & (state[:-1] < 0)))


def guide_count(x: np.ndarray, fs: float, p: dict[str, Any]) -> int:
    """B4: the reference peak counter of REP_COUNTING.md section 6 (accelerometer only).

    PC1 of the accelerometer, fixed low-pass, period from the highest (biased) ACF value in
    ``lag_range_s``, ``find_peaks`` with spacing ``distance_periods * period`` and prominence
    ``prominence_std * std``, counted on both polarities and the larger count kept.
    """
    a = x[:, :3] - x[:, :3].mean(axis=0)
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    s = lowpass(a @ vt[0], fs, p["lowpass_hz"], p["order"])
    ac = np.correlate(s, s, "full")[len(s) - 1 :]
    lo, hi = int(p["lag_range_s"][0] * fs), int(p["lag_range_s"][1] * fs)
    if len(ac) <= lo:
        return 0
    period = lo + int(np.argmax(ac[lo:hi]))
    dist = max(int(p["distance_periods"] * period), 1)
    return max(len(signal.find_peaks(v, distance=dist, prominence=p["prominence_std"] * v.std())[0])
               for v in (s, -s))
