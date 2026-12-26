"""Left/right wrist phase relation, to tell alternating-arm sets from sets where both arms move together."""

from __future__ import annotations

import numpy as np

from repcount.signal.preprocess import EPS, lowpass


def rotation_envelope(gyr: np.ndarray, fs: float, cutoff_hz: float, order: int) -> np.ndarray:
    """Standardized, low-passed gyroscope magnitude of ``(N, 3)`` data: how much the wrist rotates over time."""
    m = lowpass(np.linalg.norm(gyr - gyr.mean(axis=0), axis=1), fs, cutoff_hz, order)
    return (m - m.mean()) / (m.std() + EPS)


def arm_phase_correlation(gyr_l: np.ndarray, gyr_r: np.ndarray, fs: float, cutoff_hz: float, order: int) -> float:
    """Correlation of the two wrists' rotation envelopes over one set.

    Close to +1 when both arms move together; negative when they alternate (one arm moves while
    the other is still). Sign- and axis-free, so mirrored left/right sensor axes do not matter.
    """
    n = min(len(gyr_l), len(gyr_r))
    el = rotation_envelope(gyr_l[:n], fs, cutoff_hz, order)
    er = rotation_envelope(gyr_r[:n], fs, cutoff_hz, order)
    return float(np.corrcoef(el, er)[0, 1])


def best_arm_lag(gyr_l: np.ndarray, gyr_r: np.ndarray, fs: float, cutoff_hz: float, order: int,
                 max_lag_s: float) -> float:
    """Shift (s) of the right envelope against the left, within ``±max_lag_s``, that maximizes their correlation.

    Over sets where both arms move together, a consistently non-zero value means the two watches'
    clocks are offset, which also shifts one watch's set boundaries.
    """
    n = min(len(gyr_l), len(gyr_r))
    el = rotation_envelope(gyr_l[:n], fs, cutoff_hz, order)
    er = rotation_envelope(gyr_r[:n], fs, cutoff_hz, order)
    lags = np.arange(-int(max_lag_s * fs), int(max_lag_s * fs) + 1)
    lags = lags[np.abs(lags) < n // 2]
    corr = [np.corrcoef(el[max(0, k) : n + min(0, k)], er[max(0, -k) : n - max(0, k)])[0, 1] for k in lags]
    return float(lags[int(np.nanargmax(corr))] / fs)
