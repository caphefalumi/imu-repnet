"""Per-recording preprocessing: standardization, derived magnitudes, zero-phase band-pass."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

EPS = 1e-8

# Order of the channels returned by ``preprocess_recording``.
CHANNELS = ["A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "acc_mag", "gyr_mag", "C_1"]
IMU_IDX = list(range(6))
ACC_MAG, GYR_MAG, C1 = 6, 7, 8


def standardize(x: np.ndarray, mask: np.ndarray | None = None, scale: bool = True) -> np.ndarray:
    """Mean-center (and, with ``scale``, scale) each column, with statistics from the rows in ``mask`` (or all rows)."""
    ref = x if mask is None or not mask.any() else x[mask]
    xc = x - ref.mean(axis=0)
    return xc / (ref.std(axis=0) + EPS) if scale else xc


def bandpass(x: np.ndarray, fs: float, band: tuple[float, float], order: int) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0 (second-order sections for stability)."""
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth low-pass along axis 0."""
    sos = signal.butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def preprocess_recording(
    imu: np.ndarray,
    c1: np.ndarray,
    fs: float,
    cfg: dict[str, Any],
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return the filtered ``(N, 9)`` channel matrix ordered as :data:`CHANNELS`.

    ``mask`` selects the samples used for standardization statistics (non-Null samples in
    oracle mode); ``None`` uses the whole recording, as at inference time. With
    ``signal.standardize`` off, channels are only mean-centered and keep their physical units, so
    PC1 weights each axis by how much it actually moves.
    """
    s = cfg["signal"]
    z = standardize(np.column_stack([imu, c1]).astype(np.float64), mask, s["standardize"])
    acc_mag = np.linalg.norm(z[:, 0:3], axis=1)
    gyr_mag = np.linalg.norm(z[:, 3:6], axis=1)
    mags = standardize(np.column_stack([acc_mag, gyr_mag]), mask, s["standardize"])
    x = np.column_stack([z[:, :6], mags, z[:, 6]])
    return bandpass(x, fs, tuple(s["bandpass"]), s["bandpass_order"])
