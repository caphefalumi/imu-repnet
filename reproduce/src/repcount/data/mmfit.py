"""MM-Fit: per-set rep labels and smartwatch IMU streams on a uniform time grid.

Layout (see REP_COUNTING.md): ``<root>/wXX/wXX_labels.csv`` has one headerless row per set
(start frame, end frame, reps, exercise), and ``wXX_<device>_{acc,gyr}.npy`` hold ``(N, 5)``
arrays ``[video frame, unix ms, x, y, z]`` with non-uniform, sometimes duplicated timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_COLS = ["start_frame", "end_frame", "reps", "exercise"]


@dataclass(frozen=True)
class MMFitSet:
    """One labelled set; ``start`` and ``stop`` are sample offsets on the session grid (``stop`` exclusive)."""

    workout: str
    set_id: int
    exercise: str
    reps: int
    start: int
    stop: int

    @property
    def n_samples(self) -> int:
        return self.stop - self.start


def load_labels(root: Path, wid: str) -> pd.DataFrame:
    return pd.read_csv(root / wid / f"{wid}_labels.csv", header=None, names=LABEL_COLS)


def load_stream(root: Path, wid: str, name: str) -> np.ndarray | None:
    """``name`` such as ``sw_l_acc``; ``None`` when the session has no such file."""
    p = root / wid / f"{wid}_{name}.npy"
    return np.load(p) if p.exists() else None


def dedupe_times(t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the rows of ``v`` that share a timestamp, so that ``t`` becomes strictly increasing."""
    tu, inv = np.unique(t, return_inverse=True)
    n = np.bincount(inv)
    return tu, np.column_stack([np.bincount(inv, weights=v[:, i]) / n for i in range(v.shape[1])])


def session_imu(root: Path, wid: str, device: str, fs: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Accelerometer and gyroscope of one device, resampled onto a common uniform grid.

    Returns ``(frame, x)``: the video frame at every grid point and the ``(N, 6)`` matrix
    ``[acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z]``; ``None`` if either stream is missing.
    """
    acc, gyr = load_stream(root, wid, f"{device}_acc"), load_stream(root, wid, f"{device}_gyr")
    if acc is None or gyr is None:
        return None
    (ta, va), (tg, vg) = (dedupe_times(s[:, 1] / 1000.0, s[:, [0, 2, 3, 4]]) for s in (acc, gyr))
    grid = np.arange(max(ta[0], tg[0]), min(ta[-1], tg[-1]), 1.0 / fs)
    frame = np.interp(grid, ta, va[:, 0])
    x = np.column_stack([np.interp(grid, ta, va[:, i]) for i in (1, 2, 3)]
                        + [np.interp(grid, tg, vg[:, i]) for i in (1, 2, 3)])
    return frame, x


def session_sets(labels: pd.DataFrame, frame: np.ndarray, wid: str, min_samples: int) -> list[MMFitSet]:
    """Labelled sets as sample ranges on the grid (label frames are inclusive); short sets are dropped."""
    out = []
    for k, r in enumerate(labels.itertuples()):
        start = int(np.searchsorted(frame, r.start_frame, side="left"))
        stop = int(np.searchsorted(frame, r.end_frame, side="right"))
        if stop - start >= min_samples:
            out.append(MMFitSet(wid, k, str(r.exercise), int(r.reps), start, stop))
    return out
