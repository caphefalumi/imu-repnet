"""Per-sample rep density of a labelled set: the training target of IMU-RepNet.

MM-Fit labels one count per set. Where Stage 1 v2 finds exactly that many peaks, its peak intervals
give the local tempo; otherwise pacing is taken as uniform. In both cases the density is rescaled so
it integrates to exactly the labelled count: the label, not the pseudo-events, sets the count.
"""

from __future__ import annotations

import numpy as np


def density_from_events(n: int, fs: float, reps: int, events: np.ndarray | None) -> np.ndarray:
    """Rep density (reps/s) of each of ``n`` samples at ``fs``, integrating to ``reps``.

    ``events`` are sample indices of pseudo rep events. With fewer than two, or none, the pacing
    is uniform. Samples before the first and after the last event take the nearest interval's tempo.
    """
    if n == 0:
        return np.zeros(0)
    if events is None or len(events) < 2:
        return np.full(n, reps / (n / fs))
    e = np.sort(np.asarray(events, dtype=float))
    intervals = np.diff(e) / fs
    k = np.clip(np.searchsorted(e, np.arange(n), side="right") - 1, 0, len(intervals) - 1)
    d = 1.0 / np.maximum(intervals[k], 1e-3)
    return d * reps / (d.sum() / fs)
