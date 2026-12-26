"""One-to-one matching of detected and reference rep events (for annotated data)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_events(det: np.ndarray, ref: np.ndarray, tol: np.ndarray | float) -> tuple[int, int, int]:
    """Hungarian matching of detections to references within ``tol`` samples.

    ``tol`` may be a scalar or one value per reference event. Returns ``(tp, fp, fn)``.
    """
    det, ref = np.asarray(det, float), np.asarray(ref, float)
    if len(det) == 0 or len(ref) == 0:
        return 0, len(det), len(ref)
    tol = np.broadcast_to(np.asarray(tol, float), ref.shape)
    dist = np.abs(det[:, None] - ref[None, :])
    allowed = dist <= tol[None, :]
    cost = np.where(allowed, dist, 1e9)
    r, c = linear_sum_assignment(cost)
    tp = int(allowed[r, c].sum())
    return tp, len(det) - tp, len(ref) - tp
