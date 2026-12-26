"""1-D projection of multi-channel IMU data onto its first principal component."""

from __future__ import annotations

import numpy as np


def pc1(x: np.ndarray) -> np.ndarray:
    """Project ``(N, C)`` data onto PC1, with the sign set so the largest excursion is positive."""
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    p = xc @ vt[0]
    if p[np.argmax(np.abs(p))] < 0:
        p = -p
    return p


def batch_pc1(windows: np.ndarray) -> np.ndarray:
    """PC1 projection of every window in a ``(B, W, C)`` stack (sign is not fixed)."""
    xc = windows - windows.mean(axis=1, keepdims=True)
    cov = np.einsum("bwc,bwd->bcd", xc, xc)
    _, vecs = np.linalg.eigh(cov)
    return np.einsum("bwc,bc->bw", xc, vecs[:, :, -1])
