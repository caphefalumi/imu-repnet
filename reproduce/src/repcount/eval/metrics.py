"""Count-level metrics, plus subject-level bootstrap and Holm correction."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def count_metrics(ref: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE, off-by-one and exact accuracy, and signed mean error of per-set counts."""
    ref, pred = np.asarray(ref, float), np.asarray(pred, float)
    err = pred - ref
    nz = ref > 0
    return {
        "n_sets": len(ref),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "MAPE": float(np.abs(err[nz] / ref[nz]).mean() * 100) if nz.any() else float("nan"),
        "OBO": float((np.abs(err) <= 1).mean()),
        "Exact": float((err == 0).mean()),
        "bias": float(err.mean()),
    }


def bootstrap_by_subject(
    df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], n: int, seed: int, col: str = "subject"
) -> tuple[float, float]:
    """95% percentile CI of ``stat`` when resampling whole subjects with replacement."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df.groupby(col)}
    keys = list(groups)
    vals = [stat(pd.concat([groups[k] for k in rng.choice(keys, len(keys))])) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
