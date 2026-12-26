"""The batch rep counters as one callable, and the summaries the benchmarks share.

``predict`` runs any fixed or tuned method on one set; ``build_combos`` enumerates the fixed methods
and every tuning-grid point. Both the offline MM-Fit benchmark and the streaming benchmark use them.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from repcount.baselines.counters import guide_count, moving_average_count, naive_peaks_count, spectral_count
from repcount.eval.metrics import count_metrics, holm
from repcount.signal.pca import pc1
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import IMU_IDX

STAGE1 = {"S1-v1", "S1-v1-tuned", "S1-v2", "S1-v2-TSM"}
SET_KEYS = ["workout", "device", "set_id"]


def with_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep copy of ``base`` with dotted keys such as ``peaks.alpha`` replaced."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        *path, leaf = key.split(".")
        d = out
        for p in path:
            d = d[p]
        d[leaf] = value
    return out


def build_combos(cfg: dict[str, Any], v1_signal: dict[str, Any],
                 extra_bases: dict[str, dict[str, Any]] | None = None) -> list[tuple[str, dict, dict]]:
    """``(method, overrides, params)`` for every fixed method and every tuning-grid point.

    ``extra_bases`` maps further grid methods (present in ``tuning.grids``) to their base parameters.
    """
    m = cfg["methods"]
    combos = [("B2", {}, cfg["signal"]), ("B4", {}, m["B4"]), ("S1-v1", {}, v1_signal)]
    bases = {"B1": m["B1"], "B3": m["B3"], "S1-v1-tuned": v1_signal, "S1-v2": cfg["signal"], **(extra_bases or {})}
    for method, space in cfg["tuning"]["grids"].items():
        for values in itertools.product(*space.values()):
            over = dict(zip(space, values))
            combos.append((method, over, with_overrides(bases[method], over)))
    return combos


def predict(method: str, p: dict[str, Any], raw: np.ndarray, pre: np.ndarray | None, fs: float) -> int:
    """Count of one set; ``raw`` is the resampled ``(N, 6)`` set, ``pre`` its preprocessed ``(N, 9)`` slice."""
    if method == "B1":
        return naive_peaks_count(raw, fs, p)
    if method == "B2":
        return spectral_count(pc1(pre[:, IMU_IDX]), fs, p["period"])
    if method == "B3":
        return moving_average_count(raw, fs, p)
    if method == "B4":
        return guide_count(raw, fs, p)
    return len(run_stage1(pre, fs, {"signal": p}).cand)


def band_key(method: str, p: dict[str, Any]) -> tuple | None:
    """Session preprocessing a method needs (Stage 1 and B2), keyed by its preprocessing settings."""
    return (tuple(p["bandpass"]), p["bandpass_order"], p["standardize"]) if method in STAGE1 | {"B2"} else None


def metrics_by(ps: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{**dict(zip(by, key)), **count_metrics(g["reps"], g["count"])}
                         for key, g in ps.groupby(by, sort=False)])


def wilcoxon_vs(ps: pd.DataFrame, ref: str, methods: list[str]) -> dict[str, float]:
    """Holm-adjusted paired Wilcoxon p-values of per-set |error|, ``ref`` against each method."""
    ae = ps.assign(ae=ps["err"].abs()).pivot_table(index=SET_KEYS, columns="method", values="ae")
    pvals = {m: float(wilcoxon(ae[ref], ae[m]).pvalue) for m in methods if m != ref and (ae[m] != ae[ref]).any()}
    return holm(pvals)


def fmt_table(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_markdown(index=False)
