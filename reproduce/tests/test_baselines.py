"""Baseline counters on a synthetic set with a known number of reps."""

from __future__ import annotations

import numpy as np

from repcount.baselines.counters import guide_count, moving_average_count, naive_peaks_count, spectral_count
from repcount.config import REPO_ROOT, load_config
from repcount.signal.pca import pc1

CFG = load_config(REPO_ROOT / "configs" / "mmfit.yaml")
FS = 100.0
N_REPS, PERIOD = 10, 2.0


def synthetic_set() -> np.ndarray:
    """``(N, 6)`` [acc, gyr]: gravity on z plus one rep per period, starting and ending at rest."""
    rng = np.random.default_rng(0)
    t = np.arange(int(N_REPS * PERIOD * FS)) / FS
    rep = -np.cos(2 * np.pi * t / PERIOD)
    acc = np.column_stack([0.3 * rep, 0.1 * rep, 9.81 + 2.0 * rep])
    gyr = np.column_stack([1.5 * np.gradient(rep, t), 0.2 * rep, 0.1 * rep])
    return np.column_stack([acc, gyr]) + 0.02 * rng.normal(size=(len(t), 6))


def test_naive_peaks() -> None:
    assert naive_peaks_count(synthetic_set(), FS, CFG["methods"]["B1"]) == N_REPS


def test_moving_average() -> None:
    assert moving_average_count(synthetic_set(), FS, CFG["methods"]["B3"]) == N_REPS


def test_spectral() -> None:
    x = synthetic_set()
    assert spectral_count(pc1(x[:, :3] - x[:, :3].mean(axis=0)), FS, CFG["signal"]["period"]) == N_REPS


def test_guide_reference() -> None:
    assert guide_count(synthetic_set(), FS, CFG["methods"]["B4"]) == N_REPS


def test_counters_survive_a_short_flat_set() -> None:
    x = np.zeros((int(1.0 * FS), 6))
    x[:, 2] = 9.81
    for n in (naive_peaks_count(x, FS, CFG["methods"]["B1"]), moving_average_count(x, FS, CFG["methods"]["B3"]),
              guide_count(x, FS, CFG["methods"]["B4"])):
        assert n >= 0
