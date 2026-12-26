"""Stage-1 tests on synthetic signals."""

from __future__ import annotations

import numpy as np
import pytest

from repcount.config import REPO_ROOT, load_config
from repcount.signal.period import local_period, prefers_double_period, unbiased_acf
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording
from repcount.signal.segment import detect_active_segments

CFG = load_config(REPO_ROOT / "configs" / "default.yaml")
FS = CFG["data"]["fs"]
# Stage 1 v2: the MM-Fit signal settings (adaptive low-pass, max-count polarity) at the RecGym rate
CFG_V2 = {**CFG, "signal": load_config(REPO_ROOT / "configs" / "mmfit.yaml")["signal"]}


def synthetic_imu(phase: np.ndarray, rng: np.random.Generator, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Six channels mixing one rep waveform, plus noise and a slow drift; and a flat C_1."""
    n = len(phase)
    t = np.arange(n) / FS
    # starts at a zero crossing, so N cycles hold N interior peaks and N interior troughs
    # (the PC1 sign convention may pick either)
    rep = np.sin(phase)
    mix = rng.normal(size=6)
    drift = 0.5 * t / t[-1]
    x = rep[:, None] * mix[None, :] + drift[:, None] + noise * rng.normal(size=(n, 6))
    return x, rng.normal(scale=0.01, size=n)


def count_reps(phase: np.ndarray, rng: np.random.Generator, cfg: dict = CFG) -> int:
    imu, c1 = synthetic_imu(phase, rng)
    x = preprocess_recording(imu, c1, FS, cfg)
    return len(run_stage1(x, FS, cfg).cand)


@pytest.mark.parametrize("cfg", [CFG, CFG_V2], ids=["v1", "v2"])
@pytest.mark.parametrize("period_s", [0.5, 1.0, 2.0, 3.0, 5.0])
def test_stage1_counts_sinusoid_exactly(period_s: float, cfg: dict) -> None:
    rng = np.random.default_rng(0)
    n_cycles = 12
    n = int(n_cycles * period_s * FS)
    phase = 2 * np.pi * np.arange(n) / (period_s * FS)
    assert count_reps(phase, rng, cfg) == n_cycles


def test_max_count_polarity_counts_reps_held_near_the_top() -> None:
    """Reps that stay up most of the cycle: the largest excursion is the rest level, so the v1 sign
    rule counts the N - 1 returns to rest between reps, while max-count polarity counts the N reps."""
    n_reps, rise, hold, gap, rest = 10, 6, 24, 4, 20
    dome = 1 + 0.05 * np.sin(np.linspace(0, np.pi, hold))  # top of the rep, highest mid-hold
    rep = np.r_[np.linspace(0, 1, rise), dome, np.linspace(1, 0, rise), np.zeros(gap)]
    sig = np.r_[np.zeros(rest), np.tile(rep, n_reps), np.zeros(rest)]
    rng = np.random.default_rng(6)
    x = np.zeros((len(sig), 9))
    x[:, :6] = sig[:, None] * rng.normal(size=6) + 0.01 * rng.normal(size=(len(sig), 6))
    excursion = {**CFG, "signal": {**CFG["signal"], "polarity": "excursion"}}
    max_count = {**CFG, "signal": {**CFG["signal"], "polarity": "max_count"}}
    assert len(run_stage1(x, FS, excursion).cand) == n_reps - 1
    assert len(run_stage1(x, FS, max_count).cand) == n_reps


def test_period_estimator_with_tempo_jitter() -> None:
    rng = np.random.default_rng(1)
    for period_s in [0.8, 1.5, 2.5, 4.0]:
        periods = period_s * rng.uniform(0.9, 1.1, size=20)
        inst_freq = np.repeat(1 / periods, (periods * FS).astype(int))
        phase = 2 * np.pi * np.cumsum(inst_freq) / FS
        x = -np.cos(phase) + 0.05 * rng.normal(size=len(phase))
        est, _, _ = local_period(x, FS, CFG["signal"]["period"])
        true_local = 1 / inst_freq
        # compare against the true period smoothed over the estimator's window
        k = int(3 * period_s * FS) | 1
        smooth = np.convolve(true_local, np.ones(k) / k, mode="same")
        core = slice(k, len(x) - k)
        assert np.median(np.abs(est[core] - smooth[core]) / smooth[core]) < 0.05, period_s


def test_unbiased_acf_matches_brute_force() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    max_lag = 80
    xc = x - x.mean()
    brute = np.array([np.sum(xc[: len(x) - k] * xc[k:]) / (len(x) - k) for k in range(max_lag + 1)])
    np.testing.assert_allclose(unbiased_acf(x, max_lag), brute / brute[0], atol=1e-10)


def test_harmonic_check_doubles_only_when_other_channels_repeat_at_2t() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(int(30 * FS)) / FS
    rep_s = 2.0
    two_moves = np.sin(2 * np.pi * t / (rep_s / 2))  # dominant channel: two movements per rep
    one_move = np.sin(2 * np.pi * t / rep_s)          # another channel: one movement per rep
    noise = 0.05 * rng.normal(size=(len(t), 2))
    p = CFG["signal"]["period"]
    mixed = np.column_stack([2 * two_moves, one_move]) + noise
    assert prefers_double_period(mixed, rep_s / 2, FS, p, margin=0.2)
    synchronous = np.column_stack([2 * two_moves, two_moves]) + noise
    assert not prefers_double_period(synchronous, rep_s / 2, FS, p, margin=0.2)


def test_auto_segmentation_finds_exercise_block() -> None:
    rng = np.random.default_rng(5)
    rest = rng.normal(scale=0.05, size=(int(60 * FS), 6))
    n = int(40 * FS)
    phase = 2 * np.pi * np.arange(n) / (2.0 * FS)
    ex, _ = synthetic_imu(phase, rng)
    imu = np.vstack([rest, ex, rest])
    x = preprocess_recording(imu, np.zeros(len(imu)), FS, CFG)
    segs = detect_active_segments(x[:, :6], FS, CFG)
    assert len(segs) == 1
    s, e = segs[0]
    assert abs(s - len(rest)) < 5 * FS and abs(e - (len(rest) + n)) < 5 * FS
