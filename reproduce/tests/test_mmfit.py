"""MM-Fit loader and left/right alternation tests on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from repcount.data.mmfit import dedupe_times, session_imu, session_sets
from repcount.eval.alternation import arm_phase_correlation, best_arm_lag


def test_dedupe_times_averages_duplicates() -> None:
    t, v = dedupe_times(np.array([0.0, 1.0, 1.0, 2.0]), np.array([[0.0], [1.0], [3.0], [4.0]]))
    assert list(t) == [0.0, 1.0, 2.0]
    assert list(v[:, 0]) == [0.0, 2.0, 4.0]


def test_session_sets_maps_inclusive_frames_and_drops_short_sets() -> None:
    frame = np.arange(100) / 2.0  # two grid samples per video frame
    labels = pd.DataFrame({"start_frame": [10, 40], "end_frame": [20, 41], "reps": [5, 1],
                           "exercise": ["squats", "situps"]})
    sets = session_sets(labels, frame, "w99", min_samples=10)
    assert len(sets) == 1
    s = sets[0]
    assert (s.start, s.stop, s.reps, s.exercise) == (20, 41, 5, "squats")
    assert frame[s.start] == 10 and frame[s.stop - 1] == 20


def test_session_imu_resamples_onto_a_uniform_grid(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    wid = "w99"
    (tmp_path / wid).mkdir()
    for name, offset in [("acc", 0.0), ("gyr", 3.0)]:
        ms = np.sort(rng.uniform(0, 10_000, 900)).round()  # irregular, with duplicated timestamps
        frame = ms / 1000 * 30
        xyz = np.column_stack([np.sin(ms / 1000), np.cos(ms / 1000), np.full(len(ms), offset)])
        np.save(tmp_path / wid / f"{wid}_sw_l_{name}.npy", np.column_stack([frame, 1.6e12 + ms, xyz]))
    frame, x = session_imu(tmp_path, wid, "sw_l", fs=50.0)
    assert x.shape == (len(frame), 6)
    assert np.all(np.diff(frame) > 0)
    assert np.allclose(x[:, 2], 0.0) and np.allclose(x[:, 5], 3.0)
    t = frame / 30
    assert np.allclose(np.diff(t), 1 / 50, atol=1e-6)
    assert np.allclose(x[:, 0], np.sin(t), atol=0.02)
    assert session_imu(tmp_path, wid, "sw_r", fs=50.0) is None


def test_arm_phase_correlation_separates_alternating_from_synchronous_arms() -> None:
    fs, period = 50.0, 2.0
    t = np.arange(int(20 * fs)) / fs
    burst = np.maximum(np.sin(2 * np.pi * t / (2 * period)), 0) ** 2  # one arm moves every other rep
    rng = np.random.default_rng(1)

    def gyro(envelope: np.ndarray) -> np.ndarray:
        return envelope[:, None] * np.sin(2 * np.pi * 3 * t)[:, None] * rng.normal(size=3) + 0.01 * rng.normal(size=(len(t), 3))

    other = np.roll(burst, int(period * fs))  # the other arm, half a cycle later
    assert arm_phase_correlation(gyro(burst), gyro(other), fs, 1.5, 2) < -0.3
    assert arm_phase_correlation(gyro(burst), gyro(burst), fs, 1.5, 2) > 0.8
    # both arms together, but the right watch's clock runs 0.5 s late
    late = np.roll(burst, int(0.5 * fs))
    assert abs(abs(best_arm_lag(gyro(burst), gyro(late), fs, 1.5, 2, 1.0)) - 0.5) < 0.05
    assert abs(best_arm_lag(gyro(burst), gyro(burst), fs, 1.5, 2, 1.0)) < 0.05
