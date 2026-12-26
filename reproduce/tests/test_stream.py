"""Streaming: replay, causality of every method, gates, and stream-only metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from repcount.config import load_config, load_repnet_config
from repcount.eval.methods import with_overrides
from repcount.repnet.infer import RepNetStreamer, hybrid_trace, infer_spec, replay_model
from repcount.repnet.train import build_model
from repcount.stream.adapters import BatchAdapter, ConstantCounter, buffer_count
from repcount.stream.gate import Segment, merge_segments, runs_to_segments
from repcount.stream.metrics import (
    SetSpan,
    attribute_segments,
    downward_revisions,
    rep_update_delays,
    running_error_at,
)
from repcount.stream.simulator import hop_marks, replay

ROOT = Path(__file__).resolve().parents[1]
FS = 100.0


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_repnet_config(ROOT / "configs" / "repnet.yaml")


def imu(period: float = 2.0, seconds: float = 20.0, seed: int = 0) -> np.ndarray:
    t = np.arange(int(seconds * FS)) / FS
    w = 2 * np.pi * t / period
    x = np.column_stack([9.8 + 2 * np.sin(w), np.cos(w), 0.5 * np.sin(2 * w), 0.8 * np.cos(w), 0.5 * np.sin(w), 0 * t])
    return x + np.random.default_rng(seed).normal(0, 0.05, x.shape)


def batch_methods(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    v1 = load_config(cfg["paths"]["stage1_v1_config"])["signal"]
    tsm = with_overrides(cfg["signal"], {"period.method": "tsm", "period.tsm": cfg["tsm_period"]})
    m = cfg["methods"]
    return [("B1", m["B1"]), ("B2", cfg["signal"]), ("B3", m["B3"]), ("B4", m["B4"]), ("S1-v1", v1), ("S1-v1-tuned", v1),
            ("S1-v2", cfg["signal"]), ("S1-v2-TSM", tsm)]


def test_hop_marks_cover_the_recording_once() -> None:
    assert list(hop_marks(120, 50)) == [50, 100, 120]
    assert list(hop_marks(100, 50)) == [50, 100]


def test_replay_delivers_every_sample_once_in_order() -> None:
    class Recorder:
        def __init__(self) -> None:
            self.got: list[np.ndarray] = []

        def reset(self) -> None:
            self.got = []

        def update(self, chunk: np.ndarray) -> int:
            self.got.append(chunk)
            return len(self.got)

    r = Recorder()
    x = np.arange(230.0)[:, None]
    tr = replay(r, x, FS, 0.5)
    assert (np.concatenate(r.got) == x).all()
    assert list(tr.count) == [1, 2, 3, 4, 5]
    assert tr.t_s[-1] == pytest.approx(2.3)


def test_every_batch_method_is_causal(cfg: dict[str, Any]) -> None:
    """Changing samples after time t must not change anything the method emitted up to t."""
    x = imu()
    cut = 1000
    y = x.copy()
    y[cut:] += np.random.default_rng(1).normal(0, 3.0, y[cut:].shape)
    for name, p in batch_methods(cfg):
        a = replay(BatchAdapter(name, p, FS, 1.0), x, FS, 0.5).count
        b = replay(BatchAdapter(name, p, FS, 1.0), y, FS, 0.5).count
        assert list(a[: cut // 50]) == list(b[: cut // 50]), name


def test_adapter_final_count_equals_a_batch_run_on_the_same_buffer(cfg: dict[str, Any]) -> None:
    x = imu(seconds=17.3)
    for name, p in batch_methods(cfg):
        assert replay(BatchAdapter(name, p, FS, 1.0), x, FS, 0.5).count[-1] == buffer_count(name, p, x, FS), name


def test_adapter_is_silent_until_the_minimum_buffer(cfg: dict[str, Any]) -> None:
    tr = replay(BatchAdapter("S1-v2", cfg["signal"], FS, 2.0), imu(seconds=6.0), FS, 0.5)
    assert list(tr.count[:3]) == [0, 0, 0]


def test_streaming_counters_find_the_reps_of_a_clean_signal(cfg: dict[str, Any]) -> None:
    x = imu(period=2.0, seconds=20.0)
    assert abs(replay(BatchAdapter("S1-v2", cfg["signal"], FS, 1.0), x, FS, 0.5).count[-1] - 10) <= 1


def test_constant_counter() -> None:
    assert list(replay(ConstantCounter(10), imu(seconds=2.0), FS, 0.5).count) == [10] * 4


def test_hybrid_replay_matches_the_hybrid_streamer(cfg: dict[str, Any]) -> None:
    torch.manual_seed(0)
    m = build_model(cfg, True).eval()
    x = imu(seconds=9.3)
    spec = infer_spec(cfg)
    out = replay_model(m, x, 50, spec, "cpu")
    fast = list(hybrid_trace(x, out, 50, spec, FS, cfg["signal"], 100))
    st = RepNetStreamer(m, cfg, 0.0, 0.5, hybrid_signal=cfg["signal"], min_samples=100)
    assert fast == list(replay(st, x, FS, 0.5).count)


# ---------------------------------------------------------------- gates
def test_merge_segments_merges_close_ones_and_drops_short_ones() -> None:
    segs = [Segment(0, 100, 110), Segment(120, 300, 310), Segment(1000, 1010, 1020)]
    assert merge_segments(segs, 50, 100) == [Segment(0, 300, 310)]


def test_runs_to_segments_applies_backfill_tail_and_decision_time() -> None:
    active = np.array([False, True, True, True, False, False])
    ends = np.array([100, 200, 300, 400, 500, 600])
    assert runs_to_segments(active, ends, 100.0, 1.0, 1.0, 1000, 0.0, 0.0) == [Segment(100, 300, 500)]


def test_runs_to_segments_keeps_a_run_still_open_at_the_end() -> None:
    active = np.array([False, True, True])
    ends = np.array([100, 200, 300])
    assert runs_to_segments(active, ends, 100.0, 0.0, 0.0, 300, 0.0, 0.0) == [Segment(200, 300, 300)]


def test_a_segment_decision_is_never_before_its_stop() -> None:
    rng = np.random.default_rng(0)
    active = rng.random(200) > 0.6
    ends = np.arange(1, 201) * 50
    for s in runs_to_segments(active, ends, 100.0, 2.0, 0.0, 10_000, 0.0, 0.0):
        assert s.decided >= s.stop


# ---------------------------------------------------------------- metrics
def test_attribute_segments_gives_each_segment_to_its_largest_overlap() -> None:
    sets = [SetSpan(1, 100, 200), SetSpan(2, 300, 400)]
    segs = [Segment(90, 190, 200), Segment(250, 390, 400), Segment(600, 700, 710)]
    a = attribute_segments(segs, sets)
    assert a.by_set == {1: [0], 2: [1]}
    assert a.unattributed == [2]
    assert a.set_covered[1] == pytest.approx(0.9)
    assert a.segment_precise == [True, True, False]


def test_attribute_segments_with_no_detections() -> None:
    a = attribute_segments([], [SetSpan(1, 0, 10)])
    assert a.by_set == {1: []} and a.unattributed == [] and a.set_covered[1] == 0


def test_running_error_uses_the_last_hop_not_after_the_checkpoint() -> None:
    t, c = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 2, 3, 4])
    assert running_error_at(t, c, 4, 4.0, 0.5) == pytest.approx(0.0)
    assert running_error_at(t, c, 4, 4.0, 0.1) == pytest.approx(-0.4)


def test_downward_revisions() -> None:
    assert downward_revisions(np.array([1, 2, 1, 1, 3, 2])) == 2


def test_rep_update_delays_use_the_running_maximum() -> None:
    t = np.array([1.0, 2.0, 3.0, 4.0])
    d = rep_update_delays(t, np.array([1, 0, 2, 2]), 3, 3.0)
    assert d[0] == pytest.approx(0.0) and d[1] == pytest.approx(1.0)
    assert np.isnan(d[2])
