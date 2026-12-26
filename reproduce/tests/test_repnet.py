"""IMU-RepNet: labels, self-similarity, shapes, and real-time inference on synthetic data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from repcount.config import load_repnet_config
from repcount.repnet.data import Session, SetInfo, WindowSampler, build_sessions, normalize_window
from repcount.repnet.infer import (
    RepNetStreamer,
    infer_spec,
    replay_model,
    running_counts,
    to_int_count,
)
from repcount.repnet.labels import density_from_events
from repcount.repnet.model import IMURepNet, period_bins, self_similarity, soft_period_targets
from repcount.repnet.train import build_model
from repcount.signal.period import tsm_period
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "repnet.yaml"


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_repnet_config(CONFIG)


def sine_set(period: float = 2.0, seconds: float = 20.0, fs: float = 100.0) -> np.ndarray:
    t = np.arange(int(seconds * fs)) / fs
    w = 2 * np.pi * t / period
    return np.column_stack([np.sin(w), np.cos(w), np.sin(2 * w) * 0.3, np.cos(w) * 0.2, np.sin(w) * 0.2, 0 * t])


# ---------------------------------------------------------------- labels
@pytest.mark.parametrize("events", [None, np.array([20.0, 60.0, 90.0, 140.0, 170.0])])
def test_density_integrates_to_the_labelled_count(events: np.ndarray | None) -> None:
    d = density_from_events(200, 20.0, 7, events)
    assert d.min() > 0
    assert d.sum() / 20.0 == pytest.approx(7.0)


def test_density_follows_the_event_intervals() -> None:
    d = density_from_events(100, 10.0, 3, np.array([10.0, 30.0, 40.0]))
    assert d[35] == pytest.approx(2 * d[20])  # the second interval is half as long


# ---------------------------------------------------------------- self-similarity
def test_tsm_has_stripes_at_the_period() -> None:
    t = torch.arange(128.0)
    e = torch.stack([torch.sin(2 * torch.pi * t / 20), torch.cos(2 * torch.pi * t / 20)], dim=1)[None]
    s = self_similarity(e, torch.tensor(-3.0))[0]
    assert s.diagonal(20).mean() > 3 * s.diagonal(10).mean()


@pytest.mark.parametrize("period", [0.8, 1.5, 3.0])
def test_tsm_period_recovers_the_period(cfg: dict[str, Any], period: float) -> None:
    p = {**cfg["signal"]["period"], "tsm": cfg["tsm_period"]}
    t, strength = tsm_period(sine_set(period, 24.0), 100.0, p)
    assert abs(t - period) < 0.1 * period
    assert strength > 0


def test_tsm_period_is_not_fooled_by_a_doubled_dominant_axis(cfg: dict[str, Any]) -> None:
    """The dominant axis repeats twice per rep, a smaller axis once: the rep period must win."""
    fs, period = 100.0, 2.0
    t = np.arange(int(24 * fs)) / fs
    w = 2 * np.pi * t / period
    x = np.column_stack([np.cos(2 * w) * 3, np.sin(w) * 2, np.cos(w), 0 * t, 0 * t, 0 * t])
    p = {**cfg["signal"]["period"], "tsm": cfg["tsm_period"]}
    assert abs(tsm_period(x, fs, p)[0] - period) < 0.2


def test_period_override_matches_passing_the_same_period_back(cfg: dict[str, Any]) -> None:
    x = preprocess_recording(sine_set(), np.zeros(2000), 100.0, {"signal": cfg["signal"]})
    base = run_stage1(x, 100.0, {"signal": cfg["signal"]})
    over = run_stage1(x, 100.0, {"signal": cfg["signal"]}, period_override=base.period_s)
    assert list(over.cand.idx) == list(base.cand.idx)


# ---------------------------------------------------------------- model and windows
@pytest.mark.parametrize("use_tsm", [True, False])
def test_model_shapes_and_positive_density(cfg: dict[str, Any], use_tsm: bool) -> None:
    m = build_model(cfg, use_tsm).eval()
    with torch.no_grad():
        a, b = m(torch.randn(3, 6, 256))
        p, r = m.density_parts(a, b)
    assert a.shape == (3, 128) and b.shape == (3, 128, cfg["repnet"]["model"]["n_period_bins"])
    lo, hi = cfg["repnet"]["model"]["period_range_s"]
    assert p.min() >= 0 and p.max() <= 1 and r.min() >= 1 / hi - 1e-5 and r.max() <= 1 / lo + 1e-5
    assert sum(q.nelement() for q in m.parameters()) < 1_000_000


def test_soft_targets_peak_at_the_true_bin(cfg: dict[str, Any]) -> None:
    bins = torch.tensor(period_bins(cfg["repnet"]["model"]), dtype=torch.float32)
    t = soft_period_targets(bins[[3, 20]], bins, 1.0)
    assert t.argmax(-1).tolist() == [3, 20]
    assert t.sum(-1).tolist() == pytest.approx([1.0, 1.0])


def test_normalize_window_keeps_padding_zero_and_uses_only_valid_samples() -> None:
    w = np.zeros((100, 6), dtype=np.float32)
    w[-40:] = np.random.default_rng(0).normal(5.0, 2.0, (40, 6))
    out = normalize_window(w, 40, {"acc": 0.2, "gyr": 0.05})
    assert (out[:60] == 0).all()
    assert abs(out[-40:].mean()) < 1e-5
    assert out[-40:, :3].std() == pytest.approx(1.0, abs=1e-4)


def fake_sessions() -> tuple[list[Session], list[SetInfo]]:
    fs = 20.0
    x = sine_set(2.0, 300.0, fs).astype(np.float32)
    density = np.zeros(len(x), np.float32)
    density[400:800] = 0.5
    ignore = np.zeros(len(x), bool)
    ignore[2000:2400] = True
    ev = 400 + np.arange(0, 400, 40).astype(float)
    return [Session(x, density, ignore)], [SetInfo(0, "squats", 10, 400, 800, ev)]


def test_sampler_outputs_consistent_labels(cfg: dict[str, Any]) -> None:
    batch = WindowSampler(*fake_sessions(), cfg, 0.3).batch(np.random.default_rng(0), 64)
    assert batch["x"].shape == (64, 6, 256) and batch["density"].shape == (64, 128)
    assert np.isfinite(batch["x"]).all()
    assert (batch["density"] >= 0).all()
    assert batch["mask"].any(axis=1).all()
    lo = cfg["repnet"]["model"]["period_range_s"][0]
    assert batch["density"].max() <= 1.5 / lo  # time-warp may scale density, within reason


def test_build_sessions_loads_only_the_given_workouts(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_labels(root: Path, wid: str):  # type: ignore[no-untyped-def]
        import pandas as pd
        seen.append(wid)
        return pd.DataFrame({"start_frame": [], "end_frame": [], "reps": [], "exercise": []})

    monkeypatch.setattr("repcount.repnet.data.load_labels", fake_labels)
    monkeypatch.setattr("repcount.repnet.data.session_imu", lambda *a: None)
    build_sessions(["w01", "w02"], cfg)
    assert seen == ["w01", "w02"]
    s = cfg["data"]["splits"]
    assert not (set(s["train"]) | set(s["val"])) & (set(s["test"]) | set(s["unseen"]))


# ---------------------------------------------------------------- real-time inference
def replay_streamer(st: RepNetStreamer, x: np.ndarray, hop: int) -> list[int]:
    st.reset()
    return [st.update(x[i : i + hop]) for i in range(0, len(x), hop)]


def test_streamer_matches_batched_replay(cfg: dict[str, Any]) -> None:
    torch.manual_seed(0)
    m: IMURepNet = build_model(cfg, True).eval()
    x = sine_set(seconds=9.3)
    hop = 50
    out = replay_model(m, x, hop, infer_spec(cfg), "cpu")
    fast = [to_int_count(c, 0.5) for c in running_counts(out, infer_spec(cfg), 0.0)]
    slow = replay_streamer(RepNetStreamer(m, cfg, 0.0, 0.5), x, hop)
    assert fast == slow


@pytest.mark.parametrize("hybrid", [False, True])
def test_streamer_is_causal(cfg: dict[str, Any], hybrid: bool) -> None:
    torch.manual_seed(0)
    m = build_model(cfg, True).eval()
    x = sine_set(seconds=10.0)
    cut = 500
    y = x.copy()
    y[cut:] += np.random.default_rng(1).normal(0, 5.0, y[cut:].shape)
    st = RepNetStreamer(m, cfg, 0.0, 0.5, hybrid_signal=cfg["signal"] if hybrid else None)
    a, b = replay_streamer(st, x, 50), replay_streamer(st, y, 50)
    assert a[: cut // 50] == b[: cut // 50]
