"""Causal inference of IMU-RepNet: one code path for the real-time streamer and for batched replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from repcount.repnet.data import block_average, normalize_window
from repcount.repnet.model import IMURepNet
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording


@dataclass(frozen=True)
class InferSpec:
    """Sizes of the input pipeline, derived from the config."""

    step: int                # raw samples per input sample
    window: int              # input samples per window
    spt: int                 # input samples per token
    token_dt: float          # seconds per token
    floor: dict[str, float]


def infer_spec(cfg: dict[str, Any]) -> InferSpec:
    r = cfg["repnet"]
    return InferSpec(int(round(cfg["data"]["fs"] / r["input_fs"])), r["window_samples"], r["samples_per_token"],
                     r["samples_per_token"] / r["input_fs"], r["scale_floor"])


class TokenAggregator:
    """Average of the per-token predictions of every window seen so far."""

    def __init__(self, token_dt: float) -> None:
        self.dt = token_dt
        self.sum_p = np.zeros(0)
        self.sum_rate = np.zeros(0)
        self.n = np.zeros(0, dtype=np.int32)

    def add(self, end_token: int, p: np.ndarray, rate: np.ndarray) -> None:
        """Add one window whose last token is ``end_token - 1``; tokens before the stream start are skipped."""
        if end_token > len(self.n):
            grow = end_token - len(self.n)
            self.sum_p = np.r_[self.sum_p, np.zeros(grow)]
            self.sum_rate = np.r_[self.sum_rate, np.zeros(grow)]
            self.n = np.r_[self.n, np.zeros(grow, dtype=np.int32)]
        first = end_token - len(p)
        skip = max(-first, 0)
        a = first + skip
        self.sum_p[a:end_token] += p[skip:]
        self.sum_rate[a:end_token] += rate[skip:]
        self.n[a:end_token] += 1

    def means(self) -> tuple[np.ndarray, np.ndarray]:
        n = np.maximum(self.n, 1)
        return self.sum_p / n, self.sum_rate / n

    def count(self, theta: float, a: int = 0, b: int | None = None) -> float:
        """Real-valued count over tokens ``a..b``; tokens with periodicity below ``theta`` add nothing."""
        p, r = self.means()
        p, r = p[a:b], r[a:b]
        return float(np.sum(np.where(p >= theta, p * r, 0.0)) * self.dt)

    def period_s(self) -> np.ndarray:
        """Per-token local period, seconds."""
        return 1.0 / np.maximum(self.means()[1], 1e-6)


def to_int_count(c: float, offset: float) -> int:
    return int(np.floor(c + offset))


def build_window(x_in: np.ndarray, end: int, spec: InferSpec) -> np.ndarray:
    """Normalized ``(W, 6)`` window of the input samples ending at ``end``, left-padded at the stream start."""
    a = max(end - spec.window, 0)
    w = np.zeros((spec.window, 6), dtype=np.float32)
    w[-(end - a) :] = x_in[a:end]
    return normalize_window(w, end - a, spec.floor)


def hop_ends(n_raw: int, hop_raw: int, spec: InferSpec) -> np.ndarray:
    """Token-aligned number of input samples available after every hop of a replay of ``n_raw`` samples."""
    marks = np.r_[np.arange(hop_raw, n_raw, hop_raw), n_raw]
    n_in = marks // spec.step
    return n_in - n_in % spec.spt


@torch.no_grad()
def forward_windows(model: IMURepNet, windows: np.ndarray, device: str, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Periodicity and rep rate of ``(B, W, 6)`` windows, each ``(B, T)``."""
    model.eval()
    ps, rs = [], []
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch].transpose(0, 2, 1))).to(device)
        p, r = model.density_parts(*model(x))
        ps.append(p.cpu().numpy())
        rs.append(r.cpu().numpy())
    n_t = model.n_tokens
    return (np.concatenate(ps) if ps else np.zeros((0, n_t)), np.concatenate(rs) if rs else np.zeros((0, n_t)))


@dataclass
class ReplayOutput:
    """Model output of one replay: ``ends[i]`` input samples were available at hop ``i``.

    ``ran[i]`` is False when no new token had arrived, so no window ran at that hop; ``p`` and
    ``rate`` hold one row per window that ran, in order.
    """

    ends: np.ndarray
    ran: np.ndarray
    p: np.ndarray
    rate: np.ndarray


def replay_model(model: IMURepNet, raw: np.ndarray, hop_raw: int, spec: InferSpec, device: str) -> ReplayOutput:
    """Run the model on every hop of a replay of ``(N, 6)`` raw samples, batched for speed."""
    ends = hop_ends(len(raw), hop_raw, spec)
    ran = np.r_[ends[0] > 0, ends[1:] > ends[:-1]] if len(ends) else np.zeros(0, dtype=bool)
    x_in = block_average(raw, spec.step).astype(np.float32)
    win = np.stack([build_window(x_in, int(e), spec) for e in ends[ran]]) if ran.any() else np.zeros((0, spec.window, 6))
    p, rate = forward_windows(model, win, device)
    return ReplayOutput(ends, ran, p, rate)


def running_counts(out: ReplayOutput, spec: InferSpec, theta: float) -> np.ndarray:
    """Real-valued running count after every hop."""
    agg = TokenAggregator(spec.token_dt)
    k, last, res = 0, 0.0, np.zeros(len(out.ends))
    for i, e in enumerate(out.ends):
        if out.ran[i]:
            agg.add(int(e) // spec.spt, out.p[k], out.rate[k])
            k += 1
            last = agg.count(theta)
        res[i] = last
    return res


def aggregate_upto(out: ReplayOutput, hop: int, spec: InferSpec) -> TokenAggregator:
    """Aggregator state after hop ``hop`` (inclusive)."""
    agg = TokenAggregator(spec.token_dt)
    k = 0
    for i in range(hop + 1):
        if out.ran[i]:
            agg.add(int(out.ends[i]) // spec.spt, out.p[k], out.rate[k])
            k += 1
    return agg


def hybrid_count(raw: np.ndarray, period: np.ndarray, token_dt: float, fs: float, signal_cfg: dict[str, Any]) -> int:
    """Stage 1's peak detector on ``raw`` with a per-token learned period in place of the ACF period."""
    n = len(raw)
    if n < 2 or len(period) == 0:
        return 0
    t = (np.arange(len(period)) + 0.5) * token_dt
    period_raw = np.interp(np.arange(n) / fs, t, period)
    pre = preprocess_recording(raw, np.zeros(n), fs, {"signal": signal_cfg}, mask=None)
    return len(run_stage1(pre, fs, {"signal": signal_cfg}, period_override=period_raw).cand)


def hybrid_trace(raw: np.ndarray, out: ReplayOutput, hop_raw: int, spec: InferSpec, fs: float,
                 signal_cfg: dict[str, Any], min_samples: int) -> np.ndarray:
    """Running count of IMU-RepNet+S1 after every hop; the batched equivalent of the hybrid streamer."""
    marks = np.r_[np.arange(hop_raw, len(raw), hop_raw), len(raw)]
    agg = TokenAggregator(spec.token_dt)
    k, last, res = 0, 0, np.zeros(len(out.ends), dtype=int)
    for i, e in enumerate(out.ends):
        if out.ran[i]:
            agg.add(int(e) // spec.spt, out.p[k], out.rate[k])
            k += 1
            if marks[i] >= min_samples:
                last = hybrid_count(raw[: marks[i]], agg.period_s(), spec.token_dt, fs, signal_cfg)
        res[i] = last
    return res


class RepNetStreamer:
    """Real-time counter: feed raw ``(M, 6)`` chunks to :meth:`update`, get the running count back.

    Samples are block-averaged to the input rate; every update with a new token runs one window
    ending at the newest sample. Only samples already delivered are used. When ``hybrid_signal`` is
    given, the count comes from Stage 1's peak detector with the learned period, on the raw buffer.
    """

    def __init__(self, model: IMURepNet, cfg: dict[str, Any], theta: float, offset: float, device: str = "cpu",
                 hybrid_signal: dict[str, Any] | None = None, min_samples: int = 100) -> None:
        self.model, self.spec, self.theta, self.offset, self.device = model, infer_spec(cfg), theta, offset, device
        self.fs, self.hybrid_signal, self.min_samples = cfg["data"]["fs"], hybrid_signal, min_samples
        self.reset()

    def reset(self) -> None:
        self.raw: list[np.ndarray] = []
        self.pending = np.zeros((0, 6))
        self.x_in = np.zeros((0, 6), dtype=np.float32)
        self.last_end = 0
        self.agg = TokenAggregator(self.spec.token_dt)
        self.last = 0

    def update(self, chunk: np.ndarray) -> int:
        self.raw.append(chunk)
        joined = np.concatenate([self.pending, chunk])
        n = len(joined) // self.spec.step
        if n:
            self.x_in = np.concatenate([self.x_in, block_average(joined, self.spec.step).astype(np.float32)])
        self.pending = joined[n * self.spec.step :]
        end = len(self.x_in) - len(self.x_in) % self.spec.spt
        if end > self.last_end:
            self.last_end = end
            p, r = forward_windows(self.model, build_window(self.x_in, end, self.spec)[None], self.device)
            self.agg.add(end // self.spec.spt, p[0], r[0])
            if self.hybrid_signal is not None:
                raw = np.concatenate(self.raw)
                if len(raw) >= self.min_samples:
                    self.last = hybrid_count(raw, self.agg.period_s(), self.spec.token_dt, self.fs, self.hybrid_signal)
            else:
                self.last = to_int_count(self.agg.count(self.theta), self.offset)
        return self.last
