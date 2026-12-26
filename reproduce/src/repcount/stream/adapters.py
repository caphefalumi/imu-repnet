"""Streaming wrappers of the batch counters: they re-run on the samples received so far."""

from __future__ import annotations

from typing import Any

import numpy as np

from repcount.eval.methods import band_key, predict
from repcount.signal.preprocess import preprocess_recording


def buffer_count(method: str, p: dict[str, Any], raw: np.ndarray, fs: float) -> int:
    """Count of a batch method on ``raw`` with preprocessing computed from ``raw`` alone.

    Unlike the offline benchmark, nothing comes from the rest of the session: means and filter
    states come from the samples received so far. Zero-phase filters are allowed, because every
    sample they read has already arrived.
    """
    key = band_key(method, p)
    pre = None if key is None else preprocess_recording(raw, np.zeros(len(raw)), fs, {"signal": p}, mask=None)
    return predict(method, p, raw, pre, fs)


class BatchAdapter:
    """Runs a batch method on everything since :meth:`reset`, each time new samples arrive."""

    def __init__(self, method: str, params: dict[str, Any], fs: float, min_buffer_s: float) -> None:
        self.method, self.params, self.fs = method, params, fs
        self.min_samples = int(round(min_buffer_s * fs))
        self.reset()

    def reset(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.n = 0

    def update(self, chunk: np.ndarray) -> int:
        self.chunks.append(chunk)
        self.n += len(chunk)
        if self.n < self.min_samples:
            return 0
        return buffer_count(self.method, self.params, np.concatenate(self.chunks), self.fs)


class ConstantCounter:
    """B0: always answers the same count."""

    def __init__(self, count: int) -> None:
        self.count = count

    def reset(self) -> None:
        pass

    def update(self, chunk: np.ndarray) -> int:
        return self.count
