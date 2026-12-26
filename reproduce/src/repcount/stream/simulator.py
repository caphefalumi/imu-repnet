"""Replay of a recorded signal as a real-time stream."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class StreamingCounter(Protocol):
    """A counter that only ever sees samples already delivered to :meth:`update`."""

    def reset(self) -> None: ...

    def update(self, chunk: np.ndarray) -> int: ...


@dataclass
class Trace:
    """Running count after every hop, the stream time of each hop, and its compute time."""

    t_s: np.ndarray
    count: np.ndarray
    compute_s: np.ndarray


def hop_marks(n: int, hop: int) -> np.ndarray:
    """Number of samples delivered after each hop; the last hop may be shorter."""
    return np.r_[np.arange(hop, n, hop), n]


def replay(counter: StreamingCounter, x: np.ndarray, fs: float, hop_s: float) -> Trace:
    """Deliver ``(N, C)`` samples in hops of ``hop_s`` seconds and record the running count."""
    counter.reset()
    marks = hop_marks(len(x), max(int(round(hop_s * fs)), 1))
    counts, times = np.zeros(len(marks), dtype=int), np.zeros(len(marks))
    prev = 0
    for i, m in enumerate(marks):
        t0 = time.perf_counter()
        counts[i] = counter.update(x[prev:m])
        times[i] = time.perf_counter() - t0
        prev = int(m)
    return Trace(marks / fs, counts, times)
