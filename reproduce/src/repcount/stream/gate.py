"""Online activity gates for continuous sessions: where does a set start and stop?

Every decision uses samples up to its own time. A segment's start and stop may lie before the moment
the gate decided them (``backfill`` and ``tail``), since the samples are already in memory, but its
count is only computed once the gate has switched off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from repcount.repnet.data import block_average
from repcount.signal.segment import hysteresis, mask_to_runs, window_activity


@dataclass(frozen=True)
class Segment:
    """Sample range on the raw grid; ``decided`` is the raw sample count when the gate closed it."""

    start: int
    stop: int
    decided: int


def causal_gate_signal(x: np.ndarray, fs: float, g: dict[str, Any]) -> np.ndarray:
    """Causally band-passed session, block-averaged to the gate rate."""
    sos = signal.butter(g["bandpass_order"], g["bandpass"], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, x - x[0], axis=0)
    return block_average(y, int(round(fs / g["fs"])))


def activity_scores(xg: np.ndarray, g: dict[str, Any], lag_range_s: list[float], min_rms: float) -> tuple[np.ndarray, np.ndarray]:
    """ACF strength of the trailing window at every hop, and each window's end sample (gate rate)."""
    auto = {"window_s": g["window_s"], "hop_s": g["hop_s"], "min_rms": min_rms}
    starts, score = window_activity(xg, g["fs"], {"signal": {"auto": auto, "period": {"lag_range_s": lag_range_s}}})
    return score, starts + int(g["window_s"] * g["fs"])


def merge_segments(segs: list[Segment], gap: int, min_len: int) -> list[Segment]:
    """Merge segments closer than ``gap`` samples, then drop those shorter than ``min_len``."""
    merged: list[Segment] = []
    for s in segs:
        if merged and s.start - merged[-1].stop < gap:
            merged[-1] = Segment(merged[-1].start, max(merged[-1].stop, s.stop), s.decided)
        else:
            merged.append(s)
    return [s for s in merged if s.stop - s.start >= min_len]


def runs_to_segments(active: np.ndarray, ends: np.ndarray, rate: float, backfill_s: float, tail_s: float,
                     n_raw: int, gap_s: float, min_duration_s: float) -> list[Segment]:
    """Segments on the raw grid from a per-hop gate; ``ends`` are raw sample counts at each hop."""
    segs = []
    for a, b in mask_to_runs(active):
        start = max(int(ends[a] - backfill_s * rate), 0)
        stop = int(min(ends[b - 1] - tail_s * rate, n_raw))
        decided = int(ends[b]) if b < len(ends) else n_raw
        if stop > start:
            segs.append(Segment(start, stop, decided))
    return merge_segments(segs, int(gap_s * rate), int(min_duration_s * rate))


def acf_gate(score: np.ndarray, ends_g: np.ndarray, g: dict[str, Any], on: float, backfill_s: float, tail_s: float,
             fs: float, n_raw: int) -> list[Segment]:
    """Segments of the signal-processing methods, from the trailing-window ACF strength."""
    active = hysteresis(score, on, on - g["off_margin"])
    ends = (ends_g * (fs / g["fs"])).astype(int)
    return runs_to_segments(active, ends, fs, backfill_s, tail_s, n_raw, g["merge_gap_s"], g["min_duration_s"])


def periodicity_gate(p_recent: np.ndarray, ends_raw: np.ndarray, g: dict[str, Any], on: float, backfill_s: float,
                     tail_s: float, fs: float, n_raw: int) -> list[Segment]:
    """Segments of IMU-RepNet, from the mean periodicity of the newest tokens at every window."""
    active = hysteresis(p_recent, on, on - g["off_margin"])
    return runs_to_segments(active, ends_raw, fs, backfill_s, tail_s, n_raw, g["merge_gap_s"], g["min_duration_s"])
