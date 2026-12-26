"""Metrics that only exist for streams: running counts, stability, delay and false alarms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from repcount.stream.gate import Segment


def running_error_at(t_s: np.ndarray, count: np.ndarray, reps: float, duration: float, frac: float) -> float:
    """Signed error of the running count at a fraction of the set, against uniform pacing."""
    i = int(np.searchsorted(t_s, frac * duration, side="right")) - 1
    return float((count[i] if i >= 0 else 0) - reps * frac)


def downward_revisions(count: np.ndarray) -> int:
    """How many times the running count went down."""
    return int((np.diff(count) < 0).sum())


def rep_update_delays(t_s: np.ndarray, count: np.ndarray, reps: int, duration: float) -> np.ndarray:
    """For each rep k, when the count first reached k minus when uniform pacing says rep k ended.

    NaN for reps the running count never reached.
    """
    if reps < 1:
        return np.zeros(0)
    peak = np.maximum.accumulate(count)
    k = np.arange(1, reps + 1)
    idx = np.searchsorted(peak, k, side="left")
    delays = np.full(reps, np.nan)
    hit = idx < len(t_s)
    delays[hit] = t_s[idx[hit]] - k[hit] * duration / reps
    return delays


@dataclass(frozen=True)
class SetSpan:
    set_id: int
    start: int
    stop: int


@dataclass
class Attribution:
    """Which detected segments (by position in the list) belong to which labelled set."""

    by_set: dict[int, list[int]]
    unattributed: list[int]
    set_covered: dict[int, float]
    segment_precise: list[bool]


def overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def attribute_segments(segments: Sequence[Segment], sets: Sequence[SetSpan]) -> Attribution:
    """Give every segment to the labelled set it overlaps most; no overlap makes it a false alarm."""
    by_set: dict[int, list[int]] = {s.set_id: [] for s in sets}
    un: list[int] = []
    precise: list[bool] = []
    for k, seg in enumerate(segments):
        ov = [overlap(seg.start, seg.stop, s.start, s.stop) for s in sets]
        j = int(np.argmax(ov)) if ov else -1
        if j < 0 or ov[j] == 0:
            un.append(k)
            precise.append(False)
            continue
        by_set[sets[j].set_id].append(k)
        precise.append(ov[j] >= 0.5 * (seg.stop - seg.start))
    covered = {s.set_id: sum(overlap(segments[k].start, segments[k].stop, s.start, s.stop) for k in by_set[s.set_id])
               / max(s.stop - s.start, 1) for s in sets}
    return Attribution(by_set, un, covered, precise)
