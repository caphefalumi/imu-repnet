"""Loading the raw CSV, grouping into recordings, and extracting sets."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SetSegment:
    """A maximal contiguous run of one non-Null workout label inside a recording.

    ``start`` and ``stop`` are row offsets within the recording (``stop`` exclusive).
    """

    subject: int
    position: str
    session: int
    set_id: int
    workout: str
    start: int
    stop: int

    @property
    def n_samples(self) -> int:
        return self.stop - self.start


def load_raw(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the dataset, caching a parquet copy to speed up later runs.

    Row order of the CSV is preserved; within each recording it is the temporal order.
    """
    cache = cfg["paths"]["cache"]
    if cache.exists():
        return pd.read_parquet(cache)
    d = cfg["data"]
    num_cols = d["imu_cols"] + d["extra_cols"]
    dtypes = {c: np.float32 for c in num_cols}
    dtypes.update({"Subject": np.int32, "Session": np.int32, "Position": "category"})
    df = pd.read_csv(cfg["paths"]["csv"], dtype=dtypes)
    df[d["label_col"]] = df[d["label_col"]].astype("category")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def iter_recordings(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> Iterator[tuple[tuple[int, str, int], pd.DataFrame]]:
    """Yield ``((subject, position, session), frame)`` with each frame reset to a 0-based index."""
    for key, g in df.groupby(cfg["data"]["group_keys"], sort=True, observed=True):
        yield key, g.reset_index(drop=True)


def extract_sets(
    rec: pd.DataFrame, key: tuple[int, str, int], cfg: dict[str, Any]
) -> list[SetSegment]:
    """Find maximal runs of identical non-Null labels at least ``min_set_seconds`` long."""
    d = cfg["data"]
    min_len = int(round(d["min_set_seconds"] * d["fs"]))
    labels = rec[d["label_col"]].astype(str).to_numpy()
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate([[0], change])
    stops = np.concatenate([change, [len(labels)]])
    sets: list[SetSegment] = []
    for s, e in zip(starts, stops):
        if labels[s] == d["null_label"] or e - s < min_len:
            continue
        sets.append(SetSegment(int(key[0]), str(key[1]), int(key[2]), len(sets), labels[s], int(s), int(e)))
    return sets
