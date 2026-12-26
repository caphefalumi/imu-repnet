"""Per-set counts from the candidate table."""

from __future__ import annotations

import pandas as pd


def counts_per_set(cands: pd.DataFrame, mode: str) -> pd.Series:
    """Candidates per ``(subject, position, session, set_id)`` in one segmentation mode."""
    m = (cands["mode"] == mode) & (cands["set_id"] >= 0)
    return cands[m].groupby(["subject", "position", "session", "set_id"], observed=True).size()
