"""Evaluation helper and protocol tests."""

from __future__ import annotations

import numpy as np

from repcount.data.splits import loso_folds
from repcount.eval.matching import match_events
from repcount.eval.metrics import count_metrics, holm


def test_match_empty_inputs() -> None:
    assert match_events(np.array([]), np.array([10, 20]), 3) == (0, 0, 2)
    assert match_events(np.array([5]), np.array([]), 3) == (0, 1, 0)


def test_match_is_one_to_one() -> None:
    # two detections near a single reference: only one may match
    assert match_events(np.array([10, 11]), np.array([10]), 3) == (1, 1, 0)
    assert match_events(np.array([10, 30]), np.array([11, 29, 50]), 3) == (2, 0, 1)
    assert match_events(np.array([10]), np.array([20]), 3) == (0, 1, 1)


def test_count_metrics() -> None:
    m = count_metrics(np.array([10, 10, 10]), np.array([10, 11, 13]))
    assert m["MAE"] == 4 / 3 and m["OBO"] == 2 / 3 and m["Exact"] == 1 / 3 and m["bias"] == 4 / 3


def test_holm_monotone() -> None:
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


def test_loso_no_leakage() -> None:
    subjects = list(range(1, 11))
    folds = loso_folds(subjects)
    assert sorted(f.test for f in folds) == subjects
    for f in folds:
        parts = [{f.test}, {f.val}, set(f.train)]
        assert sum(map(len, parts)) == len(set().union(*parts)) == len(subjects)
