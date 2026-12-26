"""Leave-one-subject-out splits with a held-out validation subject."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    test: int
    val: int
    train: tuple[int, ...]


def loso_folds(subjects: list[int]) -> list[Fold]:
    """One fold per subject; validation is the next subject in sorted (cyclic) order."""
    s = sorted({int(x) for x in subjects})
    folds = []
    for i, t in enumerate(s):
        v = s[(i + 1) % len(s)]
        folds.append(Fold(t, v, tuple(x for x in s if x not in (t, v))))
    return folds
