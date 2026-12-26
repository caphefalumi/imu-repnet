"""Follow-up tables for a finished streaming benchmark, computed from its saved per-set results.

Runs no counting method and reads no sensor data, so it cannot change an evaluation.
Writes results/<run>/followup.md.

    python scripts/streaming_followup.py --run stream-v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = REPO_ROOT / "results" / args.run
    checkpoints = yaml.safe_load((run_dir / "config.yaml").read_text())["stream"]["checkpoints"]
    constant = json.loads((run_dir / "selection.json").read_text())["constant"]

    df = pd.read_csv(run_dir / "per_set_protocol_a.csv")
    test = df[(df.split == "test") & (df.group == "same-hand")].copy()
    test["ae"] = (test["count"] - test.reps).abs()
    base = test[test.method == "B0"]

    sets = len(base.drop_duplicates(["workout", "set_id"]))
    labels = base.reps.value_counts().sort_index().to_dict()
    other = test[test.reps != constant]
    table = (other.groupby("method").ae.agg(n="size", MAE="mean").round(3).sort_values("MAE").reset_index())

    # An integer running count can't match a fractional target, so these are the lowest MAEs possible.
    floors = [{"fraction of set": f, "lowest possible MAE": round(float(np.abs(base.reps * f - np.round(base.reps * f)).mean()), 3)}
              for f in checkpoints]

    text = [
        "# Follow-up tables (test, same-hand, Protocol A)",
        "",
        f"{len(base)} rows from {sets} physical sets: each set appears once per watch. Labelled reps: {labels}.",
        "",
        f"## MAE on sets whose label is not {constant} (the constant baseline's value)",
        "",
        table.to_markdown(index=False),
        "",
        "## Rounding floor of the running-count MAE",
        "",
        "Truth is reps × fraction, assuming uniform pacing; counts are integers.",
        "",
        pd.DataFrame(floors).to_markdown(index=False),
        "",
    ]
    out = run_dir / "followup.md"
    out.write_text("\n".join(text))
    print("\n".join(text))
    print("wrote", out)


if __name__ == "__main__":
    main()
