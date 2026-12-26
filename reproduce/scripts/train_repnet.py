"""Train IMU-RepNet and its ablations on the MM-Fit train workouts (val for early stopping only).

Writes results/<run>/models/<variant>-seed<seed>.{pt,json} and train_summary.json. The test and
unseen workouts are never loaded here.
"""

from __future__ import annotations

import argparse
import json

import yaml

from repcount.config import REPO_ROOT, load_repnet_config
from repcount.repnet.data import build_sessions
from repcount.repnet.train import pick_device, train_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "repnet.yaml"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--variants", help="comma-separated subset of repnet.train.variants")
    ap.add_argument("--seeds", help="comma-separated seeds (default: repnet.train.seeds)")
    ap.add_argument("--epochs", type=int, help="override for a smoke test")
    args = ap.parse_args()
    cfg = load_repnet_config(args.config)
    t, splits = cfg["repnet"]["train"], cfg["data"]["splits"]
    held_out = set(splits["test"]) | set(splits["unseen"])
    assert not (set(splits["train"]) | set(splits["val"])) & held_out, "train/val overlap held-out workouts"

    out = cfg["paths"]["results_dir"] / args.run / "models"
    out.mkdir(parents=True, exist_ok=True)
    snap = {**cfg, "paths": {k: str(v) for k, v in cfg["paths"].items()}}
    (out.parent / "train_config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False))

    train, val = build_sessions(splits["train"], cfg), build_sessions(splits["val"], cfg)
    n_ev = sum(s.events is not None for s in train[1])
    print(f"train: {len(train[0])} streams, {len(train[1])} same-hand sets, {n_ev} with Stage 1 pseudo-events; "
          f"val: {len(val[1])} sets", flush=True)
    device = pick_device()
    print("device", device, flush=True)
    names = args.variants.split(",") if args.variants else list(t["variants"])
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else t["seeds"]
    summary = []
    for name in names:
        for seed in seeds:
            tag = f"{name}-seed{seed}"
            print(f"--- {tag}", flush=True)
            rec = train_one(cfg, t["variants"][name], seed, train, val, out / tag, device,
                            log=lambda m: print(f"{tag} {m}", flush=True), epochs=args.epochs)
            summary.append({"tag": tag, "variant": name, "seed": seed, "best_val_score": rec["best_val_score"], "best_val_mae": rec["best_val_mae"],
                            "best_epoch": rec["best_epoch"], "train_seconds": rec["train_seconds"],
                            "n_params": rec["n_params"]})
            (out.parent / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
