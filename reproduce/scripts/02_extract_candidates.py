"""Run Stage 1 on every recording (oracle and auto segmentation) and cache the candidates.

Outputs in ``data/processed/``:
  candidates.parquet  one row per candidate (both modes)
  sets.parquet        one row per oracle set, with Stage-1 and spectral (B2) counts
  recordings.parquet  per-recording durations used for false-alarm rates
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from repcount.config import load_config
from repcount.data.loading import extract_sets, iter_recordings, load_raw
from repcount.signal.period import estimate_period
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording
from repcount.signal.segment import detect_active_segments

log = logging.getLogger("extract")


def candidate_rows(res, start: int, base: dict[str, Any], labels: np.ndarray, set_of: np.ndarray) -> pd.DataFrame:
    """Candidate table for one segment; ``labels``/``set_of`` are recording-level arrays."""
    c = res.cand
    rec_idx = start + c.idx
    return pd.DataFrame({
        **base,
        "rec_idx": rec_idx,
        "workout": labels[rec_idx],
        "set_id": set_of[rec_idx],
        "T_s": c.period_s,
        "prominence": c.prominence,
        "width": c.width,
        "robust_amp": c.robust_amp,
        "acf_strength": res.acf_strength,
    })


def process_recording(key: tuple, imu: np.ndarray, c1: np.ndarray, labels: np.ndarray, cfg: dict[str, Any]):
    """Stage 1 on one recording in both segmentation modes."""
    d = cfg["data"]
    fs = d["fs"]
    subject, position, session = key
    rec_base = {"subject": subject, "position": position, "session": session}
    is_null = labels == d["null_label"]
    rec_df = pd.DataFrame({d["label_col"]: labels})
    sets = [s for s in extract_sets(rec_df, key, cfg) if s.workout not in d["exclude_workouts"]]
    set_of = np.full(len(labels), -1, dtype=np.int32)
    for s in sets:
        set_of[s.start : s.stop] = s.set_id

    rows, set_rows = [], []

    # ---- oracle mode: label-defined sets
    x = preprocess_recording(imu, c1, fs, cfg, mask=~is_null)
    for s in sets:
        res = run_stage1(x[s.start : s.stop], fs, cfg)
        rows.append(candidate_rows(res, s.start, {**rec_base, "mode": "oracle", "seg_id": s.set_id}, labels, set_of))
        t_global, _ = estimate_period(res.pc1, fs, cfg["signal"]["period"])
        set_rows.append({
            **rec_base, "set_id": s.set_id, "workout": s.workout, "start": s.start, "stop": s.stop,
            "seconds": s.n_samples / fs, "acf_strength": res.acf_strength, "T_global_s": t_global,
            "b2_count": int(round(s.n_samples / fs / t_global)), "s1_count": len(res.cand),
            "n_fft_disagree": res.n_fft_disagree,
        })

    # ---- auto mode: label-free segmentation, standardized over the whole recording
    xa = preprocess_recording(imu, c1, fs, cfg, mask=None)
    segs = detect_active_segments(xa[:, :6], fs, cfg)
    active = np.zeros(len(labels), dtype=bool)
    for k, (a, b) in enumerate(segs):
        active[a:b] = True
        res = run_stage1(xa[a:b], fs, cfg)
        rows.append(candidate_rows(res, a, {**rec_base, "mode": "auto", "seg_id": k}, labels, set_of))

    in_set = set_of >= 0
    rec_row = {
        **rec_base, "n": len(labels), "null_s": is_null.sum() / fs,
        "set_s": in_set.sum() / fs, "auto_active_s": active.sum() / fs,
        "auto_active_null_s": (active & is_null).sum() / fs,
        "auto_active_set_s": (active & in_set).sum() / fs, "n_auto_segments": len(segs),
    }
    cands = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return cands, set_rows, rec_row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    out = cfg["paths"]["processed_dir"]
    logging.basicConfig(level=logging.INFO)

    t0 = time.perf_counter()
    df = load_raw(cfg)
    jobs = []
    with ProcessPoolExecutor(args.workers) as ex:
        for key, rec in iter_recordings(df, cfg):
            jobs.append(ex.submit(
                process_recording, key, rec[d["imu_cols"]].to_numpy(np.float64),
                rec[d["extra_cols"][0]].to_numpy(np.float64),
                rec[d["label_col"]].astype(str).to_numpy(), cfg,
            ))
        del df
        results = [j.result() for j in tqdm(jobs, desc="recordings")]

    cands = pd.concat([r[0] for r in results], ignore_index=True)
    cands.to_parquet(out / "candidates.parquet", index=False)
    sets = pd.DataFrame([s for r in results for s in r[1]])
    sets.to_parquet(out / "sets.parquet", index=False)
    recs = pd.DataFrame([r[2] for r in results])
    recs.to_parquet(out / "recordings.parquet", index=False)

    print(f"done in {time.perf_counter() - t0:.0f} s")
    print(f"candidates: oracle {int((cands['mode'] == 'oracle').sum()):,}; auto {int((cands['mode'] == 'auto').sum()):,}")
    print(f"sets: {len(sets)}; ACF-strong sets: {(sets.acf_strength >= cfg['eval']['strong_set_min_acf']).mean():.2%}")
    print(recs[["null_s", "set_s", "auto_active_s", "auto_active_null_s", "auto_active_set_s"]].sum().div(3600).round(2).to_string())


if __name__ == "__main__":
    main()
