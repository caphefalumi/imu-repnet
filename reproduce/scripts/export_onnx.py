"""Export a trained IMU-RepNet checkpoint to ONNX, check it against PyTorch, and write what a port needs.

Writes to ``results/onnx/<name>/``:

- ``imu_repnet.onnx``: one window in, per-token periodicity, rep rate and period distribution out.
- ``imu_repnet.json``: the pre- and post-processing constants a runtime needs (sample rates, window size,
  normalization floors, token length, count threshold and offset chosen on validation).
- ``test_vectors.json``: real validation windows with the expected outputs, for checking a port.
- ``stream_vectors.json``: one validation set streamed hop by hop: raw 100 Hz chunks in, running count out.

The default checkpoint is the one the streaming benchmark selected on validation
(``results/stream-v1/selection.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from repcount.config import REPO_ROOT, load_repnet_config
from repcount.data.mmfit import load_labels, session_imu, session_sets
from repcount.repnet.data import build_sessions
from repcount.repnet.infer import RepNetStreamer, build_window, infer_spec
from repcount.repnet.model import IMURepNet, period_bins
from repcount.repnet.train import build_model


class Deployable(nn.Module):
    """IMU-RepNet for one window, with its heads turned into the quantities the counter consumes.

    Same computation as :meth:`IMURepNet.forward` (checked numerically after export), written with
    ops that on-device converters accept: the Gram diagonal is a sum of squares, not ``diagonal()``,
    and every shape is fixed, so the graph has no shape arithmetic or control flow.
    """

    def __init__(self, model: IMURepNet) -> None:
        super().__init__()
        assert model.use_tsm, "export written for the TSM variant"
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        e = m.encoder(x)                                                  # (1, T, D)
        t, d = e.shape[1], e.shape[2]
        sq = (e * e).sum(-1)                                              # (1, T)
        d2 = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2 * e @ e.transpose(1, 2)).clamp_min(0.0) / d
        s = torch.softmax(-d2 / m.log_temperature.exp(), dim=-1) * t     # (1, T, T)
        f = m.tsm_conv(s.unsqueeze(1))                                    # (1, C, T, T)
        h = m.to_token(f.transpose(1, 2).reshape(1, t, -1))
        h = m.transformer(h + m.pos)
        per_logit, period_logit = m.periodicity_head(h).squeeze(-1), m.period_head(h)
        p, rate = m.density_parts(per_logit, period_logit)
        return p, rate, torch.softmax(period_logit, dim=-1)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "repnet.yaml"))
    ap.add_argument("--selection", default=str(REPO_ROOT / "results" / "stream-v1" / "selection.json"))
    ap.add_argument("--variant", default="repnet")
    ap.add_argument("--seed", type=int, help="default: the best-validation seed in --selection")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--name", default="imu-repnet-v1")
    ap.add_argument("--val-workout", default="w14", help="validation workout for the test vectors")
    args = ap.parse_args()

    cfg = load_repnet_config(args.config)
    sel = json.loads(Path(args.selection).read_text())
    seeds = sel["repnet"][args.variant]
    seed = args.seed if args.seed is not None else seeds["best_seed"]
    post = seeds["seeds"][str(seed)]
    ckpt = cfg["paths"]["results_dir"] / sel["train_run"] / "models" / f"{args.variant}-seed{seed}.pt"
    out_dir = cfg["paths"]["results_dir"] / "onnx" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "imu_repnet.onnx"

    r, spec = cfg["repnet"], infer_spec(cfg)
    model = build_model(cfg, cfg["repnet"]["train"]["variants"][args.variant]["use_tsm"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval().requires_grad_(False)
    torch.backends.mha.set_fastpath_enabled(False)   # plain attention ops, not the fused inference kernel
    wrapped = Deployable(model).eval()

    # ---- export
    dummy = torch.zeros(1, 6, spec.window)
    raw_path = out_dir / "imu_repnet.unoptimized.onnx"
    torch.onnx.export(wrapped, (dummy,), str(raw_path), opset_version=args.opset, dynamo=False,
                      do_constant_folding=True,
                      input_names=["imu_window"], output_names=["periodicity", "rate", "period_probs"])
    # Basic offline optimization folds the remaining shape arithmetic; it keeps standard ONNX ops only.
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(onnx_path)
    ort.InferenceSession(str(raw_path), so, providers=["CPUExecutionProvider"])
    raw_path.unlink()
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    ops = sorted({n.op_type for n in graph.graph.node})
    assert all(n.domain in ("", "ai.onnx") for n in graph.graph.node), "non-standard op in the exported graph"

    # ---- real validation windows: every hop of a few sets, as the streamer builds them
    sessions, sets = build_sessions([args.val_workout], cfg)
    hop = int(cfg["stream"]["hop_s"] * r["input_fs"])
    windows = []
    for st in sets[::9]:
        xs = sessions[st.session].x[st.start : st.stop]
        for e in range(hop, len(xs) + 1, hop):
            e -= e % spec.spt
            windows.append(build_window(xs, e, spec))
    win = np.stack(windows).transpose(0, 2, 1).astype(np.float32)   # (N, 6, W)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = [sess.run(None, {"imu_window": w[None]}) for w in win]
    got = [np.concatenate([o[k] for o in outs]) for k in range(3)]
    with torch.no_grad():   # reference = the unmodified model, not the export wrapper
        per_logit, period_logit = model(torch.from_numpy(win))
        ref = [t.numpy() for t in (*model.density_parts(per_logit, period_logit), torch.softmax(period_logit, -1))]
    diffs = {n: float(np.abs(a - b).max()) for n, a, b in zip(["periodicity", "rate", "period_probs"], got, ref)}
    count_diff = float(np.abs((got[0] * got[1]).sum(1) - (ref[0] * ref[1]).sum(1)).max() * spec.token_dt)
    print(f"{len(win)} windows; max |onnx - torch|: {diffs}; window count {count_diff:.2e} reps")
    assert max(diffs.values()) < 1e-4, "ONNX output differs from PyTorch"

    # ---- streaming vector: raw 100 Hz chunks of one set through the PyTorch streamer
    fs = cfg["data"]["fs"]
    labels = load_labels(cfg["paths"]["root"], args.val_workout)
    frame, raw = session_imu(cfg["paths"]["root"], args.val_workout, cfg["data"]["devices"][0], fs)
    st_raw = next(s for s in session_sets(labels, frame, args.val_workout, int(cfg["data"]["min_set_seconds"] * fs))
                  if s.exercise not in cfg["data"]["other_hand_exercises"])
    raw_set = raw[st_raw.start : st_raw.stop].astype(np.float32)
    hop_raw = int(cfg["stream"]["hop_s"] * fs)
    streamer = RepNetStreamer(model, cfg, post["theta"], post["offset"])
    chunks, counts = [], []
    for a in range(0, len(raw_set), hop_raw):
        chunk = raw_set[a : a + hop_raw]
        chunks.append(np.round(chunk, 6).tolist())
        counts.append(streamer.update(chunk.astype(np.float64)))

    # ---- metadata and vectors
    n_tok, n_bins = spec.window // spec.spt, r["model"]["n_period_bins"]
    meta = {
        "model": {"file": onnx_path.name, "sha256": sha256(onnx_path), "opset": args.opset,
                  "checkpoint": str(ckpt.relative_to(REPO_ROOT)), "variant": args.variant, "seed": seed,
                  "n_params": sum(p.numel() for p in model.parameters()),
                  "ops": ops, "n_nodes": len(graph.graph.node),
                  "val_mae_reps": post["val_MAE"]},
        "input": {"name": "imu_window", "shape": [1, 6, spec.window], "dtype": "float32",
                  "channel_order": ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"],
                  "units": {"acc": "m/s^2 (gravity included)", "gyr": "rad/s"}},
        "outputs": {
            "periodicity": {"shape": [1, n_tok], "meaning": "P(token is inside a set), 0..1"},
            "rate": {"shape": [1, n_tok], "meaning": "expected reps per second E[1/T] of each token"},
            "period_probs": {"shape": [1, n_tok, n_bins],
                             "meaning": "softmax over period_bins_s for each token"}},
        "preprocessing": {"raw_fs_hz": fs, "input_fs_hz": r["input_fs"], "block_average": spec.step,
                          "window_samples": spec.window, "samples_per_token": spec.spt,
                          "token_seconds": spec.token_dt, "scale_floor": spec.floor},
        "postprocessing": {"theta": post["theta"], "offset": post["offset"], "hop_seconds": cfg["stream"]["hop_s"],
                           "period_bins_s": [round(float(b), 6) for b in period_bins(r["model"])],
                           "gate": {"tokens": cfg["stream"]["repnet_gate"]["gate_tokens"],
                                    **{k: sel["repnet_gate"][k] for k in ("on_thresh", "backfill_s", "tail_s")},
                                    "off_margin": cfg["stream"]["repnet_gate"]["off_margin"],
                                    "merge_gap_s": cfg["stream"]["repnet_gate"]["merge_gap_s"],
                                    "min_duration_s": cfg["stream"]["repnet_gate"]["min_duration_s"]}},
        "check": {"windows": len(win), "max_abs_diff_vs_torch": diffs},
    }
    (out_dir / "imu_repnet.json").write_text(json.dumps(meta, indent=2))
    pick = np.linspace(0, len(win) - 1, 4).astype(int)
    (out_dir / "test_vectors.json").write_text(json.dumps({
        "note": "imu_window is already block-averaged and normalized; compare outputs with atol 1e-4",
        "cases": [{"imu_window": np.round(win[i][None], 6).tolist(),
                   "periodicity": np.round(got[0][i], 6).tolist(),
                   "rate": np.round(got[1][i], 6).tolist()} for i in pick]}))
    (out_dir / "stream_vectors.json").write_text(json.dumps({
        "note": "raw 100 Hz (N, 6) chunks of one validation set, fed in order; count = displayed count after each",
        "workout": args.val_workout, "exercise": st_raw.exercise, "labelled_reps": st_raw.reps,
        "chunks": chunks, "counts": counts}))
    size_kb = onnx_path.stat().st_size / 1024
    print(f"wrote {out_dir}: onnx {size_kb:.0f} KB, seed {seed}, theta {post['theta']}, offset {post['offset']}; "
          f"stream vector: {st_raw.exercise}, {st_raw.reps} labelled, final count {counts[-1]}")


if __name__ == "__main__":
    main()
