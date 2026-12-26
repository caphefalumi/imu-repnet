"""Training loop of IMU-RepNet. Touches only the workouts it is given."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from repcount.repnet.data import Session, SetInfo, WindowSampler
from repcount.repnet.infer import InferSpec, build_window, forward_windows, infer_spec, running_counts, ReplayOutput
from repcount.repnet.model import IMURepNet, period_bins, soft_period_targets


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def build_model(cfg: dict[str, Any], use_tsm: bool) -> IMURepNet:
    r = cfg["repnet"]
    return IMURepNet(r["model"], r["window_samples"] // r["samples_per_token"], use_tsm)


def batch_loss(model: IMURepNet, batch: dict[str, torch.Tensor], bins: torch.Tensor, cfg: dict[str, Any],
               spec: InferSpec) -> tuple[torch.Tensor, dict[str, float]]:
    """Period cross-entropy, periodicity BCE and window-count Huber loss over the masked tokens."""
    r = cfg["repnet"]
    w, m = r["train"]["loss_weights"], r["model"]
    mask, density = batch["mask"], batch["density"]
    per_logit, period_logit = model(batch["x"])
    periodic = (density > 0) & mask
    bce = F.binary_cross_entropy_with_logits(per_logit[mask], periodic[mask].float()) if mask.any() else per_logit.sum() * 0
    if periodic.any():
        t = (1.0 / density[periodic]).clamp(m["period_range_s"][0], m["period_range_s"][1])
        target = soft_period_targets(t, bins, m["period_label_sigma_bins"])
        ce = -(target * F.log_softmax(period_logit[periodic], dim=-1)).sum(-1).mean()
    else:
        ce = period_logit.sum() * 0
    p, rate = model.density_parts(per_logit, period_logit)
    pred = (p * rate * mask).sum(1) * spec.token_dt
    true = (density * mask).sum(1) * spec.token_dt
    count = F.huber_loss(pred, true)
    loss = w["period"] * ce + w["periodicity"] * bce + w["count"] * count
    return loss, {"ce": ce.item(), "bce": bce.item(), "count": count.item()}


def val_scores(model: IMURepNet, sessions: list[Session], sets: list[SetInfo], cfg: dict[str, Any], device: str) -> dict[str, float]:
    """Set-gated causal replay of the validation sets at the input rate.

    ``mae`` is the error of the final count. ``score``, which selects the checkpoint, adds the error
    of the running count at fractions of the set against uniform pacing: almost every set ends at 10
    reps, so the final count alone hardly separates checkpoints, whereas running counts vary.
    """
    spec = infer_spec(cfg)
    train = cfg["repnet"]["train"]
    hop = int(train["val_hop_s"] * cfg["repnet"]["input_fs"])
    windows, spans, ends_all = [], [], []
    for s in sets:
        x = sessions[s.session].x[s.start : s.stop]
        marks = np.r_[np.arange(hop, len(x), hop), len(x)]
        ends = marks - marks % spec.spt
        ends = np.unique(ends[ends > 0])
        spans.append((len(windows), len(windows) + len(ends)))
        ends_all.append(ends)
        windows.extend(build_window(x, int(e), spec) for e in ends)
    p, rate = forward_windows(model, np.stack(windows), device)
    final, running = [], []
    for s, (a, b), ends in zip(sets, spans, ends_all):
        out = ReplayOutput(ends, np.ones(len(ends), dtype=bool), p[a:b], rate[a:b])
        c = running_counts(out, spec, 0.0)
        final.append(abs(np.floor(c[-1] + 0.5) - s.reps))
        for f in train["val_fractions"]:
            i = max(int(np.searchsorted(ends, f * (s.stop - s.start), side="right")) - 1, 0)
            running.append(abs(c[i] - s.reps * f))
    mae = float(np.mean(final))
    return {"mae": mae, "score": mae + float(np.mean(running))}


def train_one(cfg: dict[str, Any], variant: dict[str, Any], seed: int, train: tuple[list[Session], list[SetInfo]],
              val: tuple[list[Session], list[SetInfo]], out: Path, device: str, log=print,
              epochs: int | None = None) -> dict[str, Any]:
    """Train one model, keep the checkpoint with the best validation score and return its training record."""
    t = cfg["repnet"]["train"]
    spec = infer_spec(cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg, variant["use_tsm"]).to(device)
    sampler = WindowSampler(*train, cfg, variant["synthetic_frac"])
    bins = torch.tensor(period_bins(cfg["repnet"]["model"]), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    n_epochs = epochs or t["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_epochs * t["steps_per_epoch"])
    best, best_mae, best_epoch, history, t0 = float("inf"), float("inf"), -1, [], time.time()
    for epoch in range(n_epochs):
        model.train()
        totals: dict[str, float] = {}
        for _ in range(t["steps_per_epoch"]):
            b = sampler.batch(rng, t["batch_size"])
            batch = {k: torch.from_numpy(v).to(device) for k, v in b.items()}
            loss, parts = batch_loss(model, batch, bins, cfg, spec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + v / t["steps_per_epoch"]
        val_s = val_scores(model, *val, cfg, device)
        history.append({"epoch": epoch, "val_mae": val_s["mae"], "val_score": val_s["score"], **totals,
                        "elapsed_s": time.time() - t0})
        log(f"epoch {epoch:3d} val score {val_s['score']:.3f} MAE {val_s['mae']:.3f} "
            + " ".join(f"{k} {v:.3f}" for k, v in totals.items()) + f" [{time.time() - t0:.0f}s]")
        if val_s["score"] < best:
            best, best_mae, best_epoch = val_s["score"], val_s["mae"], epoch
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out.with_suffix(".pt"))
        if epoch - best_epoch >= t["patience"]:
            break
    record = {"seed": seed, "variant": variant, "best_val_score": best, "best_val_mae": best_mae, "best_epoch": best_epoch,
              "train_seconds": time.time() - t0, "history": history,
              "n_params": sum(p.nelement() for p in model.parameters())}
    out.with_suffix(".json").write_text(json.dumps(record, indent=2))
    return record
