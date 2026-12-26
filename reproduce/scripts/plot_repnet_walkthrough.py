"""Figure of IMU-RepNet on one MM-Fit validation window, layer by layer (default: docs/figures/repnet_walkthrough.png).

Runs a trained checkpoint on one 12.8 s window that starts in the rest before a set and ends inside
it, so the plot shows both a non-periodic and a periodic stretch. Every intermediate tensor of
:meth:`repcount.repnet.model.IMURepNet.forward` is recomputed here and checked against the model's
own output. The last panel replays the whole set causally, as the streamer does.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from repcount.config import REPO_ROOT, load_repnet_config
from repcount.repnet.data import build_sessions, normalize_window
from repcount.repnet.infer import ReplayOutput, build_window, forward_windows, infer_spec, running_counts
from repcount.repnet.model import period_bins, self_similarity
from repcount.repnet.train import build_model

AXES = ["x", "y", "z"]
COLORS = ["#2b6cb0", "#c05621", "#2f855a"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "repnet.yaml"))
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "results" / "repnet-v1" / "models" / "repnet-seed43.pt"))
    ap.add_argument("--workout", default="w14", help="a val workout, so the checkpoint never trained on it")
    ap.add_argument("--set-index", type=int, default=6, help="index into the workout's same-hand sets")
    ap.add_argument("--into-set-s", type=float, default=9.0, help="window end, seconds after the set start")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "figures" / "repnet_walkthrough.png"))
    args = ap.parse_args()

    cfg = load_repnet_config(args.config)
    r, mc = cfg["repnet"], cfg["repnet"]["model"]
    spec = infer_spec(cfg)
    fs = r["input_fs"]
    model = build_model(cfg, use_tsm=True)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval().requires_grad_(False)

    sessions, sets = build_sessions([args.workout], cfg)
    st = sets[args.set_index]
    ses = sessions[st.session]

    # ---- one window from the session: rest, then the start of the set
    end = st.start + int(args.into_set_s * fs)
    end -= end % spec.spt
    a = end - spec.window
    assert a >= 0, "window would start before the session"
    w = normalize_window(ses.x[a:end].astype(np.float32), spec.window, spec.floor)
    n_t = spec.window // spec.spt
    tok_t = (np.arange(n_t) + 0.5) * spec.token_dt
    t = np.arange(spec.window) / fs
    set_t0 = (st.start - a) / fs
    dens_true = ses.density[a:end].reshape(n_t, spec.spt).mean(axis=1)

    # ---- the steps of IMURepNet.forward, kept separately for plotting
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(w.T))[None]
        e = model.encoder(x)                                        # (1, T, D)
        s = self_similarity(e, model.log_temperature)               # (1, T, T)
        f = model.tsm_conv(s.unsqueeze(1))                          # (1, C2, T, T)
        h = model.to_token(f.transpose(1, 2).reshape(1, n_t, -1))   # (1, T, d_model)
        h = model.transformer(h + model.pos)
        per_logit, period_logit = model.periodicity_head(h).squeeze(-1), model.period_head(h)
        p, rate = model.density_parts(per_logit, period_logit)
        ref_per, ref_period = model(x)
    assert torch.allclose(per_logit, ref_per, atol=1e-5) and torch.allclose(period_logit, ref_period, atol=1e-5), \
        "walkthrough no longer matches IMURepNet.forward"
    e, s, f = e[0].numpy(), s[0].numpy(), f[0].numpy()
    p, rate = p[0].numpy(), rate[0].numpy()
    probs = torch.softmax(period_logit[0], dim=-1).numpy()
    bins = period_bins(mc)
    density = p * rate
    count = np.cumsum(density) * spec.token_dt
    count_true = np.cumsum(dens_true) * spec.token_dt

    # ---- causal replay of the whole set, gated at the set start (as in val_scores)
    xs = ses.x[st.start : st.stop]
    hop = int(cfg["stream"]["hop_s"] * fs)
    marks = np.r_[np.arange(hop, len(xs), hop), len(xs)]
    ends = np.unique((marks - marks % spec.spt)[marks - marks % spec.spt > 0])
    pw, rw = forward_windows(model, np.stack([build_window(xs, int(k), spec) for k in ends]), "cpu")
    running = running_counts(ReplayOutput(ends, np.ones(len(ends), dtype=bool), pw, rw), spec, 0.0)
    final = int(np.floor(running[-1] + 0.5))

    # ---- figure
    fig = plt.figure(figsize=(12, 24))
    gs = GridSpec(9, 2, figure=fig, width_ratios=[1, 0.025], hspace=0.62, wspace=0.03,
                  height_ratios=[1, 1, 1.05, 2.9, 1.05, 0.9, 1.25, 1.0, 1.0])
    fig.suptitle(f"IMU-RepNet, layer by layer: MM-Fit {args.workout} (validation), set of {st.exercise} "
                 f"({st.reps} labelled reps)\none {spec.window}-sample window ({spec.window / fs:.1f} s at {fs:.0f} Hz) "
                 f"ending {args.into_set_s:.0f} s into the set; checkpoint {args.checkpoint.split('/')[-1]}",
                 fontsize=12, y=0.995)

    def panel(ax, title: str) -> None:
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.tick_params(labelsize=8.5)
        ax.set_xlim(0, spec.window / fs)

    def mark_set(ax) -> None:
        ax.axvline(set_t0, color="#c53030", lw=1.2, ls=":")

    ax = fig.add_subplot(gs[0, 0])
    for i in range(3):
        ax.plot(t, w[:, i], lw=0.8, color=COLORS[i], label=f"acc {AXES[i]}")
    mark_set(ax)
    ax.text(set_t0 + 0.1, 0.06, "set starts", color="#c53030", fontsize=8.5, transform=ax.get_xaxis_transform())
    panel(ax, f"1. Input x ∈ ℝ^(6×{spec.window}): accelerometer, block-averaged to {fs:.0f} Hz, centered and scaled "
              f"by the window std (floor {spec.floor['acc']})")
    ax.legend(fontsize=7.5, loc="lower left", ncol=3, framealpha=0.85)
    ax.grid(alpha=0.25)
    ax = fig.add_subplot(gs[1, 0])
    for i in range(3):
        ax.plot(t, w[:, 3 + i], lw=0.8, color=COLORS[i], label=f"gyro {AXES[i]}")
    mark_set(ax)
    panel(ax, f"1. Input: gyroscope, scaled separately (floor {spec.floor['gyr']}); a random 3-D rotation is applied "
              "to both in training")
    ax.legend(fontsize=7.5, loc="lower left", ncol=3, framealpha=0.85)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[2, 0])
    lim = np.percentile(np.abs(e), 99)
    im = ax.imshow(e.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower",
                   extent=[0, spec.window / fs, 0, e.shape[1]])
    mark_set(ax)
    panel(ax, f"2. Encoder output e ∈ ℝ^({n_t}×{e.shape[1]}): one {e.shape[1]}-d embedding per token "
              f"({spec.token_dt * 1000:.0f} ms); 1-D residual CNN, one stride-2 stage")
    ax.set_ylabel("embedding dim", fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[2, 1]))

    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[3, :], width_ratios=[1, 0.03, 0.85], wspace=0.3)
    ax = fig.add_subplot(sub[0, 0])
    im = ax.imshow(s, cmap="magma", origin="upper", extent=[0, spec.window / fs, spec.window / fs, 0],
                   vmin=0, vmax=np.percentile(s, 99.5))
    ax.axvline(set_t0, color="#63b3ed", lw=1.0, ls=":")
    ax.axhline(set_t0, color="#63b3ed", lw=1.0, ls=":")
    ax.set_aspect("equal")
    ax.set_ylim(spec.window / fs, 0)
    panel(ax, f"3. Self-similarity matrix S ∈ ℝ^({n_t}×{n_t})\n"
              f"S = softmax_row(−‖eᵢ − eⱼ‖² / (D·τ)) · {n_t},  τ = {model.log_temperature.exp().item():.3f} (learned)")
    ax.set_xlabel("token j (s)", fontsize=9)
    ax.set_ylabel("token i (s)", fontsize=9)
    ax.text(set_t0 + 0.5, 1.6, "rest rows: one block,\nno off-diagonal stripes", color="white", fontsize=8.5)
    ax.text(0.3, spec.window / fs - 0.4, "reps: parallel stripes,\none period apart", color="white",
            fontsize=8.5, va="bottom")
    fig.colorbar(im, cax=fig.add_subplot(sub[0, 1]))
    rows = fig.add_subplot(sub[0, 2])
    tok_s = np.arange(n_t) * spec.token_dt
    for row_s, col in [(1.5, "#718096"), (10.0, "#c05621")]:
        i = int(row_s / spec.token_dt)
        rows.plot(tok_s, s[i], color=col, lw=1.2, label=f"row at {row_s:.1f} s ({'rest' if row_s < set_t0 else 'in set'})")
    rows.axvline(set_t0, color="#c53030", lw=1.2, ls=":")
    rows.set_xlim(0, spec.window / fs)
    rows.set_title("Two rows of S: where in the window does\nthis token look like? Peaks recur every period",
                   loc="left", fontsize=10.5)
    rows.set_xlabel("token j (s)", fontsize=9)
    rows.tick_params(labelsize=8.5)
    rows.grid(alpha=0.25)
    rows.legend(fontsize=7.5, loc="upper left", framealpha=0.85)

    ax = fig.add_subplot(gs[4, 0])
    row_mag = np.abs(f).mean(axis=2)                                 # (C2, T): what to_token sees, per channel
    im = ax.imshow(row_mag, aspect="auto", cmap="viridis", origin="lower", extent=[0, spec.window / fs, 0, f.shape[0]])
    mark_set(ax)
    panel(ax, f"4. TSM features: 2 × Conv2d 3×3 → {f.shape[0]} maps of {n_t}×{n_t}; each token's row "
              f"({f.shape[0]}×{n_t} = {f.shape[0] * n_t} values) → Linear → {mc['d_model']}-d. Shown: mean |row| per map")
    ax.set_ylabel("map", fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[4, 1]))

    ax = fig.add_subplot(gs[5, 0])
    ax.fill_between(tok_t, 0, (dens_true > 0).astype(float), step="mid", color="#cbd5e0", label="target: in a set")
    ax.plot(tok_t, p, color="#2b6cb0", lw=1.5, label="periodicity σ(logit)")
    mark_set(ax)
    ax.set_ylim(-0.05, 1.05)
    panel(ax, f"5. After {mc['n_layers']} pre-norm Transformer layers ({mc['n_head']} heads, d={mc['d_model']}): "
              "periodicity head, one probability per token (BCE loss)")
    ax.legend(fontsize=7.5, loc="center left", framealpha=0.85)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[6, 0])
    im = ax.imshow(probs.T, aspect="auto", cmap="Greys", origin="lower",
                   extent=[0, spec.window / fs, -0.5, len(bins) - 0.5], vmin=0, vmax=probs.max())
    ax.plot(tok_t, np.interp(np.log(1 / rate), np.log(bins), np.arange(len(bins))), color="#c05621", lw=1.4,
            label="1 / E[1/T] (model)")
    in_set = dens_true > 0
    tgt = np.where(in_set, 1 / np.maximum(dens_true, 1e-6), np.nan)
    ax.plot(tok_t, np.interp(np.log(np.clip(tgt, bins[0], bins[-1])), np.log(bins), np.arange(len(bins))),
            color="#2f855a", lw=1.2, ls="--", label="target period (pseudo-label)")
    mark_set(ax)
    ticks = [0, 8, 16, 24, 31]
    ax.set_yticks(ticks, [f"{bins[k]:.2f}" for k in ticks])
    ax.set_ylabel("period (s)", fontsize=9)
    panel(ax, f"6. Period head: softmax over {len(bins)} log-spaced bins {bins[0]}–{bins[-1]} s per token "
              f"(soft cross-entropy, σ = {mc['period_label_sigma_bins']} bin)")
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85)
    fig.colorbar(im, cax=fig.add_subplot(gs[6, 1]))

    ax = fig.add_subplot(gs[7, 0])
    ax.plot(tok_t, count_true, color="#2f855a", lw=1.2, ls="--", label="target cumulative count")
    ax.plot(tok_t, count, color="#c05621", lw=1.6, label="Σ periodicity · E[1/T] · Δt")
    mark_set(ax)
    ax.set_ylabel("reps", fontsize=9)
    panel(ax, f"7. Density → count: this window alone holds {count[-1]:.2f} reps (target {count_true[-1]:.2f}; "
              "Huber loss on the window sum)")
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85)
    ax.grid(alpha=0.25)
    ax.set_xlabel("time in window (s)", fontsize=9)
    ax = fig.add_subplot(gs[8, 0])
    ax.step(ends / fs, running, where="post", color="#c05621", lw=1.4, label="streamed running count (real-valued)")
    ax.plot([0, len(xs) / fs], [0, st.reps], color="#2f855a", lw=1.0, ls="--", label="labelled count, uniform pacing")
    ax.set_title(f"8. Streaming over the whole set ({len(xs) / fs:.1f} s, gated at the set start): a new window every "
                 f"{cfg['stream']['hop_s']} s, token predictions averaged → {final} counted",
                 loc="left", fontsize=10.5)
    ax.set_xlim(0, len(xs) / fs)
    ax.set_xlabel("time in set (s)", fontsize=9)
    ax.set_ylabel("reps", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85)

    fig.subplots_adjust(top=0.955, bottom=0.03, left=0.07, right=0.95)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}: window {count[-1]:.2f} vs {count_true[-1]:.2f}; set {final} counted, {st.reps} labelled")


if __name__ == "__main__":
    main()
