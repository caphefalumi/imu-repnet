# IMU-RepNet: the model in detail

IMU-RepNet adapts RepNet (Dwibedi et al., CVPR 2020) to a single wrist IMU. For each 100 ms token of a 12.8 s window, it predicts two things: whether the token is part of a set, and how long one repetition lasts there. Multiplying the two gives a rep density in reps per second. Summing that density over time gives the count.

The key design choice is a **self-similarity bottleneck**. The layers after the encoder never see the motion itself. They only see how much each moment looks like every other moment. So the predictor learns what *repetition* looks like, not what any one exercise looks like.

Code: [`src/repcount/repnet/`](../reproduce/src/repcount/repnet/). Config: [`configs/repnet.yaml`](../reproduce/configs/repnet.yaml).

## Figure 1: architecture

![IMU-RepNet architecture](figures/repnet_architecture.svg)

## Figure 2: one window, layer by layer

![IMU-RepNet layer by layer on one validation window](figures/repnet_walkthrough.png)

The figure uses checkpoint `repnet-seed43` on a dumbbell shoulder press set from validation workout w14. The model never trained on this workout. The window starts in the rest before the set and ends 9 s into it, so it shows a non-periodic stretch and a periodic one side by side.

| Panel | What it shows | What to look for |
|---|---|---|
| 1 | The normalized 6-axis input | A repositioning movement around 2–3.5 s, then regular reps from 3.8 s on |
| 2 | Encoder embeddings `e` (64 dims × 128 tokens) | Embeddings that repeat once per rep after the set starts |
| 3 | Self-similarity matrix `S`, plus two of its rows | Rest is one block with no off-diagonal structure. Reps form parallel stripes one period apart. A row inside the set peaks once per rep. |
| 4 | Magnitude of the 8 TSM conv maps per token | What the Linear `to_token` layer receives |
| 5 | Periodicity `p_t` | Rises from about 0 to about 1 at the set start, matching the target |
| 6 | Period distribution over 32 log bins | Concentrated near 2.2 s and following the pseudo-label period |
| 7 | Cumulative `Σ p_t · rate_t · Δt` | 4.17 reps in this window, against a target of 4.31 |
| 8 | Causal streaming replay of the whole 23.2 s set | Running count tracks uniform pacing and ends at **10 counted, 10 labelled** |

To regenerate the figure:

```bash
PYTHONPATH=src python3 scripts/plot_repnet_walkthrough.py \
    [--checkpoint results/repnet-v1/models/repnet-seed43.pt] [--workout w14] [--set-index 6] [--into-set-s 9]
```

The script recomputes each intermediate tensor and asserts that its logits match `IMURepNet.forward`. If the model code changes in a way the figure no longer reflects, the script fails.

## Data flow and tensor shapes

| # | Stage | Operation | Output shape | Params |
|---|---|---|---|---|
| 0 | Input | 100 Hz → block average ×5 → 20 Hz. Take the newest 256 samples. Center them, then divide acc and gyro by their own std (floors 0.2 m/s², 0.05 rad/s). If the stream is shorter than 256 samples, left-pad with exact zeros. | `(B, 6, 256)` | – |
| 1 | Stem | Conv1d 6→32, k7, GroupNorm(8), ReLU | `(B, 32, 256)` | 1,440 |
| 2 | ResBlock | 32→64, k7, **stride 2**, skip = 1×1 conv. From here on, 1 token = 2 samples = 100 ms. | `(B, 64, 128)` | 45,504 |
| 3 | ResBlock | 64→64, k7, dilation 2, identity skip | `(B, 64, 128)` | 57,728 |
| 4 | ResBlock | 64→64, k7, dilation 4, identity skip | `(B, 64, 128)` | 57,728 |
| 5 | Projection | Conv1d 1×1 64→64, transpose → embeddings `e` | `(B, 128, 64)` | 4,160 |
| 6 | **TSM** | `d_ij = ‖e_i − e_j‖² / D`, `S = 128 · softmax_j(−d / τ)`. τ is learned and starts at 1.0. In the trained model τ ≈ 0.89. | `(B, 128, 128)` | 1 |
| 7 | TSM conv | Conv2d 1→32 3×3, ReLU, Conv2d 32→8 3×3, ReLU | `(B, 8, 128, 128)` | 2,632 |
| 8 | Row flatten | Token `i` takes row `i` of all 8 maps | `(B, 128, 1024)` | – |
| 9 | to_token | Linear 1024→128, plus learned positional embedding | `(B, 128, 128)` | 131,200 + 16,384 |
| 10 | Transformer | 2 pre-norm encoder layers: 4 heads, FF 256, dropout 0.1 | `(B, 128, 128)` | 264,960 |
| 11a | Periodicity head | Linear 128→1, sigmoid → `p_t` | `(B, 128)` | 129 |
| 11b | Period head | Linear 128→32, softmax `q_tk` over bins `T_k` (geomspace 0.4–6.4 s) | `(B, 128, 32)` | 4,128 |
| 12 | Density | `rate_t = Σ_k q_tk / T_k`, `density_t = p_t · rate_t` | `(B, 128)` | – |
| | **Total** | | | **585,994** |

The encoder's receptive field is about 169 input samples, or about 8.5 s. That is long enough for each embedding to cover one or more reps of most exercises.

Predicting `E[1/T]` rather than `1/E[T]` makes the density, and therefore the count, linear in the predicted distribution. Spreading probability over neighbouring bins changes the count smoothly.

## Training

**Targets** ([`labels.py`](../reproduce/src/repcount/repnet/labels.py), [`data.py`](../reproduce/src/repcount/repnet/data.py)). MM-Fit labels only one count per set. Where Stage 1 v2 finds exactly that many peaks in a set, the intervals between those peaks give the local tempo. Otherwise, pacing is assumed to be uniform. In both cases, the density is rescaled to integrate to the labelled count, so the label sets the count and the pseudo-events only shape it.

**Windows** (`WindowSampler`) are drawn as follows:

| Share | Source |
|---|---|
| 30 % | Synthetic. Take a real set and either loop one rep or shuffle its reps. Use 2–30 reps at a tempo of ×0.6–1.6 with ±15 % jitter, and add 0–8 s of real rest around them. This is RepNet's data trick, applied to IMU. |
| 20 % | A window ending anywhere in a session, mostly rest |
| 50 % | A window ending inside a set. Half of these are cut at the set start, matching what a gated stream delivers. |

Augmentation: time warp ×0.7–1.4, random 3-D rotation (applied to acc and gyro together), amplitude ×0.7–1.3, and Gaussian noise with σ = 0.02. Padded tokens and other-hand sets are masked out of the loss.

**Loss** ([`train.py`](../reproduce/src/repcount/repnet/train.py)), computed on unmasked tokens:

- `1.0 × BCE(p_t, density_t > 0)`
- `1.0 × soft cross-entropy` on the period bins, using a Gaussian target (σ = 1 bin, in log space) centred at `T = 1/density`. This term applies to in-set tokens only.
- `0.5 × Huber(Σ predicted density · Δt, Σ target density · Δt)`, which compares the count within each window

**Optimisation**: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule over 40 epochs × 100 steps, batch size 64, gradient clipping at 1.0. The kept checkpoint has the best validation score. The score is the MAE of the final count plus the running-count error at 25, 50 and 75 % of each set. Almost every set has 10 reps, so the final count alone barely separates checkpoints.

**Validation results** from `results/repnet-v1/train_summary.json`, as means over seeds 42–44. These are validation numbers only, not test numbers:

| Variant | Uses TSM | Synthetic share | Params | Val MAE (reps) | Val score | Train time |
|---|---|---|---|---|---|---|
| `repnet` | yes | 0.3 | 585,994 | 0.171 | 0.444 | ~530 s |
| `no_tsm` | no: Linear 64→128 on `e` | 0.3 | 460,481 | 0.241 | 0.555 | ~290 s |
| `no_synth` | yes | 0.0 | 585,994 | 0.167 | 0.400 | ~520 s |

## Streaming inference

Code: [`infer.py`](../reproduce/src/repcount/repnet/infer.py).

`RepNetStreamer.update(chunk)` block-averages incoming samples to 20 Hz. Whenever a new token is complete (at most every 0.5 s hop), it runs one window ending at the newest sample. Only samples that have already arrived are used.

`TokenAggregator` averages `p_t` and `rate_t` over every window that has covered token `t`. Each token is seen by up to 128 overlapping windows. The count is:

```
count = floor( Σ_{t : p_t ≥ θ} p_t · rate_t · Δt + offset )
```

θ ∈ {0, 0.3, 0.5} and offset ∈ {0.3, …, 0.7} are chosen on validation data only.

**IMU-RepNet+S1** is a hybrid. It keeps Stage 1's peak detector on the raw buffer but replaces Stage 1's ACF period estimate with the learned per-token period `1/rate_t`.

For continuous streams without set gating, `stream.repnet_gate` opens a set when the mean periodicity of the newest 20 tokens (2 s) crosses an on-threshold, with hysteresis.
