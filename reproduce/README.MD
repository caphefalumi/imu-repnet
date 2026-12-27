# Rep Counting from Wearable IMU: Exercise-Agnostic Signal Processing

## 0. Purpose of this document

This README is the implementation spec for Claude Code. It defines:

1. **Stage 1**, an exercise-agnostic signal-processing repetition counter: it detects candidate rep peaks with a period-adaptive peak detector, and the count is the number of candidates.
2. A **benchmark** comparing Stage 1 against baseline methods under a leakage-free protocol.

Read this whole file before writing code. Follow the milestones in §9 in order. **Never fabricate or estimate results.** Every number in a report must come from code that was actually run.

---

## 1. Data

### 1.1 Format

The input is a single CSV file (path set in `configs/default.yaml`) with one row per sample:

| Column | Type | Meaning |
|---|---|---|
| `Subject` | int | Participant ID |
| `Position` | str | Sensor placement (e.g. `wrist`; others may exist, such as `pocket` or `leg`) |
| `Session` | int | Recording session ID |
| `A_x, A_y, A_z` | float | Accelerometer, 3 axes |
| `G_x, G_y, G_z` | float | Gyroscope, 3 axes |
| `C_1` | float | Additional sensor channel (likely a body-capacitance sensor; verify) |
| `Workout` | str | Per-sample activity label. `Null` means no exercise (rest or transition). |

Example rows:

```csv
Subject,Position,Session,A_x,A_y,A_z,G_x,G_y,G_z,C_1,Workout
1,wrist,1,0.501125,0.500625,0.5005,0.50015625,0.4999625,0.5003125,0.5012268827160199,Null
1,wrist,1,0.50025,0.49975,0.50125,0.49953125,0.50055,0.50008125,0.5015841873729912,Null
```

### 1.2 Known properties and assumptions (verify in Milestone 1)

- **Values appear min–max normalized to [0, 1] and centered near 0.5.** Treat absolute amplitude as arbitrary. Always mean-center per recording. Do not use physical-unit thresholds such as "1 g".
- **There is no timestamp column.** Rows are assumed to be in temporal order within each `(Subject, Position, Session)` group. The sampling rate `fs` is a config value, **default 20 Hz** (the schema matches the public RecGym dataset, which is sampled at 20 Hz). Sanity check: dominant frequencies during workouts should fall roughly in 0.2–2 Hz under the assumed `fs`. If they don't, flag it and stop.
- **Recording unit:** one contiguous time series per `(Subject, Position, Session)`.
- **Set definition:** a maximal contiguous run of identical non-`Null` `Workout` labels within one recording. Discard runs shorter than `min_set_seconds` (default 5 s).

### 1.3 Ground truth: the critical issue

**The CSV contains no rep-count or rep-timestamp labels**, only per-sample exercise labels. The benchmark needs rep ground truth. Handle this in Milestone 1 as follows, in order of preference:

1. **External labels.** Check whether rep counts or rep timestamps exist alongside the dataset (a separate file or dataset documentation). If they do, write a loader and use them.
2. **Manual annotation of a subset (required if (1) is unavailable).** Build `tools/annotate.py`, a matplotlib or Plotly tool that shows one set at a time (PCA signal plus raw channels, with candidate peaks overlaid). The annotator clicks to add or remove rep events and saves to `data/annotations/reps.csv` with columns `Subject,Position,Session,set_id,rep_index,sample_idx`. Target at least 2 sets per (subject × workout × position) and **at least 300 sets in total**. All benchmark numbers in the final report use only human-annotated sets.

Write a short `docs/ground_truth.md` stating which option was used and how many sets and reps were annotated.

---

## 2. Method: Stage 1, exercise-agnostic rep counting

Stage 1 counts reps from one wearable's accelerometer and gyroscope without knowing the exercise and without learned weights. It projects the motion onto its dominant direction, measures how long one rep takes, and counts one peak per rep. Implement it in `src/repcount/signal/`; all functions are pure (NumPy/SciPy) and unit-tested. `run_stage1` in `signal/pipeline.py` runs steps 2.4–2.8 on one segment.

Two configurations share the code. **v1** is the original (`configs/default.yaml`, used for RecGym). **v2**, the proposed version (`configs/mmfit.yaml`), changes the preprocessing, adds two steps and re-tunes the peak rule. Every difference is a config switch, so v1 stays reproducible.

![Stage 1 v2: from raw IMU streams to a rep count](docs/figures/stage1_v2_flow.svg)

*Figure 1. Stage 1 v2. Orange boxes are new or changed in v2; the code path of each step is on the right.*

### 2.1 Input and resampling

- **Input:** one device's 3-axis accelerometer (m/s², gravity included) and 3-axis gyroscope (rad/s). MM-Fit streams run at about 100 Hz with irregular, sometimes duplicated timestamps, and the accelerometer and gyroscope are not sampled at the same instants. RecGym's CSV is already uniform at 20 Hz.
- **Resampling** (`data/mmfit.py`): rows that share a timestamp are averaged; then both streams are linearly interpolated onto one uniform grid at `data.fs` = 100 Hz, over the time both streams cover. The video frame number is interpolated too, so set labels (given in frames, inclusive) map to sample ranges.
- **Result:** one `(N, 6)` matrix per session, `[acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z]`.

### 2.2 Preprocessing, per session (`signal/preprocess.py`)

1. **Center the channels.** Subtract each channel's mean. In `oracle` mode the mean is taken over the in-set samples; in `auto` mode, over the whole recording.
   - v1 also divides each channel by its standard deviation (z-scoring).
   - v2 (`standardize: false`) keeps physical units. PCA (2.4) follows the direction of largest variance. After z-scoring, every axis has unit variance, so an axis that barely moves gets as much weight as the one carrying the rep, and PC1 drifts toward noise. In physical units, the axes that move most dominate PC1.
   - Keep z-scoring for data without physical units, such as RecGym's min–max-normalized values.
2. **Band-pass 0.1–3 Hz.** Butterworth, order 4, second-order sections, zero-phase (`sosfiltfilt`).
   - Applied to the whole session, not per set, so set edges get no filter transients.
   - It removes gravity and slow orientation drift below 0.1 Hz, and noise above 3 Hz. Reps last about 0.6–6 s, i.e. 0.17–1.7 Hz.
3. The accelerometer and gyroscope magnitudes are added as channels 7–8. Stage 1 does not use them.

### 2.3 Segmentation

- **`oracle`:** the labelled set boundaries. In MM-Fit these are frames mapped to samples; in RecGym, runs of one `Workout` label of at least 5 s. This separates counting errors from segmentation errors, and the MM-Fit benchmark (§11) uses it.
- **`auto`** (`signal/segment.py`, RecGym pipeline): sliding windows of 8 s, hop 0.5 s. A window is active when the ACF of its PC1 has a peak of at least `on_thresh` (0.5) at lags 0.4–6 s and its RMS is at least `min_rms`.
  - Hysteresis switches the state off below `off_thresh` (0.35).
  - Active stretches are padded by 2 s and merged across gaps shorter than 2 s; segments shorter than 5 s are dropped.

### 2.4 Projection onto PC1 (`signal/pca.py`)

- Mean-center the segment's six channels, take the SVD, and project onto the first right-singular vector: `s(t) = x(t) · v₁`.
- The result is one signal along the dominant movement, whatever the exercise and however the watch sits on the wrist. Its sign is arbitrary: `pc1` makes the largest excursion positive, and in v2 step 2.8 decides the sign.

### 2.5 Period estimation (`signal/period.py`)

- **Unbiased ACF**, computed via FFT: `r(k) = Σ s(n) s(n+k) / (N − k)`, normalized so `r(0) = 1`, up to lag `N/2`.
- **Period pick.** Look at the ACF's local maxima with `r > 0` in the lag range 0.4–6 s. Take the **first** (shortest lag) one whose height is at least `dominance_ratio` (0.8) × the highest one, and refine its lag with a parabola through the three points around it.
  - "First dominant" rather than "highest", because multiples 2T and 3T can be as high as T on a clean periodic signal.
  - With no ACF peak in range, fall back to the strongest FFT frequency in the same range.
- **Local period T(t).** First pick the global period T_g of the whole set. Then repeat the pick in sliding windows of max(8 s, 3·T_g), hop 0.5 s.
  - Windows without an ACF peak use the FFT. When ACF and FFT disagree by more than 2×, the ACF value is kept and the disagreement is logged.
  - The window periods are median-filtered over 5 windows, then interpolated to every sample. Sets shorter than one window use T_g throughout.
- The height of the picked ACF peak is reported as the set's periodicity (`acf_strength`).

### 2.6 Adaptive low-pass (new in v2, `lowpass_harmonics: 2.0`)

- Low-pass PC1 at `f_c = 2 / median T(t)`, twice the set's rep frequency (Butterworth, order 2, zero-phase). The step is skipped when `f_c` is at or above the Nyquist frequency.
- **Why:** a rep's fundamental is at `1/T`. Sub-movements inside a rep produce extra peaks at 2–4× that frequency: a pause at the top, the wobble of the dumbbell turning, a two-phase arm path. A cut-off at 2× keeps the rep's rhythm and flattens the sub-movements.
- The cut-off follows each set's own tempo. Fast sets keep their reps (jumping jacks at 0.65 s per rep get a 3 Hz cut-off), whereas the fixed 1 Hz low-pass of `REP_COUNTING.md` attenuates them.

### 2.7 Peak detection (`signal/peaks.py`)

1. Take every local maximum of the signal.
2. **Prominence:** keep peaks with prominence ≥ `beta` × the rolling inter-quartile range of the signal (centered 8 s window). The IQR is a robust amplitude scale: it follows how hard the set is performed and is not inflated by single spikes. `beta` is 0.15 in v2 (0.3 in v1).
3. **Spacing:** greedy non-maximum suppression in order of decreasing prominence. A peak is kept unless an already kept peak lies closer than `alpha` × T(t) at its position. `alpha` is 0.6 in v2 (0.5 in v1, 0.6 in `REP_COUNTING.md`). The local period lets the spacing follow tempo changes within a set.
4. Record each kept peak's width at half prominence.

### 2.8 Max-count polarity (new in v2, `polarity: max_count`)

- Run 2.7 on `s` and on `−s`, and keep the side with more peaks (ties keep `s`).
- **Why:** a set starts and ends at rest, and every rep is an excursion away from rest and back. N reps give N excursion peaks on one side, but only N − 1 returns to rest on the other; the first and last rest periods are flat edges, not peaks.
- Which side is the excursion depends on the exercise and on how the watch is worn. v1's sign rule (largest excursion positive, `polarity: excursion`) picks the rest side whenever rest is the extreme of the motion, for example reps that hold near the top. Counting both sides and keeping the larger count is also the rule of `REP_COUNTING.md` §6.

### 2.9 Output

- **Count** = the number of kept peaks.
- **Per peak:** sample index, local period, prominence, width and robust amplitude.
- **Per segment** (`Stage1Result`): the signal the peaks were picked on (PC1 after low-pass and sign choice), T(t), the ACF strength, and the number of ACF/FFT disagreements.

### 2.10 Worked example

![Stage 1 v2 step by step on one MM-Fit set](docs/figures/stage1_v2_walkthrough.png)

*Figure 2. Stage 1 v2 on one MM-Fit training set: w01, left watch, shoulder press, 11 labelled reps.*
- The panels follow steps 2.1–2.8.
- The bottom strip is v1 on the same set. It counts 20: after z-scoring and without the low-pass, the sub-movements of each rep become peaks.
- On this set, v2 counts 14 without the adaptive low-pass, 10 without max-count polarity, and 20 with z-scored channels.
- Regenerate the figure with `python scripts/plot_stage1_walkthrough.py`. It recomputes the steps and checks that its count matches `run_stage1`.

### 2.11 Settings: v1 and v2

| Step | Config key (`signal.*`) | v1 (`default.yaml`) | v2 (`mmfit.yaml`) |
|---|---|---|---|
| Center / scale (2.2) | `standardize` | `true` (z-score) | `false` (physical units) |
| Band-pass (2.2) | `bandpass`, `bandpass_order` | 0.1–3 Hz, order 4 | same |
| Period pick (2.5) | `period.lag_range_s`, `period.dominance_ratio` | 0.4–6 s, 0.8 | same |
| Harmonic check (2.12) | `harmonic_margin` | off | off |
| Adaptive low-pass (2.6) | `lowpass_harmonics`, `lowpass_order` | off | 2.0, order 2 |
| Peak prominence (2.7) | `peaks.beta` | 0.3 | 0.15 |
| Peak spacing (2.7) | `peaks.alpha` | 0.5 | 0.6 |
| Polarity (2.8) | `polarity` | `excursion` | `max_count` |

The v2 values were chosen by grid search on the MM-Fit train + val workouts only (§11). Effect of each change, measured on the held-out test workouts (same-hand sets, both watches; MAE from `results/<run>/report.md`):

| Variant | MAE |
|---|---|
| **v2** | **0.59** |
| v2 without the adaptive low-pass | 0.65 |
| v2 without max-count polarity | 0.74 |
| v2 with v1's `alpha`, `beta` | 0.78 |
| v2 with z-scored channels | 0.81 |
| v1 with re-tuned `alpha`, `beta`, dominance | 0.87 |
| v1 | 1.19 |

### 2.12 Tried and not used

All of these were judged on the train + val workouts only.

- **Harmonic check** (`harmonic_margin`, kept as an option, off):
  - What it does: double T when the six channels' variance-weighted ACF is clearly higher at 2T than at T.
  - What it targets: exercises whose dominant axis moves twice per rep; in the test split's w00 and w05, push-ups are counted double.
  - Why it's off: it never helped on train + val, because it also doubles T for alternating-leg lunges and so halves their count.
- **Edge padding:** pad the set with its minimum, so a rep cut by the set boundary becomes a peak. It added about one false rep per set.
- **Gap filling:** add reps where two peaks are more than 1.6·T apart. It added false reps: train + val MAE rose from 0.16 to about 0.26 in development runs.
- **Rest-anchored polarity** (sign from the signal level at the set edges) and **most-periodic projection** (the most periodic of PC1 of acc, gyro, or all six channels): both did worse than max-count polarity and PC1 of all six channels.

Known limits:
- A single wrist cannot tell two movements per rep from one when every axis repeats twice per rep (some push-up sets).
- In alternating-arm exercises a watch sees only its own arm's reps; the MM-Fit benchmark reports those sets separately (§11).

---

## 3. Baselines

Implement every baseline behind the same interface, `count(segment) -> (n_reps, rep_indices | None)`.

| ID | Name | Description |
|---|---|---|
| B1 | Naive peaks | Accelerometer magnitude, low-pass at 3 Hz, `find_peaks` with fixed `distance` and `prominence`, grid-searched once on the training folds and then frozen. |
| B2 | Spectral count | `n = round(duration / T)`, with `T` from the autocorrelation (or FFT) over the whole set. No peak timestamps. |
| S1 | **Stage 1** | The adaptive detector of §2. |

All tunable parameters of all methods are tuned **only on training and validation folds**.

---

## 4. Evaluation protocol

- **Cross-validation: leave-one-subject-out (LOSO).** Stage 1 has no learned parameters; anything that is tuned (such as B1's grid search) is tuned on the training subjects of each fold only, optionally holding one of them out as validation. No subject ever appears in both train and test.
- Run separately per `Position`, plus pooled over all positions. The wrist results are the headline.
- Report results in both segmentation modes: `oracle` (counting only) and `auto` (end to end).
- Use fixed seeds (`seed: 42`).

### 4.1 Metrics

**Count level** (per set):
- MAE and RMSE of the count
- MAPE
- **OBO accuracy** (|error| ≤ 1)
- Exact accuracy
- Signed mean error (over- or under-counting bias)

**Event level** (when rep timestamps exist): precision, recall and F1, where a detection matches a ground-truth rep if it lies within `±0.3 × T_local`. Use one-to-one Hungarian matching.

**False alarms:** detected reps per minute inside `Null` segments (`auto` mode).

**Efficiency:** Stage-1 runtime per minute of signal.

**Breakdowns:** per workout type, per position, per subject.

### 4.2 Statistics

- Paired **Wilcoxon signed-rank test** on per-set absolute count errors: Stage 1 vs each baseline, with Holm correction.
- 95% bootstrap CIs (1000 resamples, resampling by subject) for MAE and OBO.

---

## 5. Repository layout

```
.
├── README.md
├── pyproject.toml              # deps: numpy, scipy, pandas, matplotlib, plotly, pyyaml, tqdm, pytest; extra `ml`: torch
├── configs/
│   ├── default.yaml            # all paths and hyperparameters; nothing hard-coded
│   ├── mmfit.yaml              # MM-Fit benchmark: Stage 1 v2, baselines, tuning grids (§11)
│   └── repnet.yaml             # IMU-RepNet, training and streaming benchmark (§12)
├── data/
│   ├── mm-fit/                 # MM-Fit sessions wXX/ (see REP_COUNTING.md)
│   ├── raw/                    # input CSV (git-ignored)
│   ├── annotations/            # reps.csv (human labels)
│   └── processed/              # cached sets and candidates (.parquet)
├── demo/
│   └── stream_viewer.template.html  # page for the recorded stream viewer (§12.8)
├── docs/
│   ├── ground_truth.md
│   └── figures/                # stage1_v2_flow.svg (Figure 1), stage1_v2_walkthrough.png (Figure 2)
├── src/repcount/
│   ├── data/                   # loading, grouping, set extraction, splits (LOSO), mmfit.py
│   ├── signal/                 # preprocess, segment, pca, period, peaks
│   ├── baselines/              # counters.py: B1 naive peaks, B2 spectral, B3 moving average, B4 reference
│   ├── eval/                   # metrics.py, matching.py, stats.py, alternation.py, methods.py
│   ├── repnet/                 # IMU-RepNet: model, labels, data, train, infer (§12)
│   ├── stream/                 # causal replay: simulator, adapters, gate, metrics (§12)
│   └── viz/                    # per-set plots: signal, candidates, GT
├── tools/
│   └── annotate.py
├── scripts/
│   ├── 01_inspect_data.py      # schema, group sizes, label distribution, fs sanity check
│   ├── 02_extract_candidates.py
│   ├── 03_run_benchmark.py
│   ├── 04_make_report.py
│   ├── mmfit_benchmark.py      # MM-Fit: tune, evaluate and report in one run (§11)
│   ├── train_repnet.py         # IMU-RepNet and its ablations, every seed (§12)
│   ├── streaming_benchmark.py  # every method under causal streaming replay (§12)
│   ├── streaming_followup.py   # extra tables from saved streaming results (§12)
│   ├── export_stream_viewer.py # records a hop-by-hop run and builds the stream viewer (§12.8)
│   └── plot_stage1_walkthrough.py  # Figure 2: Stage 1 v2 step by step on one set
├── tests/
└── results/                    # git-ignored; one subfolder per run, with config snapshot
```

## 6. CLI

```bash
python scripts/01_inspect_data.py      --config configs/default.yaml
python tools/annotate.py               --config configs/default.yaml --position wrist
python scripts/02_extract_candidates.py --config configs/default.yaml
python scripts/03_run_benchmark.py     --config configs/default.yaml --run <run_id>
python scripts/04_make_report.py       --run results/<run_id>
```

Each run writes `results/<run_id>/` containing: `config.yaml` (a snapshot), `per_set.csv` (one row per set × method with true count, predicted count and error), `summary.csv`, `stats.json`, `efficiency.json`, `report.md`, and `figures/`.

## 7. Report (`report.md`, generated)

The report must contain:
1. A main table: method × {MAE, RMSE, OBO, Exact, F1, FA/min, runtime}, separately for `oracle` and `auto`, wrist position.
2. Per-workout MAE heatmap (method × workout).
3. Ablations: no PCA (accelerometer magnitude only); with or without `C_1` in the PCA.
4. Significance results and CIs.
5. Failure analysis: the 10 worst sets, plotted, each with a one-line diagnosis (double peaks, alternating limbs, segmentation boundary, and so on).

## 8. Tests (pytest, must pass)

- Synthetic signals: a sinusoid with known N cycles plus noise and drift gives a Stage-1 count of exactly N, for periods from 0.5 s to 5 s.
- Period estimator error is under 5% on synthetic signals with ±10% tempo jitter.
- An unbiased-ACF unit test against a brute-force implementation.
- **No-leakage test:** the train, validation and test subject sets in every LOSO fold are disjoint.
- Event matching handles empty inputs and enforces one-to-one assignment.

## 9. Milestones (do in order; stop and report at each ✅ checkpoint)

1. **Data inspection.** Load the data, verify ordering and grouping, list workouts, positions and set counts, and plot a few sets. Check the `fs` assumption. Determine the ground-truth option from §1.3. ✅ Summarize the findings and the label plan before continuing.
2. **Stage 1 + B1/B2.** Implement, unit-test, and visualize candidates on sample sets. ✅ Report Stage-1 recall on annotated sets.
3. **Annotation** (if needed). Build the tool and produce or collect annotations. ✅ Report how many sets and reps were annotated.
4. **Full benchmark, statistics, efficiency measurements, and report generation.** ✅ Deliver `report.md`.

## 10. Rules for the implementer

- Every hyperparameter lives in `configs/default.yaml`. There are no magic numbers in the code.
- Never touch test-fold data for tuning, normalization statistics, or threshold selection.
- If an assumption in §1.2 turns out to be false, stop, document it, and propose a fix before continuing.
- Prefer clarity over cleverness. Add type hints and docstrings. Format with `ruff`.
- Mark any result based on a proxy reference (such as B2) or on partial annotation clearly in the report.
## 11. MM-Fit benchmark (labelled rep counts)

MM-Fit (`data/mm-fit/`, layout in `REP_COUNTING.md`) has a **labelled rep count per set**, so Stage 1 can be measured against real ground truth. The benchmark uses the labelled set boundaries (`oracle` segmentation).

- **Data.** Each smartwatch (`sw_l`, `sw_r`) is a separate single-device counter. Its accelerometer and gyroscope are resampled onto one uniform 100 Hz grid (`src/repcount/data/mmfit.py`; duplicated timestamps are averaged), preprocessed per session as in §2, and cut into sets by video frame.
- **Other-hand sets.** Bicep curls in MM-Fit are done with alternating arms, so a watch sees only the reps of its own arm, about half of the labelled count. They are listed in `other_hand_exercises` and reported apart from the overall numbers. A per-set check backs this up: the two wrists' rotation envelopes are anti-correlated in alternating sets (`src/repcount/eval/alternation.py`).
- **Methods.** B0 constant (median of the tuning sets), B1 naive peaks on |acc|, B2 spectral count, B3 moving-average mean crossings on |acc|, B4 the reference counter of `REP_COUNTING.md` §6 as published; Stage 1 v1 (`configs/default.yaml`), v1 with re-tuned parameters, and v2 (§2, Figure 1, `configs/mmfit.yaml`).
- **Protocol.** Standard MM-Fit splits by workout. Every tunable method is grid-searched on train + val, using same-hand sets of both watches, and then frozen. Results are reported on test (headline) and on the unseen-subject workouts.
- **Split names.** The names of the two held-out splits are the other way round here. By MM-Fit's own list of participants, the workouts called test (00, 05, 12, 13, 20) are by four people who are in neither train nor val, and those called unseen (09, 10, 11) are by two people who are also in train. No number changes, but the headline results on test are the cross-person ones.

```bash
python scripts/mmfit_benchmark.py --config configs/mmfit.yaml --workers 8
```

Writes `results/<run_id>/`: `config.yaml`, `tuning.csv` (every grid point on the tuning splits), `tuned_params.json`, `per_set.csv`, `summary.csv` (split × group × watch × method), `stats.json` (Wilcoxon vs S1 v2 with Holm correction, CIs bootstrapped over workouts, alternation evidence), `report.md` and `figures/`.

## 12. IMU-RepNet and the real-time streaming benchmark

IMU-RepNet applies RepNet (Dwibedi et al., CVPR 2020) to a wrist IMU: a 1D CNN, a temporal self-similarity matrix (TSM) as the only path to the predictor, and per-token periodicity and period heads. Every method in this repository, including Stage 1 and the baselines, was then measured under causal streaming replay. All numbers below come from `results/stream-v1/`.

### 12.1 Model (`src/repcount/repnet/model.py`)

| Stage | Design |
|---|---|
| Input | 6 channels (acc, gyr), block-averaged from 100 to 20 Hz. 12.8 s window (256 samples). Mean removed per window; acc and gyr each divided by their window std, with a floor so rest isn't amplified. |
| Encoder | 1D residual CNN with one stride-2 layer: 128 tokens at 10 Hz, embedding dim 64. |
| Self-similarity | Negative squared distance, row softmax with a learned temperature: a 128×128 TSM. |
| Predictor | 2D convolution over the TSM, then a 2-layer Transformer (d = 128). |
| Heads (per token) | Periodicity, and period over 32 log-spaced bins from 0.4 to 6.4 s. |
| Count | Σₜ periodicity(t) · E[1/T(t)] · Δt |

585,994 parameters. The loss is soft cross-entropy on the period, BCE on periodicity, and Huber on the window count. Differences from video RepNet: log-spaced period bins read out by expected value, training on left-padded windows (the state at the start of a stream), and pseudo-labels from Stage 1.

### 12.2 How it connects to Stage 1

- **Training labels.** MM-Fit has no per-rep timestamps. On sets where Stage 1 v2's count equals the label, rep density follows its peak intervals (86% of train sets, 88% of val sets); elsewhere pacing is uniform. Density is rescaled to integrate to exactly the labelled count. Pose-derived timestamps were tested and dropped: they matched the labelled count on 12–13% of sets.
- **IMU-RepNet + Stage 1 peaks.** The learned period replaces the ACF period in Stage 1's peak detector.
- **S1 v2 + self-similarity period.** A training-free option: `signal.period.method: tsm` builds the lag profile from a 6-channel self-similarity matrix. The default stays `acf`, and the per-set output of S1 v2 is unchanged by this code.

### 12.3 Training (`scripts/train_repnet.py`)

- **Data.** Train workouts only, both watches. Windows end anywhere in a set, are randomly left-padded, and include rest and set boundaries. Bicep curls, the only other-hand exercise, are masked from the loss, so they are an exercise the model never trained on.
- **Augmentation.** Time-warp 0.7–1.4× with labels scaled (so tempo can't be read from the exercise), full random 3D rotation applied to acc and gyr together, amplitude, noise. 30% of training windows are synthetic: reps between pseudo-events are looped and shuffled with inserted rest.
- **Runs.** IMU-RepNet, no-TSM ablation (CNN straight to the heads) and no-synthetic ablation, 3 seeds each: 9 runs, 40 epochs, 275–540 s per run on MPS (Apple M3).
- **Checkpoint and seed selection.** Validation only: final-count MAE plus running-count error at 25, 50 and 75% of the set. Final-count MAE alone was too noisy to choose by, because almost all val sets have 10 reps.

### 12.4 Streaming simulation (`src/repcount/stream/`, `scripts/streaming_benchmark.py`)

Samples arrive in 0.5 s hops and a method can read only samples already delivered; a test perturbs later samples and checks that earlier output doesn't change, for every method. Signal-processing methods re-run on the samples received so far, with no whole-session statistics or filtering. IMU-RepNet reads the trailing window, and each token averages all windows seen so far.

- **Protocol A, set-gated.** Each set streamed from its labelled start to its labelled end.
- **Protocol B, continuous.** Whole sessions with no boundaries. Signal-processing methods share an online ACF gate; IMU-RepNet uses its periodicity head with hysteresis. Each detected segment is credited to the labelled set it overlaps most. Reps in segments overlapping no set are false alarms.

Every tunable method was re-tuned on train + val under these streaming conditions, then frozen. The proposed variant was chosen on val: density sum (val MAE 0.112, seed 43) over + Stage 1 peaks (0.171). Test and unseen were evaluated once, and nothing changed afterwards.

### 12.5 Results

Test split, same-hand sets, both watches: 252 rows from 126 physical sets, 36 of those rows not labelled 10 reps. The CI resamples workouts. "Running" is the error at 50% of the set against uniform pacing, which is approximate.

| Method | A: MAE [95% CI] | A: Exact | A: MAE, reps ≠ 10 | A: running MAE | A: revisions per set | B: MAE | B: false reps per rest min |
|:--|:--|--:|--:|--:|--:|--:|--:|
| B0 constant (10) | 0.143 [0.06, 0.21] | 0.857 | 1.000 | 4.976 | 0.000 | 0.143 | 3.008 |
| B1 naive peaks | 2.393 [1.85, 2.84] | 0.325 | 3.278 | 1.313 | 0.667 | 3.187 | 0.769 |
| B2 spectral count | 0.778 [0.30, 1.23] | 0.813 | 0.778 | 0.444 | 0.929 | 2.444 | 2.007 |
| B3 moving average | 1.758 [1.25, 2.19] | 0.234 | 2.917 | 1.135 | 1.270 | 2.802 | 0.918 |
| B4 reference counter | 0.516 [0.32, 0.70] | 0.702 | 0.722 | 0.373 | 0.381 | 1.714 | 0.766 |
| S1 v1 | 1.706 [1.04, 2.21] | 0.488 | 1.944 | 1.187 | 4.730 | 2.643 | 1.564 |
| S1 v1 re-tuned | 1.480 [0.75, 1.98] | 0.659 | 1.750 | 1.194 | 3.980 | 2.476 | 1.564 |
| S1 v2 | 0.714 [0.26, 1.16] | 0.750 | 0.722 | 0.496 | 1.651 | 2.262 | 1.659 |
| S1 v2 + self-similarity period | 0.413 [0.23, 0.60] | 0.750 | 0.444 | 0.548 | 1.135 | 2.306 | 1.618 |
| 1D CNN, no self-similarity | 0.317 [0.16, 0.47] | 0.774 | 0.361 | 0.321 | 0.008 | not run | not run |
| IMU-RepNet, no synthetic data | 0.115 [0.05, 0.18] | 0.897 | 0.306 | 0.190 | 0.004 | not run | not run |
| **IMU-RepNet (density sum)** | **0.091 [0.02, 0.16]** | **0.921** | **0.139** | **0.187** | **0.004** | **0.317** | **0.462** |
| IMU-RepNet + Stage 1 peaks | 0.218 [0.12, 0.32] | 0.821 | 0.250 | 0.234 | 0.679 | 0.579 | 0.668 |

Reading the table:

- **The final count doesn't separate IMU-RepNet from "always 10".** On test, 0.091 against 0.143 is not significant (Holm-corrected Wilcoxon p = 0.17) and the CIs overlap. On unseen, all 162 sets have 10 reps, so B0 is perfect (0.000) and IMU-RepNet scores 0.031.
- **Where a constant can't win, IMU-RepNet is ahead.** On sets not labelled 10 reps its MAE is 0.139 against B0's 1.000, though those sets are only 9 or 11 reps. Its running count at mid-set is 0.187 against 4.976.
- **It beats the other counters.** IMU-RepNet is significantly better than 10 of the 12 comparators (p ≤ 4.7e-5 each). The two exceptions are B0 and the no-synthetic ablation.
- **Self-similarity matters.** Removing the TSM raises MAE from 0.091 to 0.317 (p = 8.0e-8). Across 3 seeds it is 0.118 ± 0.055 with the TSM and 0.237 ± 0.066 without.
- **Synthetic data shows no measurable benefit here.** 0.115 without it against 0.091 with it (p = 0.24). Across seeds, 0.151 ± 0.025 against 0.118 ± 0.055; on unseen, 0.000 against 0.031.
- **Push-up double counting is fixed.** Push-up MAE is 4.00 for S1 v2, 0.97 for S1 v2 with the training-free self-similarity period (lunges get worse, 0.13 to 0.80), and 0.27 for IMU-RepNet.
- **Running counts are stable.** IMU-RepNet revises downward 0.004 times per set against 1.651 for S1 v2.
- **Unseen exercise.** On 26 other-hand curl sets, measured against the watch's own-arm reps (labelled reps / 2, an assumption), IMU-RepNet's MAE is 0.115, S1 v2's is 0.038, and B0's is 4.885.
- **Continuous sessions.** IMU-RepNet: MAE 0.317 and 0.462 false reps per rest minute. S1 v2 on the ACF gate: 2.262 and 1.659. Most of this gap comes from the gate rather than the counter: the periodicity gate covers a median 98% of each set and the ACF gate 90%, and Stage 1 peak counting on the periodicity gate reaches 0.579. B0 scores 0.143 here, at the cost of the most false alarms, 3.008. On unseen: IMU-RepNet 0.216 and 0.213; S1 v2 1.852 and 0.993; B0 0.000 and 2.084.
- **Streaming cost for signal processing.** S1 v2 goes from 0.587 offline to 0.714 streaming, and S1 v1 from 1.194 to 1.706, because only buffered samples are available.
- **Compute.** IMU-RepNet takes 5.6 ms (p50) and 7.2 ms (p99) per hop on one CPU thread of an Apple M3, 1.4% of a 500 ms hop. These are not watch numbers.

Full tables, per-exercise results, delays and Protocol B on unseen are in `results/stream-v1/report.md`; the reps ≠ 10 slice and the rounding floor are in `followup.md`.

### 12.6 Limits

- Test-split errors were looked at while developing Stage 1, so that split is not perfectly pristine. All selection here used train and val only.
- 86% of test rows and 100% of unseen rows are labelled 10 reps, and the remainder are 9 or 11, so this benchmark can't show accuracy on a wide range of counts.
- Each physical set appears once per watch, so the Wilcoxon p-values, which treat rows as independent, are optimistic. The CIs resample workouts and are the more conservative guide.
- Running-count and delay truth assume uniform pacing. With integer counts, the lowest possible running MAE is 0.46 at 25% and 75% of the set, so values near 0.5 there are at the floor.
- Gate thresholds landed on grid edges (ACF gate: 4 of 4 settings; periodicity gate: 2 of 3), so a wider grid might narrow the Protocol B gap.
- The two ablations ran on Protocol A only.
- Stage 1 pseudo-events shaped most training labels; the labelled count fixes only the total.
- Not included: leave-one-exercise-out and cross-dataset (RecGym) tests.

### 12.7 Reproduce

```bash
pip install -e ".[ml]"
python scripts/train_repnet.py --config configs/repnet.yaml --run repnet-v1
python scripts/streaming_benchmark.py --config configs/repnet.yaml --run stream-v1 --train-run repnet-v1 --stage all --workers 6
python scripts/streaming_followup.py --run stream-v1
```

Writes `results/<train-run>/models/` (one checkpoint and record per variant × seed), and in `results/<run>/`: `selection.json`, `tuning.csv`, `per_set_protocol_a.csv`, `per_set_protocol_b.csv`, `per_seed.csv`, `per_hop_counts.csv.gz`, `false_alarms.csv`, `summary.csv`, `stats.json`, `compute.csv`, `report.md`, `followup.md` and `figures/`.

### 12.8 Stream viewer

`scripts/export_stream_viewer.py` runs IMU-RepNet hop by hop on one CPU thread over held-out sessions, using the frozen thresholds, and records each hop's periodicity, gate state, live count and run time. It also prints how many final per-set counts equal the benchmark's continuous-session results (60 of 60 for the default sessions). The page plays the recording back at real speed and never draws a result before its hop finished. The browser does not run the model.

```bash
python scripts/export_stream_viewer.py --run stream-v1 --sessions w00:sw_l,w09:sw_l
open results/stream-v1/stream_viewer.html
```
