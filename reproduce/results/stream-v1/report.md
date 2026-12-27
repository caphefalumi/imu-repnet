# Real-time streaming benchmark: IMU-RepNet vs every counter

> Selection was made on the tuning workouts only and frozen before this evaluation. Held-out splits: test, unseen. Chosen as the proposed variant on validation: **IMU-RepNet (density sum)**.

> The names of the two held-out splits are the other way round. By MM-Fit's own list of participants, "test" (workouts 00, 05, 12, 13, 20) is four people who are in neither train nor val, and "unseen" (09, 10, 11) is two people who are also in train.

## How the streams were simulated

- Samples arrive in hops of 0.5 s and a method can only read samples already delivered.
- Signal-processing methods re-run on the samples received so far, with no whole-session statistics or filtering.
- IMU-RepNet reads the trailing 12.8 s window, and each token averages all windows seen so far.
- Every tunable method was re-tuned under these conditions.

## Protocol A: set-gated, final count (test, same-hand, both watches)

| method                                       |   n | MAE [95% CI]       |   RMSE |   MAPE % |   OBO |   Exact |   bias | p vs RepNet (Holm)   |
|:---------------------------------------------|----:|:-------------------|-------:|---------:|------:|--------:|-------:|:---------------------|
| B0 constant (train median)                   | 252 | 0.143 [0.06, 0.21] |  0.378 |    1.395 | 1     |   0.857 | -0.048 | 1.7e-01              |
| B1 naive peaks                               | 252 | 2.393 [1.85, 2.84] |  3.401 |   23.631 | 0.544 |   0.325 | -2.107 | 1.2e-28              |
| B2 spectral count                            | 252 | 0.778 [0.30, 1.23] |  2.658 |    7.693 | 0.929 |   0.813 |  0.468 | 1.4e-06              |
| B3 moving average                            | 252 | 1.758 [1.25, 2.19] |  3.027 |   17.329 | 0.802 |   0.234 | -0.885 | 1.7e-33              |
| B4 reference counter                         | 252 | 0.516 [0.32, 0.70] |  1.354 |    5.097 | 0.948 |   0.702 | -0.19  | 2.0e-11              |
| S1 v1                                        | 252 | 1.706 [1.04, 2.21] |  3.294 |   17.124 | 0.742 |   0.488 |  1.063 | 8.4e-21              |
| S1 v1 re-tuned                               | 252 | 1.480 [0.75, 1.98] |  3.317 |   14.855 | 0.794 |   0.659 |  0.829 | 2.6e-13              |
| S1 v2                                        | 252 | 0.714 [0.26, 1.16] |  2.243 |    7.057 | 0.925 |   0.75  |  0.429 | 1.8e-09              |
| S1 v2 + self-similarity period (no training) | 252 | 0.413 [0.23, 0.60] |  1.123 |    4.077 | 0.944 |   0.75  | -0.008 | 2.5e-09              |
| 1D-CNN, no self-similarity (ablation)        | 252 | 0.317 [0.16, 0.47] |  0.821 |    3.144 | 0.956 |   0.774 |  0.048 | 8.0e-08              |
| IMU-RepNet, no synthetic data (ablation)     | 252 | 0.115 [0.05, 0.18] |  0.383 |    1.111 | 0.992 |   0.897 | -0.099 | 2.4e-01              |
| IMU-RepNet (density sum)                     | 252 | 0.091 [0.02, 0.16] |  0.351 |    0.895 | 0.992 |   0.921 | -0.012 | —                    |
| IMU-RepNet + Stage 1 peaks                   | 252 | 0.218 [0.12, 0.32] |  0.594 |    2.166 | 0.976 |   0.821 | -0.044 | 4.7e-05              |

OBO: |error| ≤ 1. 95% CIs resample workouts. p: paired Wilcoxon on per-set |error| against IMU-RepNet (density sum), Holm-adjusted.

### Unseen split, same-hand, both watches

| method                                       |   n |   MAE |   RMSE |   MAPE % |   OBO |   Exact |   bias |
|:---------------------------------------------|----:|------:|-------:|---------:|------:|--------:|-------:|
| B0 constant (train median)                   | 162 | 0     |  0     |    0     | 1     |   1     |  0     |
| B1 naive peaks                               | 162 | 1.432 |  2.261 |   14.321 | 0.66  |   0.432 | -0.543 |
| B2 spectral count                            | 162 | 0.049 |  0.222 |    0.494 | 1     |   0.951 |  0.037 |
| B3 moving average                            | 162 | 1.691 |  3.313 |   16.914 | 0.827 |   0.42  | -1.074 |
| B4 reference counter                         | 162 | 0.086 |  0.294 |    0.864 | 1     |   0.914 |  0.037 |
| S1 v1                                        | 162 | 0.784 |  1.542 |    7.84  | 0.858 |   0.549 |  0.537 |
| S1 v1 re-tuned                               | 162 | 0.562 |  1.408 |    5.617 | 0.907 |   0.704 |  0.352 |
| S1 v2                                        | 162 | 0.086 |  0.294 |    0.864 | 1     |   0.914 | -0.025 |
| S1 v2 + self-similarity period (no training) | 162 | 0.21  |  0.754 |    2.099 | 0.975 |   0.87  | -0.111 |
| 1D-CNN, no self-similarity (ablation)        | 162 | 0.148 |  0.801 |    1.481 | 0.975 |   0.938 |  0.148 |
| IMU-RepNet, no synthetic data (ablation)     | 162 | 0     |  0     |    0     | 1     |   1     |  0     |
| IMU-RepNet (density sum)                     | 162 | 0.031 |  0.176 |    0.309 | 1     |   0.969 |  0.031 |
| IMU-RepNet + Stage 1 peaks                   | 162 | 0.086 |  0.294 |    0.864 | 1     |   0.914 | -0.037 |

## Protocol A: running count during the set (test, same-hand)

Error of the running count at a fraction of the set. **Approximate truth**: reps are assumed evenly paced within a set, because MM-Fit has no per-rep timestamps. The constant baseline can't win here.

| method                                       |   MAE at 25% |   OBO at 25% |   MAE at 50% |   OBO at 50% |   MAE at 75% |   OBO at 75% |   revisions per set |
|:---------------------------------------------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|--------------------:|
| B0 constant (train median)                   |        7.488 |        0     |        4.976 |        0     |        2.464 |        0     |               0     |
| B1 naive peaks                               |        0.851 |        0.671 |        1.313 |        0.595 |        1.944 |        0.512 |               0.667 |
| B2 spectral count                            |        0.732 |        0.873 |        0.444 |        0.94  |        0.905 |        0.921 |               0.929 |
| B3 moving average                            |        0.8   |        0.734 |        1.135 |        0.81  |        1.474 |        0.623 |               1.27  |
| B4 reference counter                         |        0.55  |        0.948 |        0.373 |        0.944 |        0.599 |        0.952 |               0.381 |
| S1 v1                                        |        0.95  |        0.71  |        1.187 |        0.726 |        1.581 |        0.631 |               4.73  |
| S1 v1 re-tuned                               |        0.962 |        0.718 |        1.194 |        0.73  |        1.452 |        0.738 |               3.98  |
| S1 v2                                        |        0.687 |        0.877 |        0.496 |        0.937 |        0.833 |        0.921 |               1.651 |
| S1 v2 + self-similarity period (no training) |        0.984 |        0.563 |        0.548 |        0.909 |        0.683 |        0.929 |               1.135 |
| 1D-CNN, no self-similarity (ablation)        |        0.526 |        0.972 |        0.321 |        0.968 |        0.613 |        0.925 |               0.008 |
| IMU-RepNet, no synthetic data (ablation)     |        0.518 |        0.98  |        0.19  |        0.988 |        0.504 |        0.98  |               0.004 |
| IMU-RepNet (density sum)                     |        0.538 |        0.956 |        0.187 |        0.992 |        0.5   |        0.984 |               0.004 |
| IMU-RepNet + Stage 1 peaks                   |        0.53  |        0.956 |        0.234 |        0.988 |        0.532 |        0.964 |               0.679 |

## Protocol A: rep-update delay (test, same-hand)

Time from the moment uniform pacing says a rep ended until the running count first reaches it. **Approximate truth**, as above. Negative values mean the count rose before that nominal moment, for example at a mid-rep peak.

| method                                       |   reps |   never reached % |   median delay s |   p90 delay s |
|:---------------------------------------------|-------:|------------------:|-----------------:|--------------:|
| B0 constant (train median)                   |   2532 |             0.948 |           -8.521 |        -2.016 |
| B1 naive peaks                               |   2532 |            22.275 |           -0.323 |         3.028 |
| B2 spectral count                            |   2532 |             0.79  |           -0.742 |        -0.086 |
| B3 moving average                            |   2532 |            12.204 |            0     |         1.065 |
| B4 reference counter                         |   2532 |             2.528 |           -0.548 |         0.237 |
| S1 v1                                        |   2532 |             1.303 |           -1.24  |         0.226 |
| S1 v1 re-tuned                               |   2532 |             1.303 |           -1.116 |         0.171 |
| S1 v2                                        |   2532 |             1.066 |           -0.787 |        -0.064 |
| S1 v2 + self-similarity period (no training) |   2532 |             1.461 |           -0.672 |         0.39  |
| 1D-CNN, no self-similarity (ablation)        |   2532 |             1.343 |           -0.526 |         0.187 |
| IMU-RepNet, no synthetic data (ablation)     |   2532 |             1.066 |           -0.656 |         0.019 |
| IMU-RepNet (density sum)                     |   2532 |             0.513 |           -0.68  |         0.018 |
| IMU-RepNet + Stage 1 peaks                   |   2532 |             1.027 |           -0.66  |         0.011 |

## Per exercise, streaming MAE (test, both watches)

| method                                       |   bicep_curls † |   dumbbell_rows |   dumbbell_shoulder_press |   jumping_jacks |   lateral_shoulder_raises |   lunges |   pushups |   situps |   squats |   tricep_extensions |
|:---------------------------------------------|----------------:|----------------:|--------------------------:|----------------:|--------------------------:|---------:|----------:|---------:|---------:|--------------------:|
| B0 constant (train median)                   |            0.23 |            0.13 |                      0.33 |            0.42 |                      0    |     0.13 |      0.07 |     0.13 |     0    |                0.13 |
| B1 naive peaks                               |            4.23 |            3.2  |                      0.96 |            5.5  |                      2.83 |     0.83 |      4    |     0.57 |     0.43 |                3.63 |
| B2 spectral count                            |            5.15 |            0    |                      0.42 |            0.25 |                      0.5  |     0    |      4.87 |     0.33 |     0.07 |                0.33 |
| B3 moving average                            |            3    |            0.73 |                      0.96 |            6.67 |                      0.75 |     0.13 |      2.93 |     1.23 |     1.97 |                1.07 |
| B4 reference counter                         |            5.12 |            0    |                      0.67 |            0.83 |                      0.42 |     0.03 |      1.73 |     0.47 |     0    |                0.57 |
| S1 v1                                        |            4.65 |            0.73 |                      4.5  |            0.5  |                      0.04 |     1.9  |      4.83 |     0.6  |     1.73 |                0.5  |
| S1 v1 re-tuned                               |            4.77 |            0.63 |                      4.17 |            0.38 |                      0    |     0.93 |      4.73 |     0.63 |     1.53 |                0.33 |
| S1 v2                                        |            5.12 |            0.03 |                      0.54 |            0.58 |                      0.08 |     0.13 |      4    |     0.63 |     0    |                0.23 |
| S1 v2 + self-similarity period (no training) |            5.12 |            0.03 |                      0.54 |            0.58 |                      0    |     0.8  |      0.97 |     0.53 |     0    |                0.23 |
| 1D-CNN, no self-similarity (ablation)        |            5.62 |            0    |                      0.21 |            0.42 |                      0    |     0.2  |      1.03 |     0.33 |     0.07 |                0.53 |
| IMU-RepNet, no synthetic data (ablation)     |            5.27 |            0    |                      0.04 |            0.38 |                      0    |     0    |      0.07 |     0.1  |     0.07 |                0.4  |
| IMU-RepNet (density sum)                     |            5    |            0    |                      0.12 |            0.17 |                      0    |     0    |      0.27 |     0.03 |     0.03 |                0.2  |
| IMU-RepNet + Stage 1 peaks                   |            5.12 |            0.03 |                      0.46 |            0.29 |                      0    |     0.03 |      0.47 |     0.47 |     0    |                0.23 |

![](figures/heatmap_streaming_mae.png)

## Other-hand sets (bicep curls)

A watch sees only its own arm. IMU-RepNet never trained on these sets.

| method                                       |   n |   MAE vs labelled reps |   MAE vs own-arm reps (reps/2) |
|:---------------------------------------------|----:|-----------------------:|-------------------------------:|
| B0 constant (train median)                   |  26 |                  0.231 |                          4.885 |
| B1 naive peaks                               |  26 |                  4.231 |                          1     |
| B2 spectral count                            |  26 |                  5.154 |                          0.038 |
| B3 moving average                            |  26 |                  3     |                          2.346 |
| B4 reference counter                         |  26 |                  5.115 |                          0.038 |
| S1 v1                                        |  26 |                  4.654 |                          0.462 |
| S1 v1 re-tuned                               |  26 |                  4.769 |                          0.346 |
| S1 v2                                        |  26 |                  5.115 |                          0.038 |
| S1 v2 + self-similarity period (no training) |  26 |                  5.115 |                          0.038 |
| 1D-CNN, no self-similarity (ablation)        |  26 |                  5.615 |                          0.5   |
| IMU-RepNet, no synthetic data (ablation)     |  26 |                  5.269 |                          0.192 |
| IMU-RepNet (density sum)                     |  26 |                  5     |                          0.115 |
| IMU-RepNet + Stage 1 peaks                   |  26 |                  5.115 |                          0.038 |

## Offline vs streaming, MAE (test, same-hand)

| method                     |   offline MAE |   streaming MAE |   change |
|:---------------------------|--------------:|----------------:|---------:|
| B0 constant (train median) |         0.143 |           0.143 |    0     |
| B1 naive peaks             |         2.393 |           2.393 |    0     |
| B2 spectral count          |         0.552 |           0.778 |    0.226 |
| B3 moving average          |         1.758 |           1.758 |    0     |
| B4 reference counter       |         0.516 |           0.516 |    0     |
| S1 v1                      |         1.194 |           1.706 |    0.512 |
| S1 v1 re-tuned             |         0.873 |           1.48  |    0.607 |
| S1 v2                      |         0.587 |           0.714 |    0.127 |

## IMU-RepNet across seeds (test, same-hand, final count)

| method                                   |   seeds | MAE mean ± SD   | OBO mean ± SD   | Exact mean ± SD   |
|:-----------------------------------------|--------:|:----------------|:----------------|:------------------|
| 1D-CNN, no self-similarity (ablation)    |       3 | 0.237 ± 0.066   | 0.968 ± 0.014   | 0.819 ± 0.036     |
| IMU-RepNet, no synthetic data (ablation) |       3 | 0.151 ± 0.025   | 0.983 ± 0.010   | 0.876 ± 0.022     |
| IMU-RepNet (density sum)                 |       3 | 0.118 ± 0.055   | 0.987 ± 0.005   | 0.902 ± 0.053     |
| IMU-RepNet + Stage 1 peaks               |       3 | 0.228 ± 0.013   | 0.979 ± 0.002   | 0.813 ± 0.006     |

## Protocol B: continuous sessions (test, same-hand, both watches)

Whole sessions streamed with no labelled boundaries. Counts belong to the labelled set each detected segment overlaps most. Rep counts outside every labelled set are false alarms.

| method                                       |   n |   MAE |   OBO |   Exact |   bias |   missed sets % |   false reps / rest min |   segment precision |   set recall |
|:---------------------------------------------|----:|------:|------:|--------:|-------:|----------------:|------------------------:|--------------------:|-------------:|
| B0 constant (train median)                   | 252 | 0.143 | 1     |   0.857 | -0.048 |               0 |                   3.008 |               0.736 |        0.964 |
| B1 naive peaks                               | 252 | 3.187 | 0.317 |   0.139 | -2.948 |               0 |                   0.769 |               0.736 |        0.964 |
| B2 spectral count                            | 252 | 2.444 | 0.464 |   0.171 |  0.357 |               0 |                   2.007 |               0.736 |        0.964 |
| B3 moving average                            | 252 | 2.802 | 0.444 |   0.187 | -2.19  |               0 |                   0.918 |               0.736 |        0.964 |
| B4 reference counter                         | 252 | 1.714 | 0.552 |   0.139 | -0.944 |               0 |                   0.766 |               0.736 |        0.964 |
| S1 v1                                        | 252 | 2.643 | 0.425 |   0.163 |  0.865 |               0 |                   1.564 |               0.736 |        0.964 |
| S1 v1 re-tuned                               | 252 | 2.476 | 0.456 |   0.171 |  0.46  |               0 |                   1.564 |               0.736 |        0.964 |
| S1 v2                                        | 252 | 2.262 | 0.46  |   0.171 |  0.143 |               0 |                   1.659 |               0.736 |        0.964 |
| S1 v2 + self-similarity period (no training) | 252 | 2.306 | 0.433 |   0.175 | -0.171 |               0 |                   1.618 |               0.736 |        0.964 |
| IMU-RepNet (density sum)                     | 252 | 0.317 | 0.944 |   0.758 | -0.135 |               0 |                   0.462 |               0.83  |        1     |
| IMU-RepNet + Stage 1 peaks                   | 252 | 0.579 | 0.913 |   0.619 |  0.23  |               0 |                   0.668 |               0.83  |        1     |

### Unseen split, same-hand, both watches

| method                                       |   n |   MAE |   OBO |   Exact |   bias |   missed sets % |   false reps / rest min |   segment precision |   set recall |
|:---------------------------------------------|----:|------:|------:|--------:|-------:|----------------:|------------------------:|--------------------:|-------------:|
| B0 constant (train median)                   | 162 | 0     | 1     |   1     |  0     |               0 |                   2.084 |               0.796 |        0.911 |
| B1 naive peaks                               | 162 | 2.414 | 0.327 |   0.16  | -1.29  |               0 |                   0.606 |               0.796 |        0.911 |
| B2 spectral count                            | 162 | 2.019 | 0.531 |   0.272 |  0.043 |               0 |                   1.376 |               0.796 |        0.911 |
| B3 moving average                            | 162 | 2.432 | 0.543 |   0.198 | -1.889 |               0 |                   0.669 |               0.796 |        0.911 |
| B4 reference counter                         | 162 | 1.42  | 0.617 |   0.278 | -0.691 |               0 |                   0.368 |               0.796 |        0.911 |
| S1 v1                                        | 162 | 2.154 | 0.481 |   0.179 | -0.031 |               0 |                   0.964 |               0.796 |        0.911 |
| S1 v1 re-tuned                               | 162 | 2.13  | 0.494 |   0.204 | -0.315 |               0 |                   0.93  |               0.796 |        0.911 |
| S1 v2                                        | 162 | 1.852 | 0.537 |   0.272 | -0.185 |               0 |                   0.993 |               0.796 |        0.911 |
| S1 v2 + self-similarity period (no training) | 162 | 1.963 | 0.525 |   0.253 | -0.259 |               0 |                   0.722 |               0.796 |        0.911 |
| IMU-RepNet (density sum)                     | 162 | 0.216 | 0.969 |   0.821 |  0.117 |               0 |                   0.213 |               0.9   |        1     |
| IMU-RepNet + Stage 1 peaks                   | 162 | 0.401 | 0.944 |   0.735 |  0.265 |               0 |                   0.271 |               0.9   |        1     |

## Compute per hop

One process, one CPU thread, Apple M3; 30 sets. A hop lasts 500 ms. These are not watch numbers.

| method                                       |   hops |   p50 ms |   p99 ms |   max ms |   p99 share of hop % |
|:---------------------------------------------|-------:|---------:|---------:|---------:|---------------------:|
| B1 naive peaks                               |   1202 |     0.27 |     0.35 |     0.7  |                 0.07 |
| B2 spectral count                            |   1202 |     0.86 |     1.65 |    29.82 |                 0.33 |
| B3 moving average                            |   1202 |     0.06 |     0.12 |     0.13 |                 0.02 |
| B4 reference counter                         |   1202 |     0.49 |     1.86 |     2.09 |                 0.37 |
| S1 v1                                        |   1202 |     2.1  |    12    |    26.19 |                 2.4  |
| S1 v1 re-tuned                               |   1202 |     2.08 |    10.89 |    16.4  |                 2.18 |
| S1 v2                                        |   1202 |     3.18 |    14.06 |    17.92 |                 2.81 |
| S1 v2 + self-similarity period (no training) |   1202 |     5.91 |    77.58 |   280.79 |                15.52 |
| IMU-RepNet (density sum)                     |   1202 |     5.6  |     7.17 |    18.82 |                 1.43 |
| IMU-RepNet + Stage 1 peaks                   |   1202 |     8.55 |    12.22 |    14    |                 2.44 |

## Selection (tuning workouts only)

```json
{
  "constant": 10,
  "proposed": "RepNet",
  "gate": {
    "on_thresh": 0.6,
    "min_rms": 0.3,
    "backfill_s": 4.0,
    "tail_s": 2.0,
    "objective": 3.330165488832437,
    "fa_per_min": 1.377308345975294
  },
  "repnet_gate": {
    "on_thresh": 0.8,
    "backfill_s": 4.0,
    "tail_s": 1.0,
    "objective": 0.45373533760836615,
    "fa_per_min": 0.1313669165557346
  },
  "hybrid": {
    "42": {
      "overrides": {
        "peaks.alpha": 0.7,
        "peaks.beta": 0.1
      },
      "val_MAE": 0.15789473684210525,
      "val_Exact": 0.868421052631579
    },
    "43": {
      "overrides": {
        "peaks.alpha": 0.7,
        "peaks.beta": 0.1
      },
      "val_MAE": 0.17105263157894737,
      "val_Exact": 0.8552631578947368
    },
    "44": {
      "overrides": {
        "peaks.alpha": 0.7,
        "peaks.beta": 0.1
      },
      "val_MAE": 0.17763157894736842,
      "val_Exact": 0.8618421052631579
    }
  },
  "repnet": {
    "repnet": {
      "seeds": {
        "42": {
          "val_MAE": 0.13157894736842105,
          "val_Exact": 0.881578947368421,
          "theta": 0.0,
          "offset": 0.6,
          "val_score": 0.44515444672089677
        },
        "43": {
          "val_MAE": 0.1118421052631579,
          "val_Exact": 0.9013157894736842,
          "theta": 0.0,
          "offset": 0.7,
          "val_score": 0.39527384663718723
        },
        "44": {
          "val_MAE": 0.19078947368421054,
          "val_Exact": 0.875,
          "theta": 0.0,
          "offset": 0.7,
          "val_score": 0.4904256953978914
        }
      },
      "best_seed": 43
    },
    "no_tsm": {
      "seeds": {
        "42": {
          "val_MAE": 0.17105263157894737,
          "val_Exact": 0.9013157894736842,
          "theta": 0.0,
          "offset": 0.5,
          "val_score": 0.46177032289885106
        },
        "43": {
          "val_MAE": 0.29605263157894735,
          "val_Exact": 0.868421052631579,
          "theta": 0.0,
          "offset": 0.6,
          "val_score": 0.6407715610189204
        },
        "44": {
          "val_MAE": 0.20394736842105263,
          "val_Exact": 0.8618421052631579,
          "theta": 0.0,
          "offset": 0.7,
          "val_score": 0.5636096721254262
        }
      },
      "best_seed": 42
    },
    "no_synth": {
      "seeds": {
        "42": {
          "val_MAE": 0.11842105263157894,
          "val_Exact": 0.9407894736842105,
          "theta": 0.0,
          "offset": 0.7,
          "val_score": 0.39708695438223285
        },
        "43": {
          "val_MAE": 0.09868421052631579,
          "val_Exact": 0.9276315789473685,
          "theta": 0.0,
          "offset": 0.6,
          "val_score": 0.3725398383595443
        },
        "44": {
          "val_MAE": 0.14473684210526316,
          "val_Exact": 0.8947368421052632,
          "theta": 0.0,
          "offset": 0.7,
          "val_score": 0.4291408779778669
        }
      },
      "best_seed": 43
    }
  }
}
```

## Limitations

- Test-split errors were looked at while developing Stage 1, so that split is not perfectly pristine; nothing here was chosen on it.
- 92% of same-hand sets have 10 reps, so final counts are weakly discriminative and B0 stays strong on them.
- Running-count and delay truth assume uniform pacing within a set.
- Stage 1 pseudo-events shaped the training labels on most train sets; labelled counts fix the total.
- Compute was measured on a laptop CPU.