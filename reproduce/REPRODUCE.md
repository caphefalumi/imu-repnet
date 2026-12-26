# Reproducing IMU-RepNet v1

This folder is a snapshot of the repository (code, configs and the result files the later steps read).
Run every command from this folder. The MM-Fit dataset is not included (3.5 GB); see step 1.

## 0. Environment

Python ≥ 3.11. Tested with Python 3.12, PyTorch 2.13, onnxruntime on macOS (Apple M3).

```bash
python3 -m pip install -e ".[ml,export,dev]"
```

## 1. Data

Download the MM-Fit dataset (https://mmfit.github.io/) and place the sessions as `data/mm-fit/wXX/`,
e.g. `data/mm-fit/w00/w00_sw_l_acc.npy`, `w00_sw_l_gyr.npy`, `w00_labels.csv`.
The path is `paths.root` in `configs/mmfit.yaml`.

## 2. Pick a starting point

| Goal | Steps | Needs the data |
|---|---|---|
| Rebuild the ONNX export from the shipped checkpoint | 5, 6 | yes (test vectors are cut from validation workout w14) |
| Re-run the streaming benchmark on the shipped checkpoints | 4, 5, 6 | yes |
| Everything from scratch | 3, 4, 5, 6, 7 | yes |

All 9 trained checkpoints are already in `results/repnet-v1/models/`, so step 3 can be skipped.

## 3. Train (optional: checkpoints are included)

```bash
python3 scripts/train_repnet.py --run repnet-v1
```

Trains 3 variants (`repnet`, `no_tsm`, `no_synth`) × 3 seeds (42, 43, 44) on the MM-Fit train workouts,
selecting checkpoints on validation only. Measured on Apple M3 (MPS): about 530 s per `repnet` model,
290 s per `no_tsm` model. Writes `results/repnet-v1/models/<variant>-seed<seed>.{pt,json}` and
`train_summary.json`. Retrained weights will differ slightly from the shipped ones (GPU nondeterminism).

## 4. Streaming benchmark (selects seed, threshold and offset)

```bash
python3 scripts/streaming_benchmark.py --run stream-v1 --train-run repnet-v1
```

Tunes on train + val, then evaluates on test and unseen. Writes `results/stream-v1/` including
`selection.json` (shipped: best seed 43, theta 0.0, offset 0.7) and `report.md`. It also reads
`results/mmfit-stage1v2/per_set.csv` (included) for the offline-vs-streaming table. Not timed here.

## 5. Export to ONNX

```bash
PYTHONPATH=src python3 scripts/export_onnx.py
```

Reads `results/stream-v1/selection.json`, exports the selected checkpoint, checks ONNX against PyTorch
on 230 validation windows (fails above 1e-4), and writes `results/onnx/imu-repnet-v1/`.

## 6. Verify the deployable counter

```bash
python3 deploy/reference_counter.py results/onnx/imu-repnet-v1     # expect: 34/34 hops match; final 10
```

## 7. Figures and docs (optional)

```bash
PYTHONPATH=src python3 scripts/plot_repnet_walkthrough.py   # docs/figures/repnet_walkthrough.png
python3 -m pytest -q                                        # unit tests
```

`docs/repnet_model.md` explains the architecture; `docs/figures/repnet_architecture.svg` is drawn by hand.
