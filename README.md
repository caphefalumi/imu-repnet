# IMU-RepNet v1 bundle

Wrist-IMU repetition counter: the deployable ONNX model, its handouts, the trained checkpoint and
everything needed to reproduce them. Checkpoint `repnet-seed43`, selected on validation only.
Test-split final-count error (set-gated streaming): MAE 0.091 reps, 99.2 % within ±1. The test split is
four people who are not in the training or validation data.

## Contents

| Path | For | What |
|---|---|---|
| `handouts/IMU-RepNet ONNX integration handout.pdf` | Backend / app developers | Input/output contract, preprocessing, count logic, verification, HarmonyOS options |
| `handouts/Phân tích IMU-RepNet theo kỹ thuật Feynman.pdf` | ML / research readers (Vietnamese) | How the model works, gaps, Slow–Fast proposal |
| `handouts/repnet_model.md` + `figures/` | ML readers | Architecture reference with tensor shapes and parameter counts |
| `model/imu_repnet.onnx` | Deployment | The model: `[1, 6, 256]` float32 in; `periodicity`, `rate` `[1, 128]`, `period_probs` `[1, 128, 32]` out |
| `model/imu_repnet.json` | Deployment | Pre/post-processing constants (sample rates, floors, theta 0.0, offset 0.7, gate) and the ONNX SHA-256 |
| `model/test_vectors.json`, `model/stream_vectors.json` | Porting | Expected outputs per window, and expected counts per 0.5 s chunk of one real set |
| `model/reference_counter.py` | Porting | Reference counter (NumPy + onnxruntime only); the spec for a port |
| `model/checkpoint/repnet-seed43.pt` | ML | PyTorch weights of the exported model (+ its training record `.json`) |
| `reproduce/` | ML | Code, configs, all 9 checkpoints and the result files the pipeline reads. Start with `reproduce/REPRODUCE.md` |
| `MANIFEST.json` | Everyone | SHA-256 of every file; git commit the snapshot was taken from |

## Quick check

```bash
cd model
python3 -m pip install numpy onnxruntime
python3 reference_counter.py .          # expect: squats: 34/34 hops match; final 10
```

## Notes

- The MM-Fit dataset is not included (3.5 GB); reproducing needs it (see `reproduce/REPRODUCE.md`).
- Handout PDFs and architecture diagrams are included directly under `handouts/`.
