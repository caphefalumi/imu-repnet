"""Reference real-time rep counter on the exported IMU-RepNet ONNX model.

Self-contained (NumPy + onnxruntime, nothing from this repository) so it can be read as the
specification of a port. It reproduces ``repcount.repnet.infer.RepNetStreamer`` (density-sum count)
hop for hop. Run as a script to replay ``stream_vectors.json`` and compare:

    python deploy/reference_counter.py results/onnx/imu-repnet-v1
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort


class RepCounter:
    """Feed raw 100 Hz ``(M, 6)`` chunks [acc_x, acc_y, acc_z (m/s^2), gyr_x, gyr_y, gyr_z (rad/s)].

    Call :meth:`reset` at the start of every set. :meth:`update` returns the count to display.
    """

    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "imu_repnet.json").read_text())
        pre, post = meta["preprocessing"], meta["postprocessing"]
        self.step = int(pre["block_average"])            # 5 raw samples -> 1 input sample (100 -> 20 Hz)
        self.window = int(pre["window_samples"])         # 256 input samples = 12.8 s
        self.spt = int(pre["samples_per_token"])         # 2 input samples per token
        self.token_s = float(pre["token_seconds"])       # 0.1 s
        self.floor_acc = float(pre["scale_floor"]["acc"])
        self.floor_gyr = float(pre["scale_floor"]["gyr"])
        self.theta = float(post["theta"])
        self.offset = float(post["offset"])
        self.n_tokens = self.window // self.spt          # 128
        self.session = ort.InferenceSession(str(model_dir / meta["model"]["file"]),
                                            providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.pending = np.zeros((0, 6))                  # raw samples not yet forming a full block
        self.x_in = np.zeros((0, 6), dtype=np.float32)   # input-rate samples of this set
        self.last_end = 0                                # input samples covered by the last window
        self.sum_p = np.zeros(0)                         # per-token sums over windows
        self.sum_rate = np.zeros(0)
        self.n_seen = np.zeros(0, dtype=np.int64)
        self.count = 0

    # ---------------------------------------------------------------- steps
    def _block_average(self, raw: np.ndarray) -> np.ndarray:
        n = len(raw) // self.step
        return raw[: n * self.step].reshape(n, self.step, 6).mean(axis=1)

    def _window(self, end: int) -> np.ndarray:
        """``(1, 6, 256)`` model input: newest samples right-aligned, left zero padding, normalized."""
        a = max(end - self.window, 0)
        n = end - a
        v = self.x_in[a:end] - self.x_in[a:end].mean(axis=0)
        v[:, :3] /= max(float(v[:, :3].std()), self.floor_acc)   # one std over all 3 acc axes
        v[:, 3:] /= max(float(v[:, 3:].std()), self.floor_gyr)   # one std over all 3 gyro axes
        w = np.zeros((self.window, 6), dtype=np.float32)
        w[self.window - n :] = v
        return w.T[None]

    def _add(self, end_token: int, p: np.ndarray, rate: np.ndarray) -> None:
        """Accumulate one window whose last token is ``end_token - 1``; tokens before the set start are dropped."""
        if end_token > len(self.n_seen):
            grow = end_token - len(self.n_seen)
            self.sum_p = np.r_[self.sum_p, np.zeros(grow)]
            self.sum_rate = np.r_[self.sum_rate, np.zeros(grow)]
            self.n_seen = np.r_[self.n_seen, np.zeros(grow, dtype=np.int64)]
        first = end_token - len(p)
        skip = max(-first, 0)
        self.sum_p[first + skip : end_token] += p[skip:]
        self.sum_rate[first + skip : end_token] += rate[skip:]
        self.n_seen[first + skip : end_token] += 1

    def real_count(self) -> float:
        n = np.maximum(self.n_seen, 1)
        p, rate = self.sum_p / n, self.sum_rate / n
        return float(np.sum(np.where(p >= self.theta, p * rate, 0.0)) * self.token_s)

    # ---------------------------------------------------------------- public
    def update(self, chunk: np.ndarray) -> int:
        joined = np.concatenate([self.pending, np.asarray(chunk, dtype=np.float64)])
        n = len(joined) // self.step
        if n:
            self.x_in = np.concatenate([self.x_in, self._block_average(joined).astype(np.float32)])
        self.pending = joined[n * self.step :]
        end = len(self.x_in) - len(self.x_in) % self.spt
        if end > self.last_end:                          # at least one new token: run one window
            self.last_end = end
            p, rate, _ = self.session.run(None, {"imu_window": self._window(end)})
            self._add(end // self.spt, p[0].astype(np.float64), rate[0].astype(np.float64))
            self.count = int(math.floor(self.real_count() + self.offset))
        return self.count


def main() -> None:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/onnx/imu-repnet-v1")
    vec = json.loads((model_dir / "stream_vectors.json").read_text())
    counter = RepCounter(model_dir)
    got = [counter.update(np.asarray(c)) for c in vec["chunks"]]
    same = sum(a == b for a, b in zip(got, vec["counts"]))
    print(f"{vec['exercise']}: {same}/{len(got)} hops match; final {got[-1]} "
          f"(expected {vec['counts'][-1]}, labelled {vec['labelled_reps']})")
    sys.exit(0 if same == len(got) else 1)


if __name__ == "__main__":
    main()
