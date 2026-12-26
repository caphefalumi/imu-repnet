"""Training data of IMU-RepNet: sessions at the input rate, window sampling and synthetic repetitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from repcount.data.mmfit import MMFitSet, load_labels, session_imu, session_sets
from repcount.repnet.labels import density_from_events
from repcount.signal.pipeline import run_stage1
from repcount.signal.preprocess import preprocess_recording


def block_average(x: np.ndarray, step: int) -> np.ndarray:
    """Average consecutive blocks of ``step`` rows; a trailing partial block is dropped."""
    n = len(x) // step
    return x[: n * step].reshape(n, step, *x.shape[1:]).mean(axis=1)


def normalize_window(w: np.ndarray, n_valid: int, floor: dict[str, float]) -> np.ndarray:
    """Center the valid (newest) part of a ``(W, 6)`` window and scale acc and gyr by their std.

    Uses only samples inside the window. Padded samples stay exactly zero.
    """
    out = np.zeros_like(w, dtype=np.float32)
    if n_valid <= 0:
        return out
    v = w[-n_valid:] - w[-n_valid:].mean(axis=0)
    v = np.concatenate([v[:, :3] / max(float(v[:, :3].std()), floor["acc"]),
                        v[:, 3:] / max(float(v[:, 3:].std()), floor["gyr"])], axis=1)
    out[-n_valid:] = v
    return out


@dataclass
class SetInfo:
    """One set on the input-rate grid; ``events`` are pseudo rep events (samples, session-relative) or ``None``."""

    session: int
    exercise: str
    reps: int
    start: int
    stop: int
    events: np.ndarray | None


@dataclass
class Session:
    x: np.ndarray            # (N, 6) at the input rate
    density: np.ndarray      # reps/s per sample, 0 outside sets
    ignore: np.ndarray       # samples excluded from the loss (other-hand sets)


def pseudo_events(pre: np.ndarray, s: MMFitSet, fs: float, signal_cfg: dict[str, Any]) -> np.ndarray | None:
    """Stage 1 peak indices of a set (relative to the set) when their number equals the labelled count."""
    idx = run_stage1(pre[s.start : s.stop], fs, {"signal": signal_cfg}).cand.idx
    return idx if len(idx) == s.reps else None


def build_sessions(wids: list[str], cfg: dict[str, Any]) -> tuple[list[Session], list[SetInfo]]:
    """Sessions (one per workout and watch) and their same-hand sets, at the input rate."""
    d, r = cfg["data"], cfg["repnet"]
    fs, root = d["fs"], Path(cfg["paths"]["root"])
    step = int(round(fs / r["input_fs"]))
    sessions: list[Session] = []
    infos: list[SetInfo] = []
    for wid in wids:
        labels = load_labels(root, wid)
        for device in d["devices"]:
            loaded = session_imu(root, wid, device, fs)
            if loaded is None:
                continue
            frame, x = loaded
            sets = session_sets(labels, frame, wid, int(d["min_set_seconds"] * fs))
            in_set = np.zeros(len(x), dtype=bool)
            for s in sets:
                in_set[s.start : s.stop] = True
            pre = preprocess_recording(x, np.zeros(len(x)), fs, {"signal": cfg["signal"]}, mask=in_set)
            xd = block_average(x, step)
            density = np.zeros(len(xd))
            ignore = np.zeros(len(xd), dtype=bool)
            for s in sets:
                a, b = s.start // step, min(s.stop // step, len(xd))
                if b <= a:
                    continue
                if s.exercise in d["other_hand_exercises"]:
                    ignore[a:b] = True
                    continue
                ev = pseudo_events(pre, s, fs, cfg["signal"])
                ev_d = None if ev is None else ev / step
                density[a:b] = density_from_events(b - a, r["input_fs"], s.reps, ev_d)
                infos.append(SetInfo(len(sessions), s.exercise, s.reps, a, b, None if ev_d is None else a + ev_d))
            sessions.append(Session(xd.astype(np.float32), density.astype(np.float32), ignore))
    return sessions, infos


def resample_to(x: np.ndarray, n: int) -> np.ndarray:
    """Linear resampling of the rows of ``x`` to ``n`` rows."""
    if len(x) == n:
        return x.copy()
    old = np.linspace(0.0, 1.0, len(x))
    new = np.linspace(0.0, 1.0, n)
    if x.ndim == 1:
        return np.interp(new, old, x)
    return np.column_stack([np.interp(new, old, x[:, i]) for i in range(x.shape[1])])


class WindowSampler:
    """Draws training windows with the labels of their tokens."""

    def __init__(self, sessions: list[Session], sets: list[SetInfo], cfg: dict[str, Any], synthetic_frac: float) -> None:
        self.sessions, self.sets, self.r = sessions, sets, cfg["repnet"]
        self.t = self.r["train"]
        self.fs = self.r["input_fs"]
        self.w = self.r["window_samples"]
        self.spt = self.r["samples_per_token"]
        self.synthetic_frac = synthetic_frac
        self.by_exercise: dict[str, list[SetInfo]] = {}
        for s in sets:
            self.by_exercise.setdefault(s.exercise, []).append(s)
        self.exercises = sorted(self.by_exercise)
        self.with_events = [s for s in sets if s.events is not None and len(s.events) >= 3]
        self.ev_by_exercise: dict[str, list[SetInfo]] = {}
        for s in self.with_events:
            self.ev_by_exercise.setdefault(s.exercise, []).append(s)
        self.ev_exercises = sorted(self.ev_by_exercise)

    def _pick_set(self, rng: np.random.Generator, groups: dict[str, list[SetInfo]], names: list[str]) -> SetInfo:
        g = groups[names[rng.integers(len(names))]]
        return g[rng.integers(len(g))]

    def _finalize(self, x: np.ndarray, density: np.ndarray, ignore: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """``(n, 6)`` samples (n <= W) to a left-padded, augmented, normalized window with token labels."""
        a = self.t["augment"]
        n = len(x)
        x = x.copy()
        if a["rotate"]:
            rot = Rotation.random(rng=rng).as_matrix()
            x = np.concatenate([x[:, :3] @ rot.T, x[:, 3:] @ rot.T], axis=1)
        x *= rng.uniform(*a["amplitude"])
        win = np.zeros((self.w, 6), dtype=np.float32)
        win[-n:] = x
        win = normalize_window(win, n, self.r["scale_floor"])
        win[-n:] += rng.normal(0.0, a["noise_std"], (n, 6)).astype(np.float32)

        def pad(v: np.ndarray, fill: float) -> np.ndarray:
            out = np.full(self.w, fill, dtype=np.float32)
            out[-n:] = v
            return out

        n_t = self.w // self.spt
        dens = pad(density, 0.0).reshape(n_t, self.spt).mean(axis=1)
        valid = pad(np.ones(n), 0.0).reshape(n_t, self.spt).min(axis=1) > 0
        ign = pad(ignore.astype(np.float32), 0.0).reshape(n_t, self.spt).max(axis=1) > 0
        return {"x": win.T, "density": dens, "mask": valid & ~ign}

    def _real(self, rng: np.random.Generator, rest: bool) -> dict[str, np.ndarray]:
        lo, hi = self.t["augment"]["time_warp"]
        r = float(rng.uniform(lo, hi))
        span = int(round(self.w * r))
        if rest:
            s = None
            ses = self.sessions[rng.integers(len(self.sessions))]
            end = int(rng.integers(min(span, len(ses.x) - 1), len(ses.x) + 1))
            first = 0
        else:
            s = self._pick_set(rng, self.by_exercise, self.exercises)
            ses = self.sessions[s.session]
            ctx, tail = int(self.t["min_context_s"] * self.fs), int(self.t["tail_s"] * self.fs)
            end = int(rng.integers(min(s.start + ctx, s.stop), min(s.stop + tail, len(ses.x)) + 1))
            first = 0
            if rng.random() < self.t["pad_prob"]:
                jit = int(self.t["pad_jitter_s"] * self.fs)
                first = max(s.start + int(rng.integers(-jit, jit + 1)), 0)
        a = max(end - span, first, 0)
        n = max(min(int(round((end - a) / r)), self.w) // self.spt * self.spt, self.spt)
        x = resample_to(ses.x[a:end], n)
        dens = resample_to(ses.density[a:end], n) * r
        ign = resample_to(ses.ignore[a:end].astype(np.float32), n) > 0.5
        return self._finalize(x.astype(np.float32), dens, ign, rng)

    def _synthetic(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """RepNet's trick on IMU: loop or shuffle the reps of a real set, with new tempo and rest around them."""
        sy = self.t["synthetic"]
        s = self._pick_set(rng, self.ev_by_exercise, self.ev_exercises)
        ses = self.sessions[s.session]
        e = np.round(s.events).astype(int)
        e = e[(e >= 0) & (e < len(ses.x))]
        segs = [(int(p), int(q)) for p, q in zip(e[:-1], e[1:]) if q - p >= 4]
        if not segs:
            return self._real(rng, rest=False)
        n_reps = int(rng.integers(sy["reps"][0], sy["reps"][1] + 1))
        tempo = float(rng.uniform(*sy["tempo"]))
        if rng.random() < sy["loop_one_prob"]:
            picks = [segs[rng.integers(len(segs))]] * n_reps
        else:
            picks = [segs[i] for i in rng.integers(len(segs), size=n_reps)]
        lo_t, hi_t = self.r["model"]["period_range_s"]
        parts, dens = [], []
        last = ses.x[picks[0][0]]
        for p, q in picks:
            rate = tempo * (1.0 + float(rng.uniform(-sy["jitter"], sy["jitter"])))
            n = int(np.clip(round((q - p) / rate), lo_t * self.fs, hi_t * self.fs))
            seg = resample_to(ses.x[p : q + 1], n + 1).astype(np.float32)
            seg = seg - np.linspace(0.0, 1.0, n + 1)[:, None] * (seg[-1] - seg[0])  # close the loop
            seg = seg + (last - seg[0])
            parts.append(seg[1:])
            last = seg[-1]
            dens.append(np.full(n, self.fs / n, dtype=np.float32))
        x, d = np.concatenate(parts), np.concatenate(dens)
        before = int(rng.uniform(*sy["rest_s"]) * self.fs)
        pre_a = max(s.start - before, 0)
        pre = ses.x[pre_a : s.start]
        if len(pre):
            pre = pre + (x[0] - pre[-1])
            x = np.concatenate([pre, x])
            d = np.concatenate([np.zeros(len(pre), np.float32), d])
        after = int(rng.uniform(*sy["rest_s"]) * self.fs)
        post = ses.x[s.stop : min(s.stop + after, len(ses.x))]
        if len(post):
            post = post + (x[-1] - post[0])
            x = np.concatenate([x, post])
            d = np.concatenate([d, np.zeros(len(post), np.float32)])
        ctx = int(self.t["min_context_s"] * self.fs)
        end = int(rng.integers(min(ctx, len(x)), len(x) + 1))
        a = max(end - self.w, 0)
        n = max((end - a) // self.spt * self.spt, self.spt)
        xw = resample_to(x[a:end], n).astype(np.float32)
        dw = resample_to(d[a:end], n)
        return self._finalize(xw, dw, np.zeros(n, dtype=bool), rng)

    def sample(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        u = rng.random()
        if u < self.synthetic_frac and self.with_events:
            return self._synthetic(rng)
        return self._real(rng, rest=u > 1.0 - self.t["rest_frac"])

    def batch(self, rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
        items = [self.sample(rng) for _ in range(size)]
        return {k: np.stack([it[k] for it in items]) for k in items[0]}
