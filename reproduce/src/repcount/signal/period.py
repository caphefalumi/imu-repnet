"""Period estimation with the unbiased autocorrelation, cross-checked against the FFT."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)


def unbiased_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased autocorrelation of a 1-D signal for lags ``0..max_lag``, normalized so acf[0] = 1."""
    return batch_unbiased_acf(x[None, :], max_lag)[0]


def batch_unbiased_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased, normalized autocorrelation of every row of ``(B, W)``, via the FFT."""
    b, w = x.shape
    max_lag = min(max_lag, w - 1)
    xc = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << int(np.ceil(np.log2(2 * w)))
    f = np.fft.rfft(xc, n=nfft, axis=1)
    r = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, : max_lag + 1]
    r = r / (w - np.arange(max_lag + 1))
    return r / np.maximum(r[:, :1], 1e-12)


def pick_period(
    acf: np.ndarray, fs: float, lag_range_s: tuple[float, float], dominance: float
) -> tuple[float, float]:
    """First dominant ACF peak in ``lag_range_s``: ``(period_s, strength)``, or ``(nan, 0)``.

    "Dominant" means its height is at least ``dominance`` times the highest peak in range.
    The lag is refined by parabolic interpolation.
    """
    lo = max(int(np.ceil(lag_range_s[0] * fs)), 1)
    hi = min(int(np.floor(lag_range_s[1] * fs)), len(acf) - 2)
    if hi < lo:
        return float("nan"), 0.0
    k = np.arange(lo, hi + 1)
    is_peak = (acf[k] > acf[k - 1]) & (acf[k] >= acf[k + 1]) & (acf[k] > 0)
    k = k[is_peak]
    if len(k) == 0:
        return float("nan"), 0.0
    best = k[np.argmax(acf[k] >= dominance * acf[k].max())]
    a, b, c = acf[best - 1], acf[best], acf[best + 1]
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    return float((best + np.clip(delta, -0.5, 0.5)) / fs), float(b)


def fft_period(x: np.ndarray, fs: float, lag_range_s: tuple[float, float], pad: int) -> float:
    """Period (s) of the strongest spectral peak with period inside ``lag_range_s``."""
    n = len(x)
    spec = np.abs(np.fft.rfft(x - x.mean(), n=n * pad))
    f = np.fft.rfftfreq(n * pad, 1 / fs)
    m = (f >= 1 / lag_range_s[1]) & (f <= 1 / lag_range_s[0])
    if not m.any():
        return float("nan")
    return float(1 / f[m][np.argmax(spec[m])])


def estimate_period(x: np.ndarray, fs: float, p: dict[str, Any]) -> tuple[float, float]:
    """Global period and ACF strength of a whole segment; falls back to the FFT if the ACF has no peak."""
    lags = tuple(p["lag_range_s"])
    acf = unbiased_acf(x, int(len(x) * p["max_lag_frac"]))
    t, strength = pick_period(acf, fs, lags, p["dominance_ratio"])
    if np.isnan(t):
        t = fft_period(x, fs, lags, p["fft_pad_factor"])
    return t, strength


def prefers_double_period(x: np.ndarray, t: float, fs: float, p: dict[str, Any], margin: float) -> bool:
    """True when the channels of ``(N, C)`` data repeat clearly better at ``2 t`` than at ``t``.

    Support at a lag is the variance-weighted mean over channels of the unbiased ACF there. When it
    is higher at ``2 t`` by more than ``margin``, ``t`` is a harmonic of the rep period: the dominant
    channel makes two similar movements per rep while other channels repeat only once.
    """
    k1, k2 = int(round(t * fs)), int(round(2 * t * fs))
    if 2 * t > p["lag_range_s"][1] or k2 > len(x) * p["max_lag_frac"] or k1 < 1:
        return False
    acf = batch_unbiased_acf(x.T, k2)
    w = x.var(axis=0)
    if w.sum() <= 0:
        return False
    return float(w @ acf[:, k2] - w @ acf[:, k1]) / float(w.sum()) > margin


def local_period(x: np.ndarray, fs: float, p: dict[str, Any]) -> tuple[np.ndarray, float, int]:
    """Per-sample local period (s), the segment's global ACF strength, and the number of
    windows where ACF and FFT disagreed by more than ``fft_disagree_factor``.
    """
    n = len(x)
    lags = tuple(p["lag_range_s"])
    t_global, strength = estimate_period(x, fs, p)
    win = int(max(p["window_s"], p["window_periods"] * t_global) * fs)
    hop = max(int(p["hop_s"] * fs), 1)
    if n <= win:
        return np.full(n, t_global), strength, 0

    starts = np.arange(0, n - win + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[starts]
    acfs = batch_unbiased_acf(frames, int(win * p["max_lag_frac"]))
    t_win = np.empty(len(starts))
    n_disagree = 0
    for i, acf in enumerate(acfs):
        t_acf, _ = pick_period(acf, fs, lags, p["dominance_ratio"])
        t_fft = fft_period(frames[i], fs, lags, p["fft_pad_factor"])
        if np.isnan(t_acf):
            t_win[i] = t_fft
            continue
        if max(t_acf, t_fft) / min(t_acf, t_fft) > p["fft_disagree_factor"]:
            n_disagree += 1
        t_win[i] = t_acf
    t_win = np.where(np.isnan(t_win), t_global, t_win)
    t_win = ndimage.median_filter(t_win, size=p["median_filter_windows"], mode="nearest")
    if n_disagree:
        log.debug("ACF/FFT disagreement in %d of %d windows", n_disagree, len(t_win))
    centers = starts + win / 2
    return np.interp(np.arange(n), centers, t_win), strength, n_disagree


def tsm_lag_profile(x: np.ndarray, embed: int, kernel_quantile: float) -> np.ndarray:
    """Self-similarity of ``(W, C)`` data as a function of lag: the mean of each matrix diagonal.

    Every time step is embedded as the ``embed`` samples that start there, over all channels, and
    two steps are compared with a Gaussian kernel whose bandwidth is a quantile of the squared
    distances. Unlike the ACF of one projection, a lag only scores high when the whole short-time
    shape of the motion recurs, so a rep whose two halves differ across channels is not matched at
    half its period. The profile is shifted to zero mean and scaled to 1 at lag 0, as an ACF is.
    """
    n = len(x) - embed + 1
    if n < 2:
        return np.zeros(1)
    e = np.lib.stride_tricks.sliding_window_view(x, embed, axis=0).reshape(n, -1)
    g = e @ e.T
    d = np.diagonal(g)
    d2 = np.maximum(d[:, None] + d[None, :] - 2 * g, 0.0)
    bw = max(float(np.quantile(d2, kernel_quantile)), 1e-12)
    sim = np.exp(-d2 / bw)
    prof = np.array([np.diagonal(sim, k).mean() for k in range(n // 2 + 1)])
    prof -= prof[1:].mean()
    return prof / max(prof[0], 1e-12)


def tsm_period(x: np.ndarray, fs: float, p: dict[str, Any]) -> tuple[float, float]:
    """Period and peak height from the self-similarity lag profile of ``(N, C)`` data at ``fs``."""
    t = p["tsm"]
    step = max(int(round(fs / t["fs"])), 1)
    n = len(x) // step
    if n < 3:
        return float("nan"), 0.0
    xd = x[: n * step].reshape(n, step, -1).mean(axis=1)
    prof = tsm_lag_profile(xd, max(int(t["embed_s"] * fs / step), 1), t["kernel_quantile"])
    return pick_period(prof, fs / step, tuple(p["lag_range_s"]), p["dominance_ratio"])


def local_period_tsm(x: np.ndarray, fs: float, p: dict[str, Any]) -> tuple[np.ndarray, float, int]:
    """Per-sample local period from sliding self-similarity lag profiles of ``(N, C)`` data.

    The same windows, hop and median filter as :func:`local_period`; windows without a peak use the
    global period. The last value is always 0, because no FFT cross-check runs here.
    """
    n = len(x)
    t_global, strength = tsm_period(x, fs, p)
    if not np.isfinite(t_global):
        return np.full(n, np.nan), strength, 0
    win = int(max(p["window_s"], p["window_periods"] * t_global) * fs)
    hop = max(int(p["hop_s"] * fs), 1)
    if n <= win:
        return np.full(n, t_global), strength, 0
    starts = np.arange(0, n - win + 1, hop)
    t_win = np.array([tsm_period(x[s : s + win], fs, p)[0] for s in starts])
    t_win = np.where(np.isnan(t_win), t_global, t_win)
    t_win = ndimage.median_filter(t_win, size=p["median_filter_windows"], mode="nearest")
    return np.interp(np.arange(n), starts + win / 2, t_win), strength, 0
