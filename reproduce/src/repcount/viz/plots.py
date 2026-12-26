"""Figures for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_set_candidates(pc1: np.ndarray, fs: float, idx: np.ndarray, title: str, path: Path) -> None:
    """PC1 of a set with its Stage-1 candidate peaks."""
    t = np.arange(len(pc1)) / fs
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(t, pc1, lw=0.9, color="#4a5568")
    ax.scatter(idx / fs, pc1[idx], color="#2f855a", s=30, zorder=3, label="Stage-1 peaks")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("PC1")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame, title: str, path: Path, fmt: str = "{:.1f}") -> None:
    """Annotated heatmap of a method x workout table."""
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * table.shape[1], 0.8 + 0.45 * table.shape[0]))
    im = ax.imshow(table.to_numpy(float), cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    vmax = np.nanmax(table.to_numpy(float))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 * vmax else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
