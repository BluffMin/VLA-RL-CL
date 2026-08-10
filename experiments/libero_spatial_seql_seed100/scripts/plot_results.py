#!/usr/bin/env python3
"""Create compact plots from an official LIBERO result.pt."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    result = torch.load(args.result, map_location="cpu")
    success = np.asarray(result["S_conf_mat"], dtype=float)
    immediate = np.diag(success)
    final = success[-1]
    tasks = np.arange(1, len(immediate) + 1)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.38
    ax.bar(tasks - width / 2, immediate, width, label="Immediately after learning")
    ax.bar(tasks + width / 2, final, width, label="After all 10 tasks")
    ax.axhline(immediate.mean(), color="C0", linestyle="--", alpha=0.7)
    ax.axhline(final.mean(), color="C1", linestyle="--", alpha=0.7)
    ax.set(xlabel="LIBERO-Spatial task", ylabel="Success rate", ylim=(0, 1.05), xticks=tasks)
    ax.set_title("Sequential BC-Transformer: immediate performance and forgetting")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(args.output_dir / "success_immediate_vs_final.png", dpi=180)
    plt.close(fig)

    masked = np.ma.masked_where(np.triu(np.ones_like(success), 1).astype(bool), success)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(masked, vmin=0, vmax=1, cmap="viridis")
    for learned in range(success.shape[0]):
        for evaluated in range(learned + 1):
            ax.text(evaluated, learned, f"{success[learned, evaluated]:.2f}",
                    ha="center", va="center", color="white" if success[learned, evaluated] < 0.55 else "black")
    ax.set(
        xlabel="Evaluated task",
        ylabel="Tasks learned so far",
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=tasks,
        yticklabels=tasks,
        title="LIBERO-Spatial success confusion matrix",
    )
    fig.colorbar(image, ax=ax, label="Success rate")
    fig.tight_layout()
    fig.savefig(args.output_dir / "success_confusion_matrix.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
