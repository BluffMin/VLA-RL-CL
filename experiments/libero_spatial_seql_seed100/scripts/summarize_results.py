#!/usr/bin/env python3
"""Summarize an official LIBERO result.pt into CSV and JSON."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = torch.load(args.result, map_location="cpu")
    success = np.asarray(result["S_conf_mat"], dtype=float)
    loss = np.asarray(result["L_conf_mat"], dtype=float)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for learned_task in range(success.shape[0]):
        for evaluated_task in range(learned_task + 1):
            rows.append(
                {
                    "learned_task": learned_task + 1,
                    "evaluated_task": evaluated_task + 1,
                    "success_rate": success[learned_task, evaluated_task],
                    "loss": loss[learned_task, evaluated_task],
                }
            )
    with (args.output_dir / "task_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    diagonal = np.diag(success)
    final_seen = success[-1]
    summary = {
        "mean_immediate_success": float(diagonal.mean()),
        "final_average_success": float(final_seen.mean()),
        "per_task_immediate_success": diagonal.tolist(),
        "per_task_final_success": final_seen.tolist(),
        "success_confusion_matrix": success.tolist(),
        "loss_confusion_matrix": loss.tolist(),
    }
    with (args.output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
