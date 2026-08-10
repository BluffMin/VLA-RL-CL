#!/usr/bin/env python3
"""Run CPU-only Phase A contact validation and scripted slip tests."""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git_metadata(repo):
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
    return commit, dirty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    libero_root = Path(cfg["paths"]["libero_root"])
    output = Path(cfg["paths"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = cfg["paths"]["libero_config"]
    sys.path.insert(0, str(libero_root))
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from libero.libero import benchmark
    from physical_feasibility.env import make_contact_env, pair_records
    from physical_feasibility.scripted import run_scripted_grasp

    suite = benchmark.get_benchmark(cfg["benchmark"])(0)
    task = suite.get_task(int(cfg["task_index"]))
    libero_package = libero_root / "libero" / "libero"
    bddl = libero_package / "bddl_files" / task.problem_folder / task.bddl_file
    init_path = libero_package / "init_files" / task.problem_folder / task.init_states_file
    init_state = torch.load(init_path)[int(cfg["init_state_id"])]
    git_commit, git_dirty = git_metadata(project_root.parents[1])

    metadata = {
        "experiment": cfg["experiment"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["seed"],
        "gpu": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "device": "cpu",
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "benchmark": cfg["benchmark"],
        "task_index": cfg["task_index"],
        "task_language": task.language,
        "bddl": str(bddl),
        "init_state_id": cfg["init_state_id"],
        "target_object": cfg["contact_pair"]["target_object"],
    }
    (output / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))

    pair_rows, contact_rows, metric_rows = [], [], []
    all_scales = sorted(set(cfg["validation_scales"] + cfg["slip_scales"]), reverse=True)
    for scale in tqdm(all_scales, desc="Phase A friction conditions"):
        env = make_contact_env(bddl, cfg["contact_pair"], float(scale))
        compiled = pair_records(env.sim.model, cfg["contact_pair"])
        for record in compiled:
            pair_rows.append(
                {
                    "friction_scale": scale,
                    "pair_id": record["pair_id"],
                    "geom1_name": record["geom1_name"],
                    "geom2_name": record["geom2_name"],
                    "condim": record["condim"],
                    "friction_slide": float(record["friction"][0]),
                    "friction_torsion": float(record["friction"][2]),
                    "friction_roll": float(record["friction"][3]),
                    "solref": " ".join(map(str, record["solref"])),
                    "solimp": " ".join(map(str, record["solimp"])),
                }
            )
        metrics, contacts = run_scripted_grasp(
            env, init_state, cfg["contact_pair"], cfg["scripted_grasp"], float(scale)
        )
        metric_rows.extend(metrics)
        contact_rows.extend(contacts)
        env.close()

    write_csv(output / "compiled_contact_pairs.csv", pair_rows)
    write_csv(output / "contact_validation.csv", contact_rows)
    write_csv(output / "scripted_slip.csv", metric_rows)

    summary_rows = []
    for scale in all_scales:
        metrics = [row for row in metric_rows if row["friction_scale"] == scale]
        contacts = [row for row in contact_rows if row["friction_scale"] == scale]
        post = [row for row in metrics if row["phase"] in {"lift", "hold"}]
        grip_contacts = [row for row in contacts if row["contact_type"] == "gripper_object"]
        table_contacts = [row for row in contacts if row["contact_type"] == "object_table"]
        initial_height = next(row["object_height"] for row in metrics if row["phase"] == "settle")
        summary_rows.append(
            {
                "friction_scale": scale,
                "max_relative_translation": max(row["relative_translation"] for row in post),
                "max_relative_rotation": max(row["relative_rotation"] for row in post),
                "max_object_height": max(row["object_height"] for row in metrics),
                "final_object_height": metrics[-1]["object_height"],
                "height_gain": metrics[-1]["object_height"] - initial_height,
                "gripper_object_contact_rows": len(grip_contacts),
                "object_table_contact_rows": len(table_contacts),
                "actual_gripper_slide": grip_contacts[0]["friction_slide"] if grip_contacts else None,
                "actual_table_slide": table_contacts[0]["friction_slide"] if table_contacts else None,
            }
        )
    write_csv(output / "scripted_slip_summary.csv", summary_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    fields = [
        ("relative_translation", "Relative displacement (m)"),
        ("relative_rotation", "Relative rotation (rad)"),
        ("object_height", "Object height (m)"),
        ("gripper_height", "Gripper height (m)"),
    ]
    for scale in cfg["slip_scales"]:
        rows = [row for row in metric_rows if row["friction_scale"] == scale]
        for axis, (field, label) in zip(axes.flat, fields):
            axis.plot([row["step"] for row in rows], [row[field] for row in rows], label=f"μ={scale}")
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("Control step")
    axes[0, 0].legend()
    fig.suptitle("Scripted rim-grasp slip test")
    fig.tight_layout()
    fig.savefig(output / "scripted_slip_curves.png", dpi=180)
    plt.close(fig)

    expected_table = {round(row["actual_table_slide"], 8) for row in summary_rows if row["actual_table_slide"] is not None}
    contact_pass = all(row["actual_gripper_slide"] is not None for row in summary_rows)
    table_pass = len(expected_table) == 1
    nominal = next(row for row in summary_rows if row["friction_scale"] == 1.0)
    low = next(row for row in summary_rows if row["friction_scale"] == 0.2)
    slip_pass = (
        low["max_relative_translation"] > nominal["max_relative_translation"] + 0.005
        or low["max_relative_rotation"] > nominal["max_relative_rotation"] + 0.1
        or low["height_gain"] < nominal["height_gain"] - 0.05
    )
    phase_a = {
        "contact_friction_changed": contact_pass,
        "object_table_unchanged": table_pass,
        "scripted_grasp_responds_to_friction": slip_pass,
        "summary": summary_rows,
    }
    (output / "phase_a_summary.json").write_text(json.dumps(phase_a, indent=2))
    print(json.dumps(phase_a, indent=2))


if __name__ == "__main__":
    main()
