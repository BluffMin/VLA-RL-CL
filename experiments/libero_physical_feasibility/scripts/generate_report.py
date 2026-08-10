#!/usr/bin/env python3
"""Generate the Phase A feasibility report from recorded outputs."""

import argparse
import csv
import json
from pathlib import Path


def load_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    summary = json.loads((output / "phase_a_summary.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    pairs = load_csv(output / "compiled_contact_pairs.csv")
    rows = summary["summary"]
    nominal = next(row for row in rows if row["friction_scale"] == 1.0)
    low = next(row for row in rows if row["friction_scale"] == 0.2)
    pair_count = sum(1 for row in pairs if float(row["friction_scale"]) == 1.0)

    def mark(value):
        return "PASS" if value else "FAIL"

    report = f"""# Physical Adaptation Feasibility

## Environment

- Phase: A only (CPU preflight)
- Device: CPU; `CUDA_VISIBLE_DEVICES` was empty
- Seed: {metadata['seed']}
- Git commit at execution: `{metadata['git_commit']}` (dirty={metadata['git_dirty']})
- LIBERO source commit: `8f1084e3132a39270c3a13ebe37270a43ece2a01`
- Python 3.8.13, MuJoCo through robosuite 1.4.0

## Task

- Benchmark: {metadata['benchmark']}, task {metadata['task_index']}
- Language: {metadata['task_language']}
- Fixed paired init state: {metadata['init_state_id']}

## Object

- Tested: `akita_black_bowl_1`
- Geometry: concave bowl with a rim; successful demonstrations use a one-sided rim grasp.
- Candidate concern: the rim provides mechanical trapping, so this is not a clean
  friction-dependent parallel-face pinch.
- Recommended next candidates: box-like `cream_cheese`, `butter`, or `milk` from
  LIBERO-Object. They require their own nominal checkpoint before policy evaluation.

## Controller

- `OSC_POSE`: six normalized end-effector pose deltas plus one binary-direction
  gripper command, action dimension 7.
- The gripper exposes open/close timing but no continuous gripping-force command.
  “Grip harder” is therefore not a valid adaptation mechanism.

## Contact Pair Implementation

- Left pad: `gripper0_finger1_pad_collision`
- Right pad: `gripper0_finger2_pad_collision`
- Target collision geoms: `akita_black_bowl_1_g1` through `g40`
- Explicit pairs at each condition: {pair_count} (2 pads × 40 collision geoms)
- Visual-only `g0` is deliberately excluded.
- `condim=3`; scale 1.0 preserves the nominal resolved friction, solref, and solimp.

MuJoCo predefined pairs specify contact properties directly and ignore individual
geom properties for that pair. Object-table contacts remain dynamically resolved.

## Actual MuJoCo Contact Friction

| Scale | Pad-object slide | Pad-object torsion* | Pad-object roll* | Object-table slide |
|---:|---:|---:|---:|---:|
"""
    for row in rows:
        scale = row["friction_scale"]
        report += f"| {scale:.1f} | {row['actual_gripper_slide']:.2f} | {0.3*scale:.3f} | {0.1*scale:.3f} | {row['actual_table_slide']:.2f} |\n"
    report += """

(*) Stored in the contact record, but `condim=3` means only sliding friction is
active in the solver. This preserves nominal LIBERO contact dimensionality.

## Scripted Slip Test

The deterministic controller settles the scene, approaches the demonstrated rim
grasp offset, closes, lifts 22 cm, and holds. It uses no learned policy.

| Scale | Max relative displacement | Max relative rotation | Final height gain |
|---:|---:|---:|---:|
"""
    for row in rows:
        report += f"| {row['friction_scale']:.1f} | {1000*row['max_relative_translation']:.1f} mm | {row['max_relative_rotation']:.3f} rad | {100*row['height_gain']:.1f} cm |\n"
    report += f"""

Nominal and low-friction grasps both remain stable. From μ=1.0 to μ=0.2, maximum
relative displacement changes by only {1000*(low['max_relative_translation']-nominal['max_relative_translation']):.1f} mm and final height gain by
{100*(low['height_gain']-nominal['height_gain']):.1f} cm. This does not meet the configured
5 mm / 0.1 rad / 5 cm sensitivity criterion.

![Scripted slip curves](scripted_slip_curves.png)

## Zero-shot Sweep

Not run. Phase A did not establish sliding-friction sensitivity, so GPU policy
evaluation is gated off as required.

If a replacement object passes Phase A, the planned two independent jobs are:

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/eval_friction.py --friction-scale 1.0 --seed 0 --num-rollouts 50
CUDA_VISIBLE_DEVICES=3 python scripts/eval_friction.py --friction-scale 0.6 --seed 0 --num-rollouts 50
```

`eval_friction.py` is intentionally not implemented or launched in Phase A.

## Specialist Data Generation

Not run; gated on a successful Phase A and zero-shot degradation.

## Specialist Performance

Not run.

## Cross-Evaluation

Not run.

## Domain-Randomized Policy

Not run.

## Open-loop / Phase Analysis

Not run.

## Statistical Uncertainty

No policy rollouts were performed in Phase A. Wilson confidence intervals become
applicable in the planned N=50 zero-shot phase.

## GO / NO-GO

**GO: NO for sliding friction on the black-bowl rim grasp.**

- [{mark(summary['contact_friction_changed'])}] contact friction actually changed
- [{mark(summary['object_table_unchanged'])}] object-table contact remained unchanged
- [{mark(summary['scripted_grasp_responds_to_friction'])}] scripted grasp responds to friction
- [NOT RUN] nominal policy degrades
- [NOT RUN] condition-adapted specialist succeeds
- [NOT RUN] cross-evaluation shows condition specificity
- [NOT RUN] specialist beats dynamics-agnostic policy

## Recommended Next Experiment

Do not run the GPU zero-shot sweep for this variable/object. Re-run CPU Phase A on
a box-like LIBERO-Object candidate (`cream_cheese`, `butter`, then `milk`) with a
parallel-face pinch. If no suitable existing nominal policy is available, first
establish that candidate’s nominal baseline. Only after a measurable nominal-to-low
friction slip/drop difference should GPU 2 and GPU 3 be used.
"""
    (output / "physical_feasibility_report.md").write_text(report)
    print(output / "physical_feasibility_report.md")


if __name__ == "__main__":
    main()
