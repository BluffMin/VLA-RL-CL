# Physical Adaptation Feasibility

## Environment

- Phase: A only (CPU preflight)
- Device: CPU; `CUDA_VISIBLE_DEVICES` was empty
- Seed: 0
- Git commit at execution: `07080606f5a0d75175acbfd26f67ac9898581ff4` (dirty=False)
- LIBERO source commit: `8f1084e3132a39270c3a13ebe37270a43ece2a01`
- Python 3.8.13, MuJoCo through robosuite 1.4.0

## Task

- Benchmark: LIBERO_SPATIAL, task 0
- Language: pick up the black bowl between the plate and the ramekin and place it on the plate
- Fixed paired init state: 0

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
- Explicit pairs at each condition: 80 (2 pads × 40 collision geoms)
- Visual-only `g0` is deliberately excluded.
- `condim=3`; scale 1.0 preserves the nominal resolved friction, solref, and solimp.

MuJoCo predefined pairs specify contact properties directly and ignore individual
geom properties for that pair. Object-table contacts remain dynamically resolved.

## Actual MuJoCo Contact Friction

| Scale | Pad-object slide | Pad-object torsion* | Pad-object roll* | Object-table slide |
|---:|---:|---:|---:|---:|
| 1.0 | 2.00 | 0.300 | 0.100 | 0.95 |
| 0.7 | 1.40 | 0.210 | 0.070 | 0.95 |
| 0.5 | 1.00 | 0.150 | 0.050 | 0.95 |
| 0.4 | 0.80 | 0.120 | 0.040 | 0.95 |
| 0.2 | 0.40 | 0.060 | 0.020 | 0.95 |


(*) Stored in the contact record, but `condim=3` means only sliding friction is
active in the solver. This preserves nominal LIBERO contact dimensionality.

## Scripted Slip Test

The deterministic controller settles the scene, approaches the demonstrated rim
grasp offset, closes, lifts 22 cm, and holds. It uses no learned policy.

| Scale | Max relative displacement | Max relative rotation | Final height gain |
|---:|---:|---:|---:|
| 1.0 | 20.3 mm | 0.248 rad | 14.2 cm |
| 0.7 | 17.9 mm | 0.246 rad | 14.5 cm |
| 0.5 | 20.5 mm | 0.246 rad | 14.2 cm |
| 0.4 | 21.0 mm | 0.246 rad | 14.1 cm |
| 0.2 | 23.1 mm | 0.255 rad | 13.9 cm |


Nominal and low-friction grasps both remain stable. From μ=1.0 to μ=0.2, maximum
relative displacement changes by only 2.8 mm and final height gain by
-0.3 cm. This does not meet the configured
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

- [PASS] contact friction actually changed
- [PASS] object-table contact remained unchanged
- [FAIL] scripted grasp responds to friction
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
