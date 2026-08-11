# Phase A-3: Physical Controllability Audit

## 1. Motivation

Phase A found a black-bowl friction NO-GO due to rim trapping. Phase A-2 found 100% retention and negligible friction effects for cream cheese, butter, and milk. Phase A-3 asks: **Does LIBERO expose an action-dependent physical regime that can support meaningful online adaptation?**

## 2. Controller Architecture

- Carrier: `milk_1`, LIBERO-Object task 7. Phase A-2 showed side-contact ratio 1.0, edge-risk ratio 0.0, and reproducible lifts—the cleanest geometry of the three candidates.
- Action: OSC_POSE has six normalized delta-pose inputs plus one gripper input. Position output scale is ±0.05 m and orientation scale ±0.5 rad; `kp=150`, critical damping, no interpolation.
- Timing: 20 Hz actions, 0.002 s simulation timestep, 25 internal steps per action.
- `PandaGripper.format_action` discards magnitude via `sign(action)` and integrates two opposing normalized position targets by 0.01 per internal step. Thus the interface is binary-direction, not grip-force control.
- Each finger uses a MuJoCo position actuator (`kp=1000`), ctrl ranges [0,0.04] and [-0.04,0] m, force range ±20 N. Slide-joint ranges match ctrl ranges; damping=100, friction loss=1, armature=1.
- Contact forces use MuJoCo 3.2.3 `mj_contactForce`; contact-frame normal/tangential components are reported in N.
- Source references are recorded in `phase_a3_controller_audit.json`.

## 3. Gripper Command Authority

| Command | Success | Finger separation (mm) | Actuator force sum (N) | Normal contact force (N) | Saturation rate |
|---:|---:|---:|---:|---:|---:|
| -1.0 | 0.00 | 79.999 | 0.000 | 0.000 | 0.00 |
| 0.0 | 0.00 | 79.999 | 0.000 | 0.000 | 0.00 |
| 0.25 | 1.00 | 53.057 | 39.906 | 39.448 | 1.00 |
| 0.5 | 1.00 | 53.057 | 39.906 | 39.448 | 1.00 |
| 1.0 | 1.00 | 53.057 | 39.906 | 39.448 | 1.00 |

Positive-command ranges: separation 0.000000 mm, normal contact force 0.000000 N, actuator force 0.000000 N. **COMMAND AUTHORITY: FAIL** for grip strength. Direction changes open/close behavior, but positive magnitudes converge to the same target/contact regime.

![Gripper authority](figures/gripper_command_authority.png)

## 4. Contact / Saturation Diagnostics

Per-step qpos/qvel, target error, actuator control/force, limit proximity, contact distance, MuJoCo contact forces, object motion, and retention are in `phase_a3_contact_timeseries.csv` for representative seed 0. Persistent positive close commands drive the position targets to their closed endpoints; force limits and object contact determine the realized state. This is controller saturation of the action distinction, not continuous grasp-strength authority.

## 5. Friction × Grip Interaction

**SKIPPED.** The gripper input is binary-direction and positive magnitude is discarded, so weakest/default/strongest force strategies cannot be defined honestly. Friction was kept nominal during the fallback rather than extending it to 0.1 or 0.05.

## 6. Mass/Inertia Fallback

Mass and all principal inertias were scaled by the same multiplier, preserving COM and geometry under a uniform-density interpretation. Friction stayed nominal and floor friction stayed 0.95.

| Multiplier | Mass (kg) | Success | Lift (mm) | Relative translation (mm) | Max tracking error (mm) |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.031666 | 1.00 | 253.734 | 1.088 | 213.737 |
| 1.5 | 0.047499 | 1.00 | 253.606 | 1.031 | 213.764 |
| 2.0 | 0.063332 | 1.00 | 253.473 | 0.996 | 213.791 |
| 3.0 | 0.094998 | 1.00 | 253.199 | 0.982 | 213.845 |

![Mass sensitivity](figures/mass_sensitivity.png)

No multiplier through 3.0 met the preregistered sensitivity thresholds, so selected high mass is **none**.

## 7. Mass × Motion Interaction

**SKIPPED.** No mass-sensitive condition was found; motion recovery cannot be identified without baseline degradation.

## 8. Identifiability Check

- Same semantic task? **YES**
- Same object identity? **YES**
- Only one physical variable changed? **YES**
- Baseline action degraded? **NO**
- Alternative action recovered? **NO / NOT TESTABLE**
- Geometry confound absent? **YES** for the selected planar-side milk grasp diagnostic
- Action-dependent physical consequence demonstrated? **NO**

## 9. Negative Result Classification

**N1 + N2 + N4 (NO ACTION AUTHORITY + NO PHYSICAL SENSITIVITY + CONTROLLER SATURATION)**. The relevant grip-strength action is unavailable and its positive command magnitudes saturate to one contact regime; the controlled mass/inertia range produced no meaningful physical sensitivity.

## 10. Final Verdict

**NO-GO**

Validation:
- [PASS] gripper_sweep_expected_trials: `True`
- [PASS] mass_screening_expected_trials: `True`
- [PASS] paired_seed_completeness: `True`
- [PASS] initial_state_paired_equality: `True`
- [PASS] no_nan_or_inf: `True`
- [PASS] units_consistent: `True`
- [PASS] nominal_friction_actual: `True`
- [PASS] floor_friction_0_95: `True`
- [PASS] mass_and_inertia_scaled: `True`
- [PASS] summary_recomputed_from_raw: `True`
- [PASS] report_matches_summary: `True`
- [PASS] gpu_not_visible: `True`
- [PASS] policy_or_checkpoint_not_loaded: `True`

## 11. Implication for LIBERO

The tested LIBERO controller/physics configuration does not expose a suitable regime for the intended physical-adaptation experiment.

## 12. Recommended Next Step

Use a benchmark/controller that exposes commanded gripping force or torque, or a task whose permitted mass range challenges motion tracking without extreme physics. Validate degradation and scripted recovery before any GPU policy experiment. Do not continue lowering friction or increasing mass in this setup solely to manufacture failure.
