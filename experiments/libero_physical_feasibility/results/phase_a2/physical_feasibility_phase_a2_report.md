# Phase A-2 Physical Intervention Validation

## 1. Goal

Test whether changing only gripper-object friction causes a meaningful action-dependent consequence and, only after A1 passes, whether another feasible scripted action recovers performance. This was CPU-only: no learned policy, checkpoint, training, inference, or GPU was used.

## 2. Why Phase A-2 Was Needed

Phase A's black-bowl rim grasp changed gripper friction from 2.0 to 0.4 but produced only +2.80 mm translation, +0.0071 rad rotation, and -2.92 mm lift change. Rim trapping masked friction sensitivity.

## 3. Candidate Objects

- `cream_cheese`: LIBERO-Object task 1, “pick up the cream cheese and place it in the basket”; `pick_up_the_cream_cheese_and_place_it_in_the_basket.bddl`.
- `butter`: LIBERO-Object task 6, “pick up the butter and place it in the basket”; `pick_up_the_butter_and_place_it_in_the_basket.bddl`.
- `milk`: LIBERO-Object task 7, “pick up the milk and place it in the basket”; `pick_up_the_milk_and_place_it_in_the_basket.bddl`.

Identifiers and tasks were resolved from LIBERO benchmark mappings, BDDL, object definitions, and assets. Cream cheese and butter have one box collision geom; milk is a four-box compound carton.

## 4. Experimental Controls

- Each pair uses the same task, scene, exact serialized initial state, seed, and scripted action; only explicit pad-object pair friction changes.
- Init-state indices 0–4; multipliers 1.0, 0.7, 0.5, 0.4, 0.2.
- Object geom and object-table contact sliding friction remain 0.95.
- Lift success means final rise ≥50 mm and active gripper contact at the end.

## 5. Grasp Geometry Diagnostics

World/object-local contact positions and normals are in `phase_a2_contacts.csv`. For box AABBs, top/bottom 15% is edge-risk; middle 70% with |local normal z|<0.7 is lateral side contact. This approximation does not assign semantic faces to compound milk geometry.

| Candidate | Nominal side-contact ratio | Nominal edge-risk ratio |
|---|---:|---:|
| cream_cheese | 0.43 | 0.57 |
| butter | 0.43 | 0.57 |
| milk | 1.00 | 0.00 |

## 6. A1 Friction Sensitivity Results

Unchanged PASS thresholds: paired mean translation increase ≥5 mm, rotation increase ≥0.1 rad, lift decrease ≥50 mm, or success-rate decrease ≥0.4.

| Candidate | Nominal | Low | Translation delta | Rotation delta | Lift delta | Success delta | A1 verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| cream_cheese | 1.0 | 0.2 | 0.01 mm | -0.0002 rad | 0.24 mm | 0.00 | FAIL |
| butter | 1.0 | 0.2 | -0.03 mm | -0.0004 rad | 0.55 mm | 0.00 | FAIL |
| milk | 1.0 | 0.2 | 0.00 mm | 0.0001 rad | -0.00 mm | 0.00 | FAIL |

## 7. Selected Carrier Object

None. No candidate met A1 PASS, so the preregistered gate stopped the experiment.

## 8. A2 Action Recoverability Results

Not run because no candidate passed A1.

A2 verdict: **NOT RUN**.

## 9. Interpretation

“Friction changed,” “friction was behaviorally consequential,” and “the consequence was recoverable through action” are separate claims. Compiled/active contacts establish only the first; A1 and A2 establish the latter two.

## 10. Limitations

OSC_POSE provides Cartesian pose deltas and binary gripper closure, not continuous gripping force. Grasp references use median first-close offsets from 50 official demonstrations, but every evaluated trajectory is scripted. Five paired states are not a broad population.

## 11. Final GO / NO-GO

**PHASE A-2 FINAL VERDICT: NO-GO**

GO requires A1 PASS, A2 RECOVERY/STRONG RECOVERY, and no dominant hooking concern. GPU policy evaluation was not run regardless of verdict.
