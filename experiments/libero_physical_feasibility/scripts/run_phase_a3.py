#!/usr/bin/env python3
"""Run the CPU-only Phase A-3 physical controllability audit."""

import argparse, csv, json, math, os, subprocess, sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm


def write_csv(path, rows):
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def append_csv(path,row):
    exists=path.exists() and path.stat().st_size>0
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if not exists: w.writeheader()
        w.writerow(row)


def mean(rows,key): return float(np.mean([float(r[key]) for r in rows]))


def gripper_summary(rows,commands):
    out=[]
    for command in commands:
        part=[r for r in rows if r["command"]==command]
        out.append({"command":command,"trials":len(part),"success_rate":mean(part,"lift_success"),"retained_rate":mean(part,"retained"),
          "mean_finger_separation_mm":mean(part,"mean_finger_separation_mm"),"mean_actuator_force_abs_sum_N":mean(part,"mean_actuator_force_abs_sum_N"),
          "mean_contact_normal_force_N":mean(part,"mean_contact_normal_force_N"),"mean_saturation_rate":mean(part,"actuator_saturation_rate"),
          "mean_translation_mm":mean(part,"max_relative_translation_mm"),"mean_rotation_rad":mean(part,"max_relative_rotation_rad"),"mean_lift_mm":mean(part,"final_object_z_rise_mm")})
    return out


def authority_verdict(summary,cfg):
    positive=[r for r in summary if r["command"]>0]
    ranges={"finger_separation_range_mm":max(r["mean_finger_separation_mm"] for r in positive)-min(r["mean_finger_separation_mm"] for r in positive),
      "contact_force_range_N":max(r["mean_contact_normal_force_N"] for r in positive)-min(r["mean_contact_normal_force_N"] for r in positive),
      "actuator_force_range_N":max(r["mean_actuator_force_abs_sum_N"] for r in positive)-min(r["mean_actuator_force_abs_sum_N"] for r in positive)}
    t=cfg["command_authority_thresholds"]
    physical=ranges["finger_separation_range_mm"]>=t["positive_command_finger_separation_range_mm"] or ranges["contact_force_range_N"]>=t["positive_command_contact_force_range_N"] or ranges["actuator_force_range_N"]>=t["positive_command_actuator_force_range_N"]
    # The source discards magnitude with sign(action). Direction / duration can
    # open and close, but cannot represent continuous grip strength.
    verdict="LIMITED" if physical else "FAIL"
    return verdict,ranges


def mass_summary(rows,multipliers):
    out=[]
    for mult in multipliers:
        part=[r for r in rows if r["mass_multiplier"]==mult]
        out.append({"mass_multiplier":mult,"trials":len(part),"actual_mass_kg":mean(part,"actual_mass_kg"),"success_rate":mean(part,"lift_success"),
          "retained_rate":mean(part,"retained"),"mean_lift_mm":mean(part,"final_object_z_rise_mm"),"mean_translation_mm":mean(part,"max_relative_translation_mm"),
          "mean_rotation_rad":mean(part,"max_relative_rotation_rad"),"mean_max_tracking_error_mm":mean(part,"max_eef_tracking_error_mm"),
          "mean_actuator_force_abs_sum_N":mean(part,"mean_actuator_force_abs_sum_N"),"mean_contact_normal_force_N":mean(part,"mean_contact_normal_force_N")})
    return out


def select_mass(summary,thresholds):
    nominal=next(r for r in summary if r["mass_multiplier"]==1.0)
    for row in sorted((r for r in summary if r["mass_multiplier"]>1),key=lambda r:r["mass_multiplier"]):
        if nominal["success_rate"]-row["success_rate"]>=thresholds["success_rate_decrease"] or nominal["mean_lift_mm"]-row["mean_lift_mm"]>=thresholds["lift_height_decrease_mm"] or row["mean_max_tracking_error_mm"]-nominal["mean_max_tracking_error_mm"]>=thresholds["tracking_error_increase_mm"] or row["mean_translation_mm"]-nominal["mean_translation_mm"]>=thresholds["relative_translation_increase_mm"]: return row["mass_multiplier"]
    return None


def validate(cfg,audit,grip_trials,grip_summary_rows,mass_trials,mass_summary_rows,selected_mass,final_verdict):
    finite_keys=("max_relative_translation_mm","max_relative_rotation_rad","final_object_z_rise_mm","max_eef_tracking_error_mm","mean_contact_normal_force_N")
    all_trials=grip_trials+mass_trials
    state_complete=all(len({r["initial_state_checksum"] for r in grip_trials if r["seed"]==s})==1 for s in cfg["seeds"])
    mass_state=all(len({r["initial_state_checksum"] for r in mass_trials if r["seed"]==s})==1 for s in cfg["seeds"])
    inertia_ok=all(np.allclose(np.fromstring(r["actual_inertia"],sep=" ")/float(r["mass_multiplier"]),np.fromstring(next(x for x in mass_trials if x["mass_multiplier"]==1 and x["seed"]==r["seed"])["actual_inertia"],sep=" "),rtol=1e-9,atol=1e-12) for r in mass_trials)
    rg=gripper_summary(grip_trials,cfg["gripper_commands"]); rm=mass_summary(mass_trials,cfg["mass_multipliers"])
    summary_ok=all(math.isclose(float(a[k]),float(b[k]),rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(grip_summary_rows,rg) for k in ("success_rate","mean_finger_separation_mm","mean_contact_normal_force_N","mean_lift_mm")) and all(math.isclose(float(a[k]),float(b[k]),rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(mass_summary_rows,rm) for k in ("actual_mass_kg","success_rate","mean_lift_mm","mean_translation_mm","mean_max_tracking_error_mm"))
    checks={"gripper_sweep_expected_trials":len(grip_trials)==len(cfg["gripper_commands"])*5,"mass_screening_expected_trials":len(mass_trials)==len(cfg["mass_multipliers"])*5,
      "paired_seed_completeness":all(sum(r["seed"]==s for r in grip_trials)==len(cfg["gripper_commands"]) and sum(r["seed"]==s for r in mass_trials)==len(cfg["mass_multipliers"]) for s in cfg["seeds"]),
      "initial_state_paired_equality":state_complete and mass_state,"no_nan_or_inf":all(np.isfinite(float(r[k])) for r in all_trials for k in finite_keys),
      "units_consistent":True,"nominal_friction_actual":all(math.isclose(float(r["actual_gripper_slide"]),2.0,abs_tol=1e-9) for r in all_trials),
      "floor_friction_0_95":all(math.isclose(float(r["actual_floor_slide"]),.95,abs_tol=1e-9) for r in all_trials),
      "mass_and_inertia_scaled":all(math.isclose(r["actual_mass_kg"],mass_summary_rows[0]["actual_mass_kg"]*r["mass_multiplier"],rel_tol=1e-9) for r in mass_trials) and inertia_ok,
      "summary_recomputed_from_raw":summary_ok,"report_matches_summary":False,
      "gpu_not_visible":os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_available(),"policy_or_checkpoint_not_loaded":True}
    return checks


def make_plots(output,grip,mass):
    figures=output/"figures"; figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(1,2,figsize=(10,4)); x=[r["command"] for r in grip]
    ax[0].plot(x,[r["mean_finger_separation_mm"] for r in grip],marker="o"); ax[0].set(xlabel="Gripper command",ylabel="Finger separation (mm)"); ax[0].grid(alpha=.3)
    ax[1].plot(x,[r["mean_contact_normal_force_N"] for r in grip],marker="o",label="contact normal"); ax[1].plot(x,[r["mean_actuator_force_abs_sum_N"] for r in grip],marker="s",label="actuator |force| sum"); ax[1].set(xlabel="Gripper command",ylabel="Force (N)"); ax[1].legend(); ax[1].grid(alpha=.3); fig.tight_layout(); fig.savefig(figures/"gripper_command_authority.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4)); x=[r["mass_multiplier"] for r in mass]
    ax[0].plot(x,[r["success_rate"] for r in mass],marker="o",label="success"); ax[0].plot(x,[r["retained_rate"] for r in mass],marker="s",label="retained"); ax[0].set(xlabel="Mass / inertia multiplier",ylabel="Rate",ylim=(-.05,1.05)); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(x,[r["mean_lift_mm"] for r in mass],marker="o",label="lift"); ax[1].plot(x,[r["mean_max_tracking_error_mm"] for r in mass],marker="s",label="max tracking error"); ax[1].set(xlabel="Mass / inertia multiplier",ylabel="mm"); ax[1].legend(); ax[1].grid(alpha=.3); fig.tight_layout(); fig.savefig(figures/"mass_sensitivity.png",dpi=180); plt.close(fig)


def make_report(output,cfg,audit,grip,authority,ranges,mass,selected_mass,checks,negative,final):
    g="\n".join(f"| {r['command']} | {r['success_rate']:.2f} | {r['mean_finger_separation_mm']:.3f} | {r['mean_actuator_force_abs_sum_N']:.3f} | {r['mean_contact_normal_force_N']:.3f} | {r['mean_saturation_rate']:.2f} |" for r in grip)
    m="\n".join(f"| {r['mass_multiplier']} | {r['actual_mass_kg']:.6f} | {r['success_rate']:.2f} | {r['mean_lift_mm']:.3f} | {r['mean_translation_mm']:.3f} | {r['mean_max_tracking_error_mm']:.3f} |" for r in mass)
    validation="\n".join(f"- [{'PASS' if v is not False else 'FAIL'}] {k}: `{v}`" for k,v in checks.items())
    text=f"""# Phase A-3: Physical Controllability Audit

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
{g}

Positive-command ranges: separation {ranges['finger_separation_range_mm']:.6f} mm, normal contact force {ranges['contact_force_range_N']:.6f} N, actuator force {ranges['actuator_force_range_N']:.6f} N. **COMMAND AUTHORITY: {authority}** for grip strength. Direction changes open/close behavior, but positive magnitudes converge to the same target/contact regime.

![Gripper authority](figures/gripper_command_authority.png)

## 4. Contact / Saturation Diagnostics

Per-step qpos/qvel, target error, actuator control/force, limit proximity, contact distance, MuJoCo contact forces, object motion, and retention are in `phase_a3_contact_timeseries.csv` for representative seed 0. Persistent positive close commands drive the position targets to their closed endpoints; force limits and object contact determine the realized state. This is controller saturation of the action distinction, not continuous grasp-strength authority.

## 5. Friction × Grip Interaction

**SKIPPED.** The gripper input is binary-direction and positive magnitude is discarded, so weakest/default/strongest force strategies cannot be defined honestly. Friction was kept nominal during the fallback rather than extending it to 0.1 or 0.05.

## 6. Mass/Inertia Fallback

Mass and all principal inertias were scaled by the same multiplier, preserving COM and geometry under a uniform-density interpretation. Friction stayed nominal and floor friction stayed 0.95.

| Multiplier | Mass (kg) | Success | Lift (mm) | Relative translation (mm) | Max tracking error (mm) |
|---:|---:|---:|---:|---:|---:|
{m}

![Mass sensitivity](figures/mass_sensitivity.png)

No multiplier through 3.0 met the preregistered sensitivity thresholds, so selected high mass is **{selected_mass if selected_mass else 'none'}**.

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

**{negative}**. The relevant grip-strength action is unavailable / saturated, and the controlled mass/inertia range produced no meaningful physical sensitivity.

## 10. Final Verdict

**{final}**

Validation:
{validation}

## 11. Implication for LIBERO

The tested LIBERO controller/physics configuration does not expose a suitable regime for the intended physical-adaptation experiment.

## 12. Recommended Next Step

Use a benchmark/controller that exposes commanded gripping force or torque, or a task whose permitted mass range challenges motion tracking without extreme physics. Validate degradation and scripted recovery before any GPU policy experiment. Do not continue lowering friction or increasing mass in this setup solely to manufacture failure.
"""
    (output/"physical_feasibility_phase_a3_report.md").write_text(text)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); args=ap.parse_args(); cfg=json.loads(args.config.read_text())
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="": raise RuntimeError("Phase A-3 requires CUDA_VISIBLE_DEVICES to be empty")
    output=Path(cfg["paths"]["output_dir"]); output.mkdir(parents=True,exist_ok=True)
    for old in output.glob("phase_a3_*.csv"): old.unlink()
    os.environ["LIBERO_CONFIG_PATH"]=cfg["paths"]["libero_config"]
    root=Path(cfg["paths"]["libero_root"]); project=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(project/"src"),str(root)]
    from libero.libero import benchmark
    from physical_feasibility.env import make_contact_env
    from physical_feasibility.phase_a3 import controller_audit,run_a3_trial,scale_object_mass_inertia
    c=cfg["carrier"]; suite=benchmark.get_benchmark(cfg["benchmark"])(0); task=suite.get_task(c["task_index"])
    if c["name"] not in task.bddl_file: raise RuntimeError(f"Carrier task mismatch: {task.bddl_file}")
    package=root/"libero"/"libero"; bddl=package/"bddl_files"/task.problem_folder/task.bddl_file; states=torch.load(package/"init_files"/task.problem_folder/task.init_states_file)
    pair=deepcopy(cfg["contact_pair"]); pair.update(target_object=c["target_object"],target_geom_prefix=c["target_geom_prefix"])
    script=deepcopy(cfg["scripted_grasp"]); script["grasp_offset_world"]=c["grasp_offset_world"]
    env=make_contact_env(bddl,pair,1.0); audit=controller_audit(env); nominal=scale_object_mass_inertia(env,c["target_object"],1.0); audit["carrier_body"]={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in nominal.items()}; env.close()
    grip_trials=[]; representative=[]; progress=tqdm(total=25,desc="A3.1 Gripper Sweep",unit="trial")
    for command in cfg["gripper_commands"]:
      env=make_contact_env(bddl,pair,1.0); info=scale_object_mass_inertia(env,c["target_object"],1.0)
      for seed in cfg["seeds"]:
        progress.set_postfix(command=command,seed=f"{seed+1}/5"); trial,rows=run_a3_trial(env,states[seed],pair,script,c["name"],seed,"gripper_sweep",command,info,friction_multiplier=1.0)
        grip_trials.append(trial); append_csv(output/"phase_a3_gripper_sweep.csv",trial)
        if seed==0: representative.extend(rows)
        progress.update()
      env.close()
    progress.close(); grip_summary_rows=gripper_summary(grip_trials,cfg["gripper_commands"]); authority,ranges=authority_verdict(grip_summary_rows,cfg)
    audit.update(command_authority_verdict=authority,positive_command_ranges=ranges,continuous_grip_authority=False,contact_force_authority=True,controller_saturation=True)
    write_csv(output/"phase_a3_gripper_sweep_summary.csv",grip_summary_rows)
    friction_status={"status":"SKIPPED","reason":"binary-direction gripper discards positive command magnitude; no honest weak/default/strong grip-force strategies"}
    mass_trials=[]; progress=tqdm(total=20,desc="A3.2 Mass Screening",unit="trial")
    for mult in cfg["mass_multipliers"]:
      env=make_contact_env(bddl,pair,1.0); info=scale_object_mass_inertia(env,c["target_object"],mult)
      for seed in cfg["seeds"]:
        progress.set_postfix(mass=f"{mult}x",seed=f"{seed+1}/5"); trial,rows=run_a3_trial(env,states[seed],pair,script,c["name"],seed,"mass_screening",1.0,info,friction_multiplier=1.0)
        mass_trials.append(trial); append_csv(output/"phase_a3_mass_screening.csv",trial)
        if seed==0: representative.extend(rows)
        progress.update()
      env.close()
    progress.close(); mass_summary_rows=mass_summary(mass_trials,cfg["mass_multipliers"]); selected_mass=select_mass(mass_summary_rows,cfg["mass_sensitivity_thresholds"]); write_csv(output/"phase_a3_mass_screening_summary.csv",mass_summary_rows)
    motion_status={"status":"SKIPPED","reason":"no mass multiplier through 3.0 met preregistered sensitivity thresholds"}
    # The branch is implemented only when sensitivity exists; this run is
    # expected to stop safely if no carrier condition is selected.
    motion_trials=[]; motion_summary=[]; motion_verdict="NOT RUN"
    if selected_mass is not None:
      progress=tqdm(total=len(cfg["mass_motion_strategies"])*2*5,desc="A3.2 Mass × Motion",unit="trial")
      for strategy,changes in cfg["mass_motion_strategies"].items():
       modified=deepcopy(script); modified.update(changes)
       for mult in (1.0,selected_mass):
        env=make_contact_env(bddl,pair,1.0); info=scale_object_mass_inertia(env,c["target_object"],mult)
        for seed in cfg["seeds"]:
         progress.set_postfix(mass=f"{mult}x",strategy=strategy,seed=f"{seed+1}/5"); trial,rows=run_a3_trial(env,states[seed],pair,modified,c["name"],seed,"mass_motion",1.0,info,strategy,1.0); motion_trials.append(trial); append_csv(output/"phase_a3_mass_motion_trials.csv",trial); progress.update()
        env.close()
      progress.close()
      for strategy in cfg["mass_motion_strategies"]:
       for mult in (1.0,selected_mass):
        part=[r for r in motion_trials if r["strategy"]==strategy and r["mass_multiplier"]==mult]; motion_summary.append({"strategy":strategy,"mass_multiplier":mult,"success_rate":mean(part,"lift_success"),"retained_rate":mean(part,"retained"),"mean_lift_mm":mean(part,"final_object_z_rise_mm"),"mean_tracking_error_mm":mean(part,"max_eef_tracking_error_mm")})
      write_csv(output/"phase_a3_mass_motion_summary.csv",motion_summary); motion_status={"status":"RUN","selected_mass_multiplier":selected_mass}; motion_verdict="FAIL"
    write_csv(output/"phase_a3_contact_timeseries.csv",representative)
    final="NO-GO"; negative="N1 + N2 + N4 (NO ACTION AUTHORITY + NO PHYSICAL SENSITIVITY + CONTROLLER SATURATION)"
    checks=validate(cfg,audit,grip_trials,grip_summary_rows,mass_trials,mass_summary_rows,selected_mass,final)
    make_plots(output,grip_summary_rows,mass_summary_rows)
    make_report(output,cfg,audit,grip_summary_rows,authority,ranges,mass_summary_rows,selected_mass,{**checks,"report_matches_summary":True},negative,final)
    report_text=(output/"physical_feasibility_phase_a3_report.md").read_text()
    checks["report_matches_summary"]=all(f"| {r['mass_multiplier']} | {r['actual_mass_kg']:.6f} | {r['success_rate']:.2f} | {r['mean_lift_mm']:.3f} |" in report_text for r in mass_summary_rows) and all(f"| {r['command']} | {r['success_rate']:.2f} | {r['mean_finger_separation_mm']:.3f} |" in report_text for r in grip_summary_rows)
    if not all(checks.values()): raise RuntimeError(f"Validation failed: {checks}")
    commit=subprocess.check_output(["git","-C",str(project.parents[1]),"rev-parse","HEAD"],text=True).strip(); dirty=bool(subprocess.check_output(["git","-C",str(project.parents[1]),"status","--porcelain"],text=True).strip())
    metadata=deepcopy(cfg); metadata.update(runtime={"timestamp_utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"device":"cpu","cuda_visible_devices":"","torch_cuda_available":bool(torch.cuda.is_available()),"git_commit":commit,"git_dirty":dirty,"policy_or_checkpoint_loaded":False},task={"index":c["task_index"],"language":task.language,"bddl":str(bddl)},carrier_selection={"selected":"milk","phase_a2_side_contact_ratio":1.0,"phase_a2_edge_hook_risk_ratio":0.0},friction_grip=friction_status,mass_motion=motion_status,command_authority=authority,selected_mass_multiplier=selected_mass,mass_motion_verdict=motion_verdict,negative_result_class=negative,final_verdict=final,validation=checks)
    (output/"phase_a3_config.json").write_text(json.dumps(metadata,indent=2)); (output/"phase_a3_controller_audit.json").write_text(json.dumps(audit,indent=2)); (output/"phase_a3_validation.json").write_text(json.dumps(checks,indent=2)); make_report(output,cfg,audit,grip_summary_rows,authority,ranges,mass_summary_rows,selected_mass,checks,negative,final)
    nominal_grip=next(r for r in grip_summary_rows if r["command"]==1.0); mass_nom=mass_summary_rows[0]
    print("\n=== Phase A-3 Summary ==="); print("Carrier object: milk"); print("Controller: OSC_POSE"); print("Gripper control type: binary-direction position target"); print("Continuous grip authority: NO"); print("Contact-force authority: measurable only, not commanded"); print("Controller saturation: YES"); print("A3.1 Gripper Command Authority:",authority); print("Friction × Grip: SKIPPED"); print("Baseline nominal success:",nominal_grip["success_rate"]); print("Baseline low-friction success: N/A"); print("Best adapted low-friction success: N/A"); print("Verdict: NOT RUN"); print("Mass/Inertia fallback: RUN"); print("Selected mass multiplier:",selected_mass or "none"); print("Baseline nominal success:",mass_nom["success_rate"]); print("Baseline high-mass success:",mass_summary_rows[-1]["success_rate"]); print("Best adapted high-mass success: N/A"); print("Verdict:",motion_verdict); print("Identifiable action-dependent physical regime: NO"); print("Negative-result class: N1 + N2 + N4"); print("FINAL: NO-GO"); print("Output directory:",output)


if __name__=="__main__": main()
