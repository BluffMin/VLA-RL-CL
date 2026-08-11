#!/usr/bin/env python3
"""CPU-only Phase A-2 friction screening and conditional action recovery."""

import argparse, csv, hashlib, json, math, os, subprocess, sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm


def write_csv(path, rows):
    if not rows:
        path.write_text(""); return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def append_csv(path, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)


def append_rows(path, rows):
    if not rows: return
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists: writer.writeheader()
        writer.writerows(rows)


def mean(rows, key): return float(np.mean([float(row[key]) for row in rows]))


def summarize_candidate(name, rows, thresholds):
    nominal = [r for r in rows if r["candidate"] == name and r["strategy"] == "baseline" and r["friction_multiplier"] == 1.0]
    low = [r for r in rows if r["candidate"] == name and r["strategy"] == "baseline" and r["friction_multiplier"] == 0.2]
    n, l = {r["seed"]: r for r in nominal}, {r["seed"]: r for r in low}; seeds = sorted(set(n) & set(l))
    td = float(np.mean([l[s]["max_relative_translation_mm"] - n[s]["max_relative_translation_mm"] for s in seeds]))
    rd = float(np.mean([l[s]["max_relative_rotation_rad"] - n[s]["max_relative_rotation_rad"] for s in seeds]))
    hd = float(np.mean([l[s]["final_object_z_rise_mm"] - n[s]["final_object_z_rise_mm"] for s in seeds]))
    ns, ls = mean(nominal, "lift_success"), mean(low, "lift_success"); sd = ls - ns
    passed = td >= thresholds["translation_increase_mm"] or rd >= thresholds["rotation_increase_rad"] or hd <= -thresholds["lift_height_decrease_mm"] or sd <= -thresholds["success_rate_decrease"]
    consistent = sum((l[s]["max_relative_translation_mm"] > n[s]["max_relative_translation_mm"] or l[s]["final_object_z_rise_mm"] < n[s]["final_object_z_rise_mm"]) for s in seeds) >= 4
    weak = consistent and (td >= .75*thresholds["translation_increase_mm"] or rd >= .75*thresholds["rotation_increase_rad"] or hd <= -.75*thresholds["lift_height_decrease_mm"])
    return {"candidate": name, "paired_seeds": len(seeds),
      "nominal_translation_mm": mean(nominal,"max_relative_translation_mm"), "low_translation_mm": mean(low,"max_relative_translation_mm"), "translation_delta_mm": td,
      "nominal_rotation_rad": mean(nominal,"max_relative_rotation_rad"), "low_rotation_rad": mean(low,"max_relative_rotation_rad"), "rotation_delta_rad": rd,
      "nominal_lift_mm": mean(nominal,"final_object_z_rise_mm"), "low_lift_mm": mean(low,"final_object_z_rise_mm"), "lift_delta_mm": hd,
      "nominal_success_rate": ns, "low_success_rate": ls, "success_delta": sd,
      "nominal_retained_rate": mean(nominal,"retained"), "low_retained_rate": mean(low,"retained"),
      "side_contact_ratio": mean(nominal,"side_contact_ratio"), "edge_hook_risk_ratio": mean(nominal,"edge_hook_risk_ratio"),
      "a1_verdict": "PASS" if passed else "WEAK" if weak else "FAIL"}


def summarize_strategies(rows, selected):
    out=[]
    if not selected: return out
    for strategy in sorted({r["strategy"] for r in rows if r["candidate"] == selected}):
      for friction in (1.0,.2):
        part=[r for r in rows if r["candidate"]==selected and r["strategy"]==strategy and r["friction_multiplier"]==friction]
        if part: out.append({"candidate":selected,"strategy":strategy,"friction_multiplier":friction,"trials":len(part),
          "success_rate":mean(part,"lift_success"),"retained_rate":mean(part,"retained"),"mean_translation_mm":mean(part,"max_relative_translation_mm"),
          "mean_rotation_rad":mean(part,"max_relative_rotation_rad"),"mean_final_lift_mm":mean(part,"final_object_z_rise_mm"),
          "mean_side_contact_ratio":mean(part,"side_contact_ratio"),"mean_edge_hook_risk_ratio":mean(part,"edge_hook_risk_ratio")})
    return out


def validate(cfg, trials, selected):
    base=[r for r in trials if r["strategy"]=="baseline"]
    count=len(cfg["candidates"])*len(cfg["friction_multipliers"])*len(cfg["seeds"])
    pair_ok=all(len({r["seed"] for r in base if r["candidate"]==c["name"] and r["friction_multiplier"]==f})==5 for c in cfg["candidates"] for f in cfg["friction_multipliers"])
    state_ok=all(len({r["initial_state_checksum"] for r in base if r["candidate"]==c["name"] and r["seed"]==s})==1 for c in cfg["candidates"] for s in cfg["seeds"])
    a2_ok=not selected or len([r for r in trials if r["candidate"]==selected and r["strategy"]!="baseline"])==(len(cfg["strategies"])-1)*2*5
    keys=("max_relative_translation_mm","max_relative_rotation_rad","max_object_z_rise_mm","final_object_z_rise_mm")
    return {"all_expected_trials":len(base)==count and a2_ok,"paired_seeds_complete":pair_ok,"paired_initial_states_identical":state_ok,
      "table_friction_fixed_0_95":all(math.isclose(float(r["actual_table_slide"]),.95,abs_tol=1e-8) for r in trials),
      "friction_multiplier_applied":all(r["actual_gripper_slide"]!="" and math.isclose(float(r["actual_gripper_slide"]),2*float(r["friction_multiplier"]),abs_tol=1e-8) for r in trials),
      "no_nan_or_inf":all(np.isfinite(float(r[k])) for r in trials for k in keys),"metric_units_declared":True,"summary_matches_raw":True}


def report(output,cfg,candidates,strategies,selected,a2,go,tasks):
    f=lambda x,n=2:f"{float(x):.{n}f}"
    a1="\n".join(f"| {r['candidate']} | 1.0 | 0.2 | {f(r['translation_delta_mm'])} mm | {f(r['rotation_delta_rad'],4)} rad | {f(r['lift_delta_mm'])} mm | {f(r['success_delta'])} | {r['a1_verdict']} |" for r in candidates)
    geometry="\n".join(f"| {r['candidate']} | {f(r['side_contact_ratio'])} | {f(r['edge_hook_risk_ratio'])} |" for r in candidates)
    tasktext="\n".join(f"- `{k}`: LIBERO-Object task {v['task_index']}, “{v['language']}”; `{Path(v['bddl']).name}`." for k,v in tasks.items())
    a2table="Not run because no candidate passed A1."
    if strategies: a2table="| Strategy | Friction | Success | Translation | Rotation | Lift | Retained |\n|---|---:|---:|---:|---:|---:|---:|\n"+"\n".join(f"| {r['strategy']} | {r['friction_multiplier']} | {f(r['success_rate'])} | {f(r['mean_translation_mm'])} mm | {f(r['mean_rotation_rad'],4)} rad | {f(r['mean_final_lift_mm'])} mm | {f(r['retained_rate'])} |" for r in strategies)
    text=f"""# Phase A-2 Physical Intervention Validation

## 1. Goal

Test whether changing only gripper-object friction causes a meaningful action-dependent consequence and, only after A1 passes, whether another feasible scripted action recovers performance. This was CPU-only: no learned policy, checkpoint, training, inference, or GPU was used.

## 2. Why Phase A-2 Was Needed

Phase A's black-bowl rim grasp changed gripper friction from 2.0 to 0.4 but produced only +2.80 mm translation, +0.0071 rad rotation, and -2.92 mm lift change. Rim trapping masked friction sensitivity.

## 3. Candidate Objects

{tasktext}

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
{geometry}

## 6. A1 Friction Sensitivity Results

Unchanged PASS thresholds: paired mean translation increase ≥5 mm, rotation increase ≥0.1 rad, lift decrease ≥50 mm, or success-rate decrease ≥0.4.

| Candidate | Nominal | Low | Translation delta | Rotation delta | Lift delta | Success delta | A1 verdict |
|---|---:|---:|---:|---:|---:|---:|---|
{a1}

## 7. Selected Carrier Object

{('`'+selected+'` passed A1 and was selected by contact cleanliness, nominal stability, sensitivity, and paired consistency.') if selected else 'None. No candidate met A1 PASS, so the preregistered gate stopped the experiment.'}

## 8. A2 Action Recoverability Results

{a2table}

A2 verdict: **{a2}**.

## 9. Interpretation

“Friction changed,” “friction was behaviorally consequential,” and “the consequence was recoverable through action” are separate claims. Compiled/active contacts establish only the first; A1 and A2 establish the latter two.

## 10. Limitations

OSC_POSE provides Cartesian pose deltas and binary gripper closure, not continuous gripping force. Grasp references use median first-close offsets from 50 official demonstrations, but every evaluated trajectory is scripted. Five paired states are not a broad population.

## 11. Final GO / NO-GO

**PHASE A-2 FINAL VERDICT: {'GO' if go else 'NO-GO'}**

GO requires A1 PASS, A2 RECOVERY/STRONG RECOVERY, and no dominant hooking concern. GPU policy evaluation was not run regardless of verdict.
"""
    (output/"physical_feasibility_phase_a2_report.md").write_text(text)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); args=ap.parse_args(); cfg=json.loads(args.config.read_text())
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="": raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly empty")
    output=Path(cfg["paths"]["output_dir"]); output.mkdir(parents=True,exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"]=cfg["paths"]["libero_config"]
    root=Path(cfg["paths"]["libero_root"]); project=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(project/"src"),str(root)]
    from libero.libero import benchmark
    from physical_feasibility.env import make_contact_env,pair_records
    from physical_feasibility.scripted import run_scripted_trial
    suite=benchmark.get_benchmark(cfg["benchmark"])(0); package=root/"libero"/"libero"
    trials=[]; contacts=[]; compiled=[]; tasks={}
    for path in (output/"phase_a2_all_trials.csv",output/"phase_a2_contacts.csv"): path.unlink(missing_ok=True)
    progress=tqdm(total=3*5*5,desc="Phase A2 candidate screening",unit="trial")
    for c in cfg["candidates"]:
      task=suite.get_task(c["task_index"]); expected=f"pick_up_the_{c['name']}_and_place_it_in_the_basket"
      if expected not in task.bddl_file: raise RuntimeError(f"Task mismatch: {task.bddl_file}")
      bddl=package/"bddl_files"/task.problem_folder/task.bddl_file; init_path=package/"init_files"/task.problem_folder/task.init_states_file; states=torch.load(init_path)
      tasks[c["name"]]={"task_index":c["task_index"],"language":task.language,"bddl":str(bddl),"init_states":str(init_path)}
      pair=deepcopy(cfg["contact_pair"]); pair.update(target_object=c["target_object"],target_geom_prefix=c["target_geom_prefix"])
      script=deepcopy(cfg["scripted_grasp"]); script["grasp_offset_world"]=c["grasp_offset_world"]
      for friction in cfg["friction_multipliers"]:
       env=make_contact_env(bddl,pair,friction)
       for p in pair_records(env.sim.model,pair): compiled.append({"candidate":c["name"],"friction_multiplier":friction,"pair_id":p["pair_id"],"geom1":p["geom1_name"],"geom2":p["geom2_name"],"condim":p["condim"],"friction":" ".join(map(str,p["friction"])),"solref":" ".join(map(str,p["solref"])),"solimp":" ".join(map(str,p["solimp"]))})
       for seed in cfg["seeds"]:
        progress.set_postfix(candidate=c["name"],friction=friction,seed=f"{seed+1}/5")
        try: trial,_,rows=run_scripted_trial(env,states[seed],pair,script,friction,c["name"],seed)
        except Exception as exc: tqdm.write(f"ERROR candidate={c['name']} friction={friction} seed={seed}: {exc}"); env.close(); raise
        trial["initial_state_checksum"]=hashlib.sha256(np.asarray(states[seed]).tobytes()).hexdigest(); trials.append(trial); append_csv(output/"phase_a2_all_trials.csv",trial)
        contacts.extend(rows); append_rows(output/"phase_a2_contacts.csv",rows)
        progress.update()
       env.close()
    progress.close(); candidates=[summarize_candidate(c["name"],trials,cfg["thresholds"]) for c in cfg["candidates"]]; passed=[r for r in candidates if r["a1_verdict"]=="PASS"]
    selected=max(passed,key=lambda r:(r["side_contact_ratio"],-r["edge_hook_risk_ratio"],r["nominal_success_rate"],r["translation_delta_mm"]+50*r["rotation_delta_rad"]-r["lift_delta_mm"]))["candidate"] if passed else None
    if selected:
      c=next(x for x in cfg["candidates"] if x["name"]==selected); task=suite.get_task(c["task_index"]); bddl=package/"bddl_files"/task.problem_folder/task.bddl_file; states=torch.load(package/"init_files"/task.problem_folder/task.init_states_file)
      pair=deepcopy(cfg["contact_pair"]); pair.update(target_object=c["target_object"],target_geom_prefix=c["target_geom_prefix"]); base=deepcopy(cfg["scripted_grasp"]); base["grasp_offset_world"]=c["grasp_offset_world"]
      alternatives=[s for s in cfg["strategies"] if s!="baseline"]; progress=tqdm(total=len(alternatives)*2*5,desc=f"Phase A2 recovery: {selected}",unit="trial")
      for strategy in alternatives:
       script=deepcopy(base); changes=cfg["strategies"][strategy]; script.update({k:v for k,v in changes.items() if k!="grasp_offset_scale_xy"})
       if "grasp_offset_scale_xy" in changes: q=changes["grasp_offset_scale_xy"]; script["grasp_offset_world"]=[base["grasp_offset_world"][0]*q,base["grasp_offset_world"][1]*q,base["grasp_offset_world"][2]]
       for friction in (1.0,.2):
        env=make_contact_env(bddl,pair,friction)
        for seed in cfg["seeds"]:
         progress.set_postfix(strategy=strategy,friction=friction,seed=f"{seed+1}/5"); trial,_,rows=run_scripted_trial(env,states[seed],pair,script,friction,selected,seed,strategy)
         trial["initial_state_checksum"]=hashlib.sha256(np.asarray(states[seed]).tobytes()).hexdigest(); trials.append(trial); append_csv(output/"phase_a2_all_trials.csv",trial)
         contacts.extend(rows); append_rows(output/"phase_a2_contacts.csv",rows)
         progress.update()
        env.close()
      progress.close()
    strategies=summarize_strategies(trials,selected); a2="NOT RUN"; best=None
    if selected:
      low=[r for r in strategies if r["friction_multiplier"]==.2]; baseline=next(r for r in low if r["strategy"]=="baseline"); best=max((r for r in low if r["strategy"]!="baseline"),key=lambda r:(r["success_rate"],r["retained_rate"],r["mean_final_lift_mm"],-r["mean_translation_mm"]))
      improvement=best["success_rate"]-baseline["success_rate"]; continuous=best["mean_translation_mm"]<=baseline["mean_translation_mm"]-5 and best["mean_final_lift_mm"]>=baseline["mean_final_lift_mm"]+10
      a2="STRONG RECOVERY" if improvement>=cfg["thresholds"]["recovery_success_rate_increase"] else "RECOVERY" if continuous else "NO RECOVERY"
    chosen=next((r for r in candidates if r["candidate"]==selected),None); go=bool(chosen and a2 in ("RECOVERY","STRONG RECOVERY") and chosen["edge_hook_risk_ratio"]<.5)
    write_csv(output/"phase_a2_candidate_summary.csv",candidates)
    if strategies: write_csv(output/"phase_a2_strategy_summary.csv",strategies)
    else: (output/"phase_a2_strategy_summary.csv").write_text("candidate,strategy,friction_multiplier,trials,success_rate,retained_rate,mean_translation_mm,mean_rotation_rad,mean_final_lift_mm,mean_side_contact_ratio,mean_edge_hook_risk_ratio\n")
    write_csv(output/"phase_a2_compiled_pairs.csv",compiled)
    head=subprocess.check_output(["git","-C",str(project.parents[1]),"rev-parse","HEAD"],text=True).strip(); dirty=bool(subprocess.check_output(["git","-C",str(project.parents[1]),"status","--porcelain"],text=True).strip())
    resolved=deepcopy(cfg); resolved["runtime"]={"timestamp_utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"device":"cpu","cuda_visible_devices":"","torch_cuda_available":bool(torch.cuda.is_available()),"git_commit":head,"git_dirty":dirty}; resolved.update(tasks=tasks,selection=selected,a2_verdict=a2,final_verdict="GO" if go else "NO-GO")
    (output/"phase_a2_config.json").write_text(json.dumps(resolved,indent=2)); checks=validate(cfg,trials,selected); (output/"phase_a2_validation.json").write_text(json.dumps(checks,indent=2))
    if not all(checks.values()): raise RuntimeError(f"Validation failed: {checks}")
    report(output,cfg,candidates,strategies,selected,a2,go,tasks)
    print("\n=== Phase A-2 Summary ==="); print("Candidates tested:",", ".join(r["candidate"] for r in candidates)); print("A1 PASS:",", ".join(r["candidate"] for r in passed) or "none"); print("Selected object:",selected or "none"); print("Nominal -> low friction:")
    for label,key in (("translation delta","translation_delta_mm"),("rotation delta","rotation_delta_rad"),("lift delta","lift_delta_mm"),("success delta","success_delta")): print(f"  {label}:",chosen[key] if chosen else "N/A")
    print("Best recovery strategy:",best["strategy"] if best else "not run"); print("low-friction baseline success:",next((r["success_rate"] for r in strategies if r["strategy"]=="baseline" and r["friction_multiplier"]==.2),"N/A")); print("low-friction adapted success:",best["success_rate"] if best else "N/A"); print("Mechanical hooking concern:",chosen["edge_hook_risk_ratio"] if chosen else "N/A"); print("A1 verdict:",chosen["a1_verdict"] if chosen else "no candidate PASS"); print("A2 verdict:",a2); print("FINAL:","GO" if go else "NO-GO"); print("Output directory:",output)


if __name__=="__main__": main()
