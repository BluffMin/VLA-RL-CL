"""Controller observables and scripted trials for Phase A-3."""

import hashlib
import math
import numpy as np
import mujoco

from .scripted import controlled_ids, rotation_angle


def scale_object_mass_inertia(env, target_object, multiplier):
    """Scale mass and inertia consistently under uniform density scaling."""
    inner = env.env
    target = inner.objects_dict[target_object]
    body_id = inner.sim.model.body_name2id(target.root_body)
    model = inner.sim.model
    nominal_mass = float(model.body_mass[body_id])
    nominal_inertia = model.body_inertia[body_id].copy()
    model.body_mass[body_id] = nominal_mass * float(multiplier)
    model.body_inertia[body_id] = nominal_inertia * float(multiplier)
    inner.sim.forward()
    return {
        "body_name": target.root_body,
        "body_id": body_id,
        "mass_multiplier": float(multiplier),
        "nominal_mass_kg": nominal_mass,
        "actual_mass_kg": float(model.body_mass[body_id]),
        "nominal_inertia": nominal_inertia.copy(),
        "actual_inertia": model.body_inertia[body_id].copy(),
        "center_of_mass": model.body_ipos[body_id].copy(),
    }


def controller_audit(env):
    inner = env.env
    model = inner.sim.model
    robot = inner.robots[0]
    actuators = []
    for actuator_id in robot._ref_joint_gripper_actuator_indexes:
        actuators.append({
            "id": int(actuator_id), "name": model.actuator_id2name(actuator_id),
            "transmission_type": int(model.actuator_trntype[actuator_id]),
            "dynamics_type": int(model.actuator_dyntype[actuator_id]),
            "gain_type": int(model.actuator_gaintype[actuator_id]),
            "bias_type": int(model.actuator_biastype[actuator_id]),
            "ctrlrange": model.actuator_ctrlrange[actuator_id].tolist(),
            "forcerange_N": model.actuator_forcerange[actuator_id].tolist(),
            "gear": model.actuator_gear[actuator_id].tolist(),
            "gainprm": model.actuator_gainprm[actuator_id].tolist(),
            "biasprm": model.actuator_biasprm[actuator_id].tolist(),
        })
    joints = []
    for name, qidx, vidx in zip(robot.gripper_joints, robot._ref_gripper_joint_pos_indexes, robot._ref_gripper_joint_vel_indexes):
        joint_id = model.joint_name2id(name)
        joints.append({"name": name, "qpos_index": int(qidx), "qvel_index": int(vidx),
            "range_m": model.jnt_range[joint_id].tolist(), "damping": float(model.dof_damping[vidx]),
            "frictionloss": float(model.dof_frictionloss[vidx]), "armature": float(model.dof_armature[vidx])})
    controller = robot.controller
    return {
        "robot": type(robot).__name__, "gripper": type(robot.gripper).__name__,
        "gripper_action_dimension": int(robot.gripper.dof), "gripper_speed_per_internal_step": float(robot.gripper.speed),
        "gripper_format": "sign(action) integrated into two normalized position targets; magnitude is discarded",
        "gripper_control_type": "binary-direction position target",
        "action_range": [-1.0, 1.0], "controller": type(controller).__name__,
        "controller_type": "OSC_POSE", "controller_kp": controller.kp.tolist(), "controller_kd": controller.kd.tolist(),
        "input_min": controller.input_min.tolist(), "input_max": controller.input_max.tolist(),
        "output_min": controller.output_min.tolist(), "output_max": controller.output_max.tolist(),
        "interpolation": None, "control_frequency_Hz": int(inner.control_freq),
        "simulation_timestep_s": float(inner.model_timestep), "control_timestep_s": float(inner.control_timestep),
        "internal_steps_per_action": int(inner.control_timestep / inner.model_timestep),
        "actuators": actuators, "joints": joints,
        "contact_force_api": "mujoco.mj_contactForce (MuJoCo contact-frame wrench, force in N)",
        "source_references": [
            "robosuite/models/grippers/panda_gripper.py:PandaGripper.format_action",
            "robosuite/robots/manipulator.py:Manipulator.grip_action",
            "robosuite/models/assets/grippers/panda_gripper.xml",
            "robosuite/controllers/config/osc_pose.json",
            "libero/libero/envs/env_wrapper.py:ControlEnv",
        ],
    }


def run_a3_trial(env, init_state, pair_cfg, script_cfg, candidate, seed, experiment, command=1.0, mass_info=None, strategy="baseline", friction_multiplier=1.0):
    env.reset(); env.set_init_state(init_state)
    inner, sim = env.env, env.env.sim
    model, data, robot = sim.model, sim.data, inner.robots[0]
    target = inner.objects_dict[pair_cfg["target_object"]]
    body_id = model.body_name2id(target.root_body)
    pads, object_ids, support_id = controlled_ids(model, pair_cfg)
    qidx = np.asarray(robot._ref_gripper_joint_pos_indexes, dtype=int)
    vidx = np.asarray(robot._ref_gripper_joint_vel_indexes, dtype=int)
    actuator_ids = np.asarray(robot._ref_joint_gripper_actuator_indexes, dtype=int)
    initial_object = data.body_xpos[body_id].copy(); initial_qpos = data.qpos.copy(); initial_qvel = data.qvel.copy()
    initial_checksum = hashlib.sha256(np.asarray(init_state).tobytes()).hexdigest()
    rows=[]; step=0; grasp_ref=None; first_contact=None; last_contact=None; target_position=inner._eef_xpos.copy()

    def record(phase):
        nonlocal grasp_ref, first_contact, last_contact
        obj_p=data.body_xpos[body_id].copy(); obj_r=data.body_xmat[body_id].reshape(3,3).copy()
        eef_p=inner._eef_xpos.copy(); eef_r=inner._eef_xmat.copy(); rel_p=eef_r.T@(obj_p-eef_p); rel_r=eef_r.T@obj_r
        if grasp_ref is None and phase=="lift": grasp_ref=(rel_p.copy(),rel_r.copy())
        rel_t=0.0 if grasp_ref is None else float(np.linalg.norm(rel_p-grasp_ref[0])); rel_a=0.0 if grasp_ref is None else rotation_angle(grasp_ref[1].T@rel_r)
        normal=tangent=total=0.0; grip_count=0; support_slide=""; min_distance=""
        for contact_id in range(data.ncon):
            contact=data.contact[contact_id]; ids={contact.geom1,contact.geom2}
            if ids&pads and ids&object_ids:
                force=np.zeros(6); mujoco.mj_contactForce(model._model,data._data,contact_id,force)
                normal+=abs(float(force[0])); tangent+=float(np.linalg.norm(force[1:3])); total+=float(np.linalg.norm(force[:3])); grip_count+=1
                min_distance=float(contact.dist) if min_distance=="" else min(min_distance,float(contact.dist))
            elif support_id in ids and ids&object_ids: support_slide=float(contact.friction[0])
        if grip_count: first_contact=step if first_contact is None else first_contact; last_contact=step
        ctrl=data.ctrl[actuator_ids].copy(); aforce=data.actuator_force[actuator_ids].copy(); qpos=data.qpos[qidx].copy(); qvel=data.qvel[vidx].copy()
        joint_ranges=model.jnt_range[[model.joint_name2id(x) for x in robot.gripper_joints]]
        proximity=float(np.min(np.minimum(abs(qpos-joint_ranges[:,0]),abs(joint_ranges[:,1]-qpos))))
        tracking=float(np.linalg.norm(target_position-eef_p))
        rows.append({"experiment":experiment,"candidate":candidate,"strategy":strategy,"command":float(command),"seed":int(seed),
          "mass_multiplier":mass_info["mass_multiplier"] if mass_info else 1.0,"step":step,"phase":phase,
          "finger_qpos_1_m":float(qpos[0]),"finger_qpos_2_m":float(qpos[1]),"finger_separation_m":float(abs(qpos[0]-qpos[1])),
          "finger_qvel_1_m_s":float(qvel[0]),"finger_qvel_2_m_s":float(qvel[1]),
          "actuator_ctrl_1_m":float(ctrl[0]),"actuator_ctrl_2_m":float(ctrl[1]),"qpos_error_1_m":float(ctrl[0]-qpos[0]),"qpos_error_2_m":float(ctrl[1]-qpos[1]),
          "actuator_force_1_N":float(aforce[0]),"actuator_force_2_N":float(aforce[1]),"actuator_force_abs_sum_N":float(np.abs(aforce).sum()),
          "actuator_force_saturated":bool(np.any(np.abs(aforce)>=19.99)),"joint_limit_proximity_m":proximity,
          "gripper_contact_count":grip_count,"contact_normal_force_N":normal,"contact_tangential_force_N":tangent,"contact_total_force_N":total,
          "minimum_contact_distance_m":min_distance,"support_contact_slide":support_slide,
          "object_z_m":float(obj_p[2]),"relative_translation_m":rel_t,"relative_rotation_rad":rel_a,
          "eef_tracking_error_m":tracking,"eef_x":float(eef_p[0]),"eef_y":float(eef_p[1]),"eef_z":float(eef_p[2])})

    def servo(goal, grip, count, phase, gain):
        nonlocal step,target_position
        target_position=np.asarray(goal).copy()
        for _ in range(int(count)):
            action=np.zeros(7); action[:3]=np.clip((target_position-inner._eef_xpos)*gain,-1,1); action[-1]=grip
            env.step(action); step+=1; record(phase)

    s=script_cfg; servo(inner._eef_xpos,0,s["settle_steps"],"settle",s["position_gain"])
    obj=data.body_xpos[body_id].copy(); grasp=obj+np.asarray(s["grasp_offset_world"]); approach=grasp+[0,0,s["approach_height"]]; lift=grasp+[0,0,s["lift_height"]]
    servo(approach,-1,s["approach_steps"],"approach",s["position_gain"]); servo(grasp,-1,s["descend_steps"],"descend",s["position_gain"])
    servo(grasp,command,s["close_steps"],"grasp",s["position_gain"])
    if s.get("pre_lift_dwell_steps",0): servo(grasp,command,s["pre_lift_dwell_steps"],"pre_lift_dwell",s["position_gain"])
    servo(lift,command,s["lift_steps"],"lift",s.get("lift_gain",s["position_gain"])); servo(lift,command,s["hold_steps"],"hold",s["position_gain"])
    post=[r for r in rows if r["phase"] in ("lift","hold")]; contact=[r for r in rows if r["gripper_contact_count"]>0]; final=rows[-1]
    final_rise=(final["object_z_m"]-initial_object[2])*1000; retained=bool(final["gripper_contact_count"]>0 and final_rise>=50)
    trial={"experiment":experiment,"candidate":candidate,"strategy":strategy,"command":float(command),"seed":int(seed),
      "initial_state_checksum":initial_checksum,"initial_object_position":" ".join(map(str,initial_object)),
      "initial_robot_qpos_checksum":hashlib.sha256(initial_qpos.tobytes()).hexdigest(),"initial_robot_qvel_checksum":hashlib.sha256(initial_qvel.tobytes()).hexdigest(),
      "mass_multiplier":mass_info["mass_multiplier"] if mass_info else 1.0,"actual_mass_kg":mass_info["actual_mass_kg"] if mass_info else float(model.body_mass[body_id]),
      "actual_inertia":" ".join(map(str,mass_info["actual_inertia"] if mass_info else model.body_inertia[body_id])),
      "center_of_mass":" ".join(map(str,mass_info["center_of_mass"] if mass_info else model.body_ipos[body_id])),
      "max_relative_translation_mm":1000*max(r["relative_translation_m"] for r in post),"max_relative_rotation_rad":max(r["relative_rotation_rad"] for r in post),
      "max_object_z_rise_mm":1000*(max(r["object_z_m"] for r in rows)-initial_object[2]),"final_object_z_rise_mm":final_rise,
      "max_eef_tracking_error_mm":1000*max(r["eef_tracking_error_m"] for r in post),"mean_eef_tracking_error_mm":1000*np.mean([r["eef_tracking_error_m"] for r in post]),
      "mean_finger_separation_mm":1000*np.mean([r["finger_separation_m"] for r in post]),"final_finger_separation_mm":1000*final["finger_separation_m"],
      "mean_actuator_force_abs_sum_N":float(np.mean([r["actuator_force_abs_sum_N"] for r in contact])) if contact else 0.0,
      "mean_contact_normal_force_N":float(np.mean([r["contact_normal_force_N"] for r in contact])) if contact else 0.0,
      "max_contact_normal_force_N":max([r["contact_normal_force_N"] for r in contact],default=0.0),
      "actuator_saturation_rate":float(np.mean([r["actuator_force_saturated"] for r in post])),"contact_steps":len(contact),
      "first_contact_step":first_contact if first_contact is not None else "","contact_loss_step":last_contact if last_contact is not None and last_contact<step else "",
      "retained":retained,"dropped":bool(first_contact is not None and not retained),"lift_success":bool(retained and final_rise>=50),
      "actual_gripper_slide":2.0*float(friction_multiplier),
      "actual_floor_slide":next((r["support_contact_slide"] for r in rows if r["support_contact_slide"]!=""),float(model.geom_friction[support_id][0]))}
    return trial,rows
