"""Deterministic scripted rim grasp and contact/slip logging."""

import math

import numpy as np


def rotation_angle(rotation_matrix):
    cosine = np.clip((np.trace(rotation_matrix) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def controlled_ids(model, pair_cfg):
    pads = {model.geom_name2id(name) for name in pair_cfg["pads"]}
    objects = {
        geom_id
        for geom_id in range(model.ngeom)
        if (model.geom_id2name(geom_id) or "").startswith(pair_cfg["target_geom_prefix"])
    }
    table = model.geom_name2id("table_collision")
    return pads, objects, table


def active_contact_rows(sim, pair_cfg, friction_scale, step, phase):
    model, data = sim.model, sim.data
    pads, objects, table = controlled_ids(model, pair_cfg)
    rows = []
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        ids = {contact.geom1, contact.geom2}
        if ids & pads and ids & objects:
            contact_type = "gripper_object"
        elif table in ids and ids & objects:
            contact_type = "object_table"
        else:
            continue
        friction = np.asarray(contact.friction)
        rows.append(
            {
                "friction_scale": friction_scale,
                "step": step,
                "phase": phase,
                "contact_type": contact_type,
                "geom1_id": int(contact.geom1),
                "geom2_id": int(contact.geom2),
                "geom1_name": model.geom_id2name(contact.geom1),
                "geom2_name": model.geom_id2name(contact.geom2),
                "friction_slide": float(friction[0]),
                "friction_torsion": float(friction[2]),
                "friction_roll": float(friction[3]),
                "contact_x": float(contact.pos[0]),
                "contact_y": float(contact.pos[1]),
                "contact_z": float(contact.pos[2]),
                "normal_x": float(contact.frame[0]),
                "normal_y": float(contact.frame[1]),
                "normal_z": float(contact.frame[2]),
            }
        )
    return rows


def run_scripted_grasp(env, init_state, pair_cfg, scripted_cfg, friction_scale):
    """Run fixed settle/approach/close/lift/hold phases without a learned policy."""
    env.reset()
    env.set_init_state(init_state)
    inner = env.env
    target = inner.objects_dict[pair_cfg["target_object"]]
    body_id = inner.sim.model.body_name2id(target.root_body)

    contact_rows = []
    metric_rows = []
    global_step = 0
    grasp_reference = None

    def record(phase):
        nonlocal grasp_reference
        eef_position = inner._eef_xpos.copy()
        eef_rotation = inner._eef_xmat.copy()
        object_position = inner.sim.data.body_xpos[body_id].copy()
        object_rotation = inner.sim.data.body_xmat[body_id].reshape(3, 3).copy()
        relative_position = eef_rotation.T @ (object_position - eef_position)
        relative_rotation = eef_rotation.T @ object_rotation
        if grasp_reference is None and phase == "lift":
            grasp_reference = (relative_position.copy(), relative_rotation.copy())
        if grasp_reference is None:
            relative_translation = 0.0
            relative_rotation_angle = 0.0
        else:
            relative_translation = float(np.linalg.norm(relative_position - grasp_reference[0]))
            relative_rotation_angle = rotation_angle(grasp_reference[1].T @ relative_rotation)
        metric_rows.append(
            {
                "friction_scale": friction_scale,
                "step": global_step,
                "phase": phase,
                "relative_translation": relative_translation,
                "relative_rotation": relative_rotation_angle,
                "object_height": float(object_position[2]),
                "gripper_height": float(eef_position[2]),
                "object_x": float(object_position[0]),
                "object_y": float(object_position[1]),
                "gripper_x": float(eef_position[0]),
                "gripper_y": float(eef_position[1]),
            }
        )
        contact_rows.extend(
            active_contact_rows(inner.sim, pair_cfg, friction_scale, global_step, phase)
        )

    def servo(target_position, gripper_command, steps, phase):
        nonlocal global_step
        for _ in range(int(steps)):
            action = np.zeros(7, dtype=np.float64)
            error = np.asarray(target_position) - inner._eef_xpos
            action[:3] = np.clip(error * float(scripted_cfg["position_gain"]), -1.0, 1.0)
            action[-1] = gripper_command
            env.step(action)
            global_step += 1
            record(phase)

    servo(inner._eef_xpos, 0.0, scripted_cfg["settle_steps"], "settle")
    object_position = inner.sim.data.body_xpos[body_id].copy()
    grasp_position = object_position + np.asarray(scripted_cfg["grasp_offset"])
    approach_position = grasp_position + np.array([0.0, 0.0, scripted_cfg["approach_height"]])
    lift_position = grasp_position + np.array([0.0, 0.0, scripted_cfg["lift_height"]])

    servo(approach_position, -1.0, scripted_cfg["approach_steps"], "approach")
    servo(grasp_position, -1.0, scripted_cfg["descend_steps"], "descend")
    servo(grasp_position, 1.0, scripted_cfg["close_steps"], "grasp")
    servo(lift_position, 1.0, scripted_cfg["lift_steps"], "lift")
    servo(lift_position, 1.0, scripted_cfg["hold_steps"], "hold")
    return metric_rows, contact_rows

