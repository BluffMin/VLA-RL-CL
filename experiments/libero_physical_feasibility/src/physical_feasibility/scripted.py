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
    support_name = pair_cfg.get("support_geom")
    if support_name is None:
        support_name = "table_collision" if "table_collision" in model.geom_names else "floor"
    table = model.geom_name2id(support_name)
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


def object_local_bounds(model, body_id, object_geom_ids):
    """Axis-aligned bounds of box collision geoms in the object's body frame."""
    corners = []
    body_position = model.body_pos[body_id]
    body_rotation = model.body_quat[body_id]
    # Object collision geoms in this experiment are boxes. Runtime diagnostics
    # explicitly report this assumption instead of silently approximating meshes.
    for geom_id in object_geom_ids:
        if int(model.geom_type[geom_id]) != 6:  # mjGEOM_BOX
            continue
        size = model.geom_size[geom_id]
        rotation = np.asarray(model.geom_quat[geom_id])
        w, x, y, z = rotation
        matrix = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corners.append(model.geom_pos[geom_id] + matrix @ (size * [sx, sy, sz]))
    if not corners:
        return None, None
    points = np.asarray(corners)
    return points.min(axis=0), points.max(axis=0)


def run_scripted_trial(
    env,
    init_state,
    pair_cfg,
    scripted_cfg,
    friction_scale,
    candidate,
    seed,
    strategy="baseline",
):
    """Run a deterministic CPU grasp/lift and return dense metrics and contacts."""
    env.reset()
    env.set_init_state(init_state)
    inner = env.env
    sim = inner.sim
    model = sim.model
    target = inner.objects_dict[pair_cfg["target_object"]]
    body_id = model.body_name2id(target.root_body)
    pads, object_ids, table_id = controlled_ids(model, pair_cfg)
    bounds_min, bounds_max = object_local_bounds(model, body_id, sorted(object_ids))

    initial_state = {
        "object_position": sim.data.body_xpos[body_id].copy(),
        "object_rotation": sim.data.body_xmat[body_id].reshape(3, 3).copy(),
        "robot_qpos": sim.data.qpos.copy(),
        "robot_qvel": sim.data.qvel.copy(),
    }
    metric_rows, contact_rows = [], []
    step = 0
    grasp_reference = None
    first_contact_step = None
    last_contact_step = None

    def record(phase):
        nonlocal grasp_reference, first_contact_step, last_contact_step
        eef_p = inner._eef_xpos.copy()
        eef_r = inner._eef_xmat.copy()
        obj_p = sim.data.body_xpos[body_id].copy()
        obj_r = sim.data.body_xmat[body_id].reshape(3, 3).copy()
        rel_p = eef_r.T @ (obj_p - eef_p)
        rel_r = eef_r.T @ obj_r
        if grasp_reference is None and phase == "lift":
            grasp_reference = (rel_p.copy(), rel_r.copy())
        rel_translation = 0.0 if grasp_reference is None else float(np.linalg.norm(rel_p - grasp_reference[0]))
        rel_rotation = 0.0 if grasp_reference is None else rotation_angle(grasp_reference[1].T @ rel_r)
        active_grip = 0
        for contact_id in range(sim.data.ncon):
            contact = sim.data.contact[contact_id]
            ids = {contact.geom1, contact.geom2}
            if ids & pads and ids & object_ids:
                contact_type = "gripper_object"
                active_grip += 1
            elif table_id in ids and ids & object_ids:
                contact_type = "object_table"
            else:
                continue
            local_position = obj_r.T @ (contact.pos - obj_p)
            local_normal = obj_r.T @ contact.frame[:3]
            if bounds_min is not None and bounds_max[2] > bounds_min[2]:
                height_fraction = float((local_position[2] - bounds_min[2]) / (bounds_max[2] - bounds_min[2]))
                edge_risk = bool(height_fraction <= 0.15 or height_fraction >= 0.85)
                side_contact = bool(not edge_risk and abs(local_normal[2]) < 0.7)
            else:
                height_fraction, edge_risk, side_contact = None, None, None
            friction = np.asarray(contact.friction)
            contact_rows.append(
                {
                    "candidate": candidate, "strategy": strategy, "seed": seed,
                    "friction_multiplier": friction_scale, "step": step, "phase": phase,
                    "contact_type": contact_type,
                    "finger_geom": model.geom_id2name(contact.geom1) if contact.geom1 in pads else model.geom_id2name(contact.geom2) if contact.geom2 in pads else "",
                    "object_geom": model.geom_id2name(contact.geom1) if contact.geom1 in object_ids else model.geom_id2name(contact.geom2) if contact.geom2 in object_ids else "",
                    "contact_x": float(contact.pos[0]), "contact_y": float(contact.pos[1]), "contact_z": float(contact.pos[2]),
                    "normal_x": float(contact.frame[0]), "normal_y": float(contact.frame[1]), "normal_z": float(contact.frame[2]),
                    "local_x": float(local_position[0]), "local_y": float(local_position[1]), "local_z": float(local_position[2]),
                    "local_normal_x": float(local_normal[0]), "local_normal_y": float(local_normal[1]), "local_normal_z": float(local_normal[2]),
                    "contact_height_fraction": height_fraction, "edge_hook_risk": edge_risk, "side_contact": side_contact,
                    "friction_slide": float(friction[0]), "friction_torsion": float(friction[2]), "friction_roll": float(friction[3]),
                }
            )
        if active_grip:
            first_contact_step = step if first_contact_step is None else first_contact_step
            last_contact_step = step
        metric_rows.append(
            {
                "step": step, "phase": phase, "relative_translation_m": rel_translation,
                "relative_rotation_rad": rel_rotation, "object_x": float(obj_p[0]),
                "object_y": float(obj_p[1]), "object_z": float(obj_p[2]),
                "object_q00": float(obj_r[0, 0]), "object_q01": float(obj_r[0, 1]), "object_q02": float(obj_r[0, 2]),
                "object_q10": float(obj_r[1, 0]), "object_q11": float(obj_r[1, 1]), "object_q12": float(obj_r[1, 2]),
                "object_q20": float(obj_r[2, 0]), "object_q21": float(obj_r[2, 1]), "object_q22": float(obj_r[2, 2]),
                "eef_x": float(eef_p[0]), "eef_y": float(eef_p[1]), "eef_z": float(eef_p[2]),
                "rel_x": float(rel_p[0]), "rel_y": float(rel_p[1]), "rel_z": float(rel_p[2]),
                "rel_r00": float(rel_r[0, 0]), "rel_r01": float(rel_r[0, 1]), "rel_r02": float(rel_r[0, 2]),
                "rel_r10": float(rel_r[1, 0]), "rel_r11": float(rel_r[1, 1]), "rel_r12": float(rel_r[1, 2]),
                "rel_r20": float(rel_r[2, 0]), "rel_r21": float(rel_r[2, 1]), "rel_r22": float(rel_r[2, 2]),
                "active_gripper_contacts": active_grip,
            }
        )

    def servo(target_position, gripper_command, steps, phase, gain):
        nonlocal step
        for _ in range(int(steps)):
            action = np.zeros(7, dtype=np.float64)
            action[:3] = np.clip((np.asarray(target_position) - inner._eef_xpos) * float(gain), -1.0, 1.0)
            action[-1] = gripper_command
            env.step(action)
            step += 1
            record(phase)

    servo(inner._eef_xpos, 0.0, scripted_cfg["settle_steps"], "settle", scripted_cfg["position_gain"])
    object_position = sim.data.body_xpos[body_id].copy()
    offset = np.asarray(scripted_cfg["grasp_offset_world"], dtype=float)
    grasp = object_position + offset
    approach = grasp + np.array([0.0, 0.0, scripted_cfg["approach_height"]])
    lift = grasp + np.array([0.0, 0.0, scripted_cfg["lift_height"]])
    servo(approach, -1.0, scripted_cfg["approach_steps"], "approach", scripted_cfg["position_gain"])
    servo(grasp, -1.0, scripted_cfg["descend_steps"], "descend", scripted_cfg["position_gain"])
    servo(grasp, 1.0, scripted_cfg["close_steps"], "grasp", scripted_cfg["position_gain"])
    servo(lift, 1.0, scripted_cfg["lift_steps"], "lift", scripted_cfg.get("lift_gain", scripted_cfg["position_gain"]))
    servo(lift, 1.0, scripted_cfg["hold_steps"], "hold", scripted_cfg["position_gain"])

    initial_z = float(initial_state["object_position"][2])
    post = [row for row in metric_rows if row["phase"] in {"lift", "hold"}]
    final = metric_rows[-1]
    grip_contacts = [row for row in contact_rows if row["contact_type"] == "gripper_object"]
    table_contacts = [row for row in contact_rows if row["contact_type"] == "object_table"]
    final_gain = (final["object_z"] - initial_z) * 1000.0
    retained = bool(final["active_gripper_contacts"] > 0 and final_gain >= 50.0)
    trial = {
        "candidate": candidate, "strategy": strategy, "seed": seed,
        "friction_multiplier": friction_scale,
        "initial_object_x": float(initial_state["object_position"][0]),
        "initial_object_y": float(initial_state["object_position"][1]),
        "initial_object_z": initial_z,
        "initial_object_rotation": " ".join(f"{v:.12g}" for v in initial_state["object_rotation"].ravel()),
        "initial_state_checksum": str(hash(np.asarray(init_state).tobytes())),
        "grasp_step": int(scripted_cfg["settle_steps"] + scripted_cfg["approach_steps"] + scripted_cfg["descend_steps"]),
        "lift_start_step": int(scripted_cfg["settle_steps"] + scripted_cfg["approach_steps"] + scripted_cfg["descend_steps"] + scripted_cfg["close_steps"]),
        "final_object_x": final["object_x"], "final_object_y": final["object_y"], "final_object_z": final["object_z"],
        "final_object_rotation": " ".join(str(final[f"object_q{i}{j}"]) for i in range(3) for j in range(3)),
        "grasp_reference_relative_position": " ".join(map(str, grasp_reference[0])) if grasp_reference else "",
        "grasp_reference_relative_rotation": " ".join(map(str, grasp_reference[1].ravel())) if grasp_reference else "",
        "final_object_gripper_relative_position": " ".join(str(final[f"rel_{axis}"]) for axis in "xyz"),
        "final_object_gripper_relative_rotation": " ".join(str(final[f"rel_r{i}{j}"]) for i in range(3) for j in range(3)),
        "max_relative_translation_mm": 1000.0 * max(row["relative_translation_m"] for row in post),
        "max_relative_rotation_rad": max(row["relative_rotation_rad"] for row in post),
        "max_object_z_rise_mm": 1000.0 * (max(row["object_z"] for row in metric_rows) - initial_z),
        "final_object_z_rise_mm": final_gain,
        "contact_count": len(grip_contacts), "first_contact_step": first_contact_step,
        "contact_loss_step": last_contact_step if last_contact_step is not None and last_contact_step < step else "",
        "dropped": bool(first_contact_step is not None and not retained), "retained": retained,
        "lift_success": bool(final_gain >= 50.0 and retained),
        "side_contact_ratio": float(np.mean([row["side_contact"] for row in grip_contacts])) if grip_contacts else 0.0,
        "edge_hook_risk_ratio": float(np.mean([row["edge_hook_risk"] for row in grip_contacts])) if grip_contacts else 0.0,
        "actual_gripper_slide": grip_contacts[0]["friction_slide"] if grip_contacts else "",
        "actual_object_slide": float(model.geom_friction[next(iter(object_ids))][0]),
        "actual_table_slide": table_contacts[0]["friction_slide"] if table_contacts else float(model.geom_friction[table_id][0]),
        "bbox_min": " ".join(map(str, bounds_min)) if bounds_min is not None else "",
        "bbox_max": " ".join(map(str, bounds_max)) if bounds_max is not None else "",
    }
    return trial, metric_rows, contact_rows
