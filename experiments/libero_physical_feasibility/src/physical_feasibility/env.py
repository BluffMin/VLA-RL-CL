"""LIBERO environment construction with isolated explicit contact-pair control."""

from contextlib import contextmanager
from xml.etree import ElementTree as ET

from libero.libero.envs import TASK_MAPPING
from libero.libero.envs.env_wrapper import ControlEnv
import libero.libero.envs.bddl_utils as BDDLUtils


def _friction5(pair_cfg, scale):
    sliding = float(pair_cfg["base_sliding"]) * scale
    torsional = float(pair_cfg["base_torsional"]) * scale
    rolling = float(pair_cfg["base_rolling"]) * scale
    return (sliding, sliding, torsional, rolling, rolling)


@contextmanager
def _patched_model_loader(problem_class, pair_cfg, scale):
    original = problem_class._load_model

    def patched(instance):
        original(instance)
        if not pair_cfg["enabled"]:
            return
        # LIBERO-Object uses a floor geom whose nominal sliding friction is
        # 1.0, unlike the 0.95 table in Phase A. Fix only the named support
        # surface so object-support contact remains the preregistered control.
        support_name = pair_cfg.get("support_geom")
        if support_name and "support_friction" in pair_cfg:
            support = instance.model.worldbody.find(f".//geom[@name='{support_name}']")
            if support is None:
                raise RuntimeError(f"No support geom named {support_name}")
            support.set("friction", " ".join(str(v) for v in pair_cfg["support_friction"]))
        geom_prefix = pair_cfg["target_geom_prefix"]
        geom_names = sorted(
            geom.get("name")
            for geom in instance.model.worldbody.findall(".//geom")
            if (geom.get("name") or "").startswith(geom_prefix)
            # Do not force contacts against visual-only meshes (g0 here).
            and geom.get("contype", "1") != "0"
            and geom.get("conaffinity", "1") != "0"
            and geom.get("group", "0") == "0"
        )
        if not geom_names:
            raise RuntimeError(f"No target collision geoms found with prefix {geom_prefix}")

        friction = " ".join(f"{value:.12g}" for value in _friction5(pair_cfg, scale))
        solref = " ".join(str(value) for value in pair_cfg["solref"])
        solimp = " ".join(str(value) for value in pair_cfg["solimp"])
        for pad in pair_cfg["pads"]:
            for target_geom in geom_names:
                ET.SubElement(
                    instance.model.contact,
                    "pair",
                    {
                        "name": f"physical_{pad}_{target_geom}",
                        "geom1": pad,
                        "geom2": target_geom,
                        "condim": str(pair_cfg["condim"]),
                        "friction": friction,
                        "solref": solref,
                        "solimp": solimp,
                    },
                )

    problem_class._load_model = patched
    try:
        yield
    finally:
        problem_class._load_model = original


def make_contact_env(bddl_path, pair_cfg, friction_scale):
    """Construct a renderer-free environment whose pad-object pairs are explicit."""
    problem_name = BDDLUtils.get_problem_info(str(bddl_path))["problem_name"]
    problem_class = TASK_MAPPING[problem_name]
    with _patched_model_loader(problem_class, pair_cfg, friction_scale):
        env = ControlEnv(
            bddl_file_name=str(bddl_path),
            use_camera_obs=False,
            has_renderer=False,
            has_offscreen_renderer=False,
            hard_reset=False,
            control_freq=20,
        )
    return env


def pair_records(model, pair_cfg):
    """Return compiled explicit-pair parameters for the controlled pairs."""
    prefix = pair_cfg["target_geom_prefix"]
    pads = set(pair_cfg["pads"])
    records = []
    for pair_id in range(model.npair):
        geom1 = model.geom_id2name(model.pair_geom1[pair_id])
        geom2 = model.geom_id2name(model.pair_geom2[pair_id])
        if geom1 in pads and (geom2 or "").startswith(prefix):
            records.append(
                {
                    "pair_id": pair_id,
                    "geom1_name": geom1,
                    "geom2_name": geom2,
                    "condim": int(model.pair_dim[pair_id]),
                    "friction": model.pair_friction[pair_id].copy(),
                    "solref": model.pair_solref[pair_id].copy(),
                    "solimp": model.pair_solimp[pair_id].copy(),
                }
            )
    return records
