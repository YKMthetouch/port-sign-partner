"""Compile the original G1 model and verify offline torque-driven physics.

This setup probe is not training, policy validation, or a hardware test.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import stable_baselines3
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from motion_training.motion_contract import JOINT_NAMES


def name(model, kind, ident):
    return mujoco.mj_id2name(model, kind, ident)


def main():
    source = HERE / "models" / "unitree_g1" / "g1_29dof.xml"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    model = mujoco.MjModel.from_xml_path(str(source))
    joints = []
    for actuator in range(model.nu):
        jid = int(model.actuator_trnid[actuator, 0])
        joints.append({
            "joint": name(model, mujoco.mjtObj.mjOBJ_JOINT, jid),
            "actuator": name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator),
            "actuator_index": actuator, "joint_id": jid,
            "qpos_address": int(model.jnt_qposadr[jid]),
            "qvel_address": int(model.jnt_dofadr[jid]),
            "joint_range_rad": model.jnt_range[jid].tolist(),
            "ctrlrange_Nm": model.actuator_ctrlrange[actuator].tolist(),
            "gear": model.actuator_gear[actuator].tolist(),
        })
    assert tuple(x["joint"] for x in joints) == JOINT_NAMES
    assert (model.nq, model.nv, model.nu) == (36, 35, 29)
    tree = ET.fromstring(source.read_bytes())
    tree.find("compiler").set("meshdir", str(source.parent / "meshes"))
    pelvis = tree.find("worldbody/body[@name='pelvis']")
    pelvis.remove(pelvis.find("joint[@type='free']"))
    pelvis.set("pos", "0 0 1.0")
    fixed = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    assert (fixed.nq, fixed.nv, fixed.nu) == (29, 29, 29)
    neutral = mujoco.MjData(fixed)
    driven = mujoco.MjData(fixed)
    driven.ctrl[15] = 1.0
    initial_qpos = driven.qpos.copy()
    for _ in range(20):
        mujoco.mj_step(fixed, neutral)
        mujoco.mj_step(fixed, driven)
    delta = float(np.max(np.abs(driven.qpos - neutral.qpos)))
    assert delta > 1e-6, "Torque must alter physical state"
    assert np.isfinite(driven.qpos).all() and np.isfinite(driven.qvel).all()
    # Import/tensor interoperability check; no PPO learning is performed here.
    tensor_sum = float(torch.from_numpy(np.ones(3, dtype=np.float32)).sum())
    report = {
        "format": "g1_offline_rl_setup/v1", "passed": True,
        "python": sys.version, "platform": platform.platform(),
        "executable": sys.executable,
        "versions": {pkg: importlib.metadata.version(pkg) for pkg in
                     ["mujoco", "stable-baselines3", "gymnasium", "torch", "numpy", "imageio", "imageio-ffmpeg"]},
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_numpy_tensor_sum": tensor_sum,
        "model_path": str(source), "model_sha256": before,
        "original_model": {"nq": model.nq, "nv": model.nv, "nu": model.nu,
                           "gravity": model.opt.gravity.tolist(),
                           "timestep": model.opt.timestep, "joints": joints},
        "in_memory_fixed_pelvis_probe": {
            "nq": fixed.nq, "nv": fixed.nv, "nu": fixed.nu,
            "pelvis_height_m": 1.0, "gravity": fixed.opt.gravity.tolist(),
            "steps": 20, "simulated_seconds": driven.time,
            "actuator_15_input_Nm": 1.0,
            "max_qpos_difference_from_zero_torque_rad": delta,
            "state_changed_by_physics": bool(np.max(np.abs(driven.qpos-initial_qpos)) > 1e-6),
            "state_written_during_steps": False,
            "limitations": ["Pelvis constrained in world; no balance or locomotion", "No floor in model-only probe", "Not a tracking evaluation"],
        },
        "source_file_unchanged": hashlib.sha256(source.read_bytes()).hexdigest() == before,
        "training_performed": False, "policy_validated": False,
        "robot_execution_allowed": False,
    }
    (HERE / "setup_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "nq_nv_nu": [model.nq, model.nv, model.nu],
                      "fixed_nq_nv_nu": [fixed.nq, fixed.nv, fixed.nu],
                      "physical_torque_response_rad": delta, "versions": report["versions"]}))


if __name__ == "__main__":
    main()
