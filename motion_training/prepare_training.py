"""Prepare a simulation-only motion-tracking PPO plan, without launching it.

No shell commands are executed and no simulator/model is loaded. The plan
reports missing gates explicitly; generated command arrays are review aids.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from motion_contract import load_motion, quality_report, JOINT_NAMES

ROOT = Path(__file__).resolve().parent
COMMIT = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
TASK = "Unitree-G1-29dof-Mimic-Gangnanm-Style"


def reference_check():
    import ast
    manifest = json.loads((ROOT / "reference/sources.json").read_text(encoding="utf-8"))
    if manifest["commit"] != COMMIT:
        raise ValueError("Reference revision changed")
    for entry in manifest["files"]:
        if hashlib.sha256((ROOT / "reference" / entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Reference file hash mismatch: " + entry["file"])
    tree = ast.parse((ROOT / "reference/robots.upstream.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "UNITREE_G1_29DOF_CFG" for target in node.targets):
            keywords = {k.arg: k.value for k in node.value.keywords}
            if tuple(ast.literal_eval(keywords["joint_sdk_names"])) != JOINT_NAMES:
                raise ValueError("The converter's SDK joint ordering differs from our contract")
            return {"commit": COMMIT, "hashes_verified": len(manifest["files"]), "joint_order_verified": True}
    raise ValueError("Could not find reviewed G1 joint ordering")


def prepare(input_path, output_dir):
    motion, digest = load_motion(input_path)
    quality = quality_report(motion)
    reference = reference_check()
    output_dir = Path(output_dir).resolve()
    csv_path, npz_path = output_dir / "reference.csv", output_dir / "reference.npz"
    simulator_version_file = Path("C:/isaacsim/VERSION")
    installed_sim = simulator_version_file.read_text(encoding="utf-8-sig").strip() if simulator_version_file.is_file() else None
    blockers = ["Retargeted motion must pass model joint limits, self-collision, contact and dynamic feasibility review",
                "Install and verify an isolated Isaac Lab/Unitree RL Lab stack compatible with the pinned task",
                "Run the official CSV-to-NPZ converter in that simulator to obtain body poses and velocities",
                "Replay the converted reference and validate joint/body ordering before PPO"]
    conditional_source = "conditional gmr layout interpretation" in motion["source"]["retarget_method"].casefold()
    if conditional_source:
        blockers.append("Capsule source mapping, quaternion order, coordinates and units remain unverified; resolve interpretation.json before training")
    if motion["source"]["synthetic"]:
        blockers.insert(0, "Synthetic fixture only; no user motion dataset has been supplied")
    if quality["quality_warnings"]:
        blockers.insert(0, "Motion exceeds project review thresholds; inspect the quality report")
    return {"plan_version": 1, "training_required_by_project": True, "algorithm": "PPO motion tracking",
            "mode": "simulation_only", "training_started": False, "training_ready": False,
            "retargeting_performed": False, "robot_execution_allowed": False,
            "input_sha256": digest, "reference": reference, "quality": quality,
            "source_interpretation_conditional": conditional_source,
            "environment": {"reference_isaac_sim": "5.1.0", "reference_isaac_lab": "2.3.0",
                            "installed_isaac_sim_version_file": installed_sim,
                            "installed_stack_compatibility_verified": False},
            "blockers": blockers,
            "candidate_budget": {"num_envs": 32, "smoke_iterations": 5,
                                 "note": "Small initial experiment for an 8 GB laptop GPU; memory fit and convergence are untested"},
            "csv_layout": ["root_x_m", "root_y_m", "root_z_m", "qx", "qy", "qz", "qw"] + list(JOINT_NAMES),
            "csv_to_npz_argv_not_executed": ["python", "scripts/mimic/csv_to_npz.py", "-f", str(csv_path),
                "--input_fps", str(motion["fps"]), "--output_fps", "50", "--output_name", str(npz_path), "--headless"],
            "ppo_smoke_argv_not_executed": ["python", "scripts/rsl_rl/train.py", "--task", TASK,
                "--headless", "--num_envs", "32", "--max_iterations", "5", "--seed", "42",
                "env.commands.motion.motion_file=" + npz_path.as_posix(), "env.events.push_robot=null"],
            "command_scope": "Run from the pinned Unitree checkout only after blockers are resolved. CLI/Hydra execution is unverified. Training task is reused as a motion-tracking template, not as the supplied dance recording.",
            "required_evaluation": ["tracking error and rollout completion on held-out reference intervals",
                "root orientation/drift and falls", "foot slip, contact transitions and unintended collisions",
                "joint position/speed/torque and action changes against the actual model",
                "repeatability across initial pose and domain-randomization seeds"],
            "real_robot_boundary": "Existing high-level registered actions do not accept arbitrary RL joint-action arrays. No policy deployment path is included."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.input, args.output_dir)
    target = args.output_dir / "training_plan.json"
    if target.resolve() == args.input.resolve():
        raise SystemExit("Plan cannot overwrite input")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"plan_written": True, "training_ready": False, "training_started": False,
                      "blockers": len(plan["blockers"]), "output": str(target)}))
