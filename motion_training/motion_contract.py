"""Validate a retargeted G1 reference and export simulation-converter input.

Standard library only. No robot SDK, DDS, simulator, GPU or network imports.
Validation is data-quality checking, not physical feasibility or permission.
Input positions are absolute model joint angles, never policy action offsets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path

FORMAT = "g1_motion_reference/v1"
ROBOT = "unitree_g1_29dof_rev_1_0"
JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
MAX_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 72000
UNITS = {"angle": "rad", "distance": "m", "time": "s"}
COORDINATES = "right_handed_z_up_x_forward"
FRAME_KEYS = {"root_position", "root_quaternion_xyzw", "joint_positions"}
REVIEW_THRESHOLDS = {
    "joint_speed_rad_s": 1.0,
    "joint_acceleration_rad_s2": 4.0,
    "root_speed_m_s": 0.25,
    "root_angular_speed_rad_s": 0.5,
    "root_travel_m": 0.25,
    "lower_body_range_rad": 0.2,
    "clip_duration_s": 20.0,
}


def _reject_constant(value):
    raise ValueError(f"JSON constant {value} is not allowed")


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vector(value, size, name):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    return [_number(item, name) for item in value]


def load_motion(path):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Motion JSON exceeds 32 MiB; split it into short clips")
    value = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    return validate_motion(value), hashlib.sha256(raw).hexdigest()


def validate_motion(value):
    if not isinstance(value, dict):
        raise ValueError("Motion must be an object")
    required = {"format", "robot", "fps", "units", "coordinates", "joint_reference", "joint_names", "source", "frames"}
    if set(value) != required:
        raise ValueError("Unexpected or missing motion fields")
    if value["format"] != FORMAT or value["robot"] != ROBOT:
        raise ValueError("Unsupported motion format or G1 model")
    if type(value["fps"]) is not int or not 1 <= value["fps"] <= 240:
        raise ValueError("fps must be an integer in 1..240; resample explicitly if needed")
    if value["units"] != UNITS or value["coordinates"] != COORDINATES:
        raise ValueError("Motion must explicitly use radians/metres/seconds and the expected axes")
    if value["joint_reference"] != "absolute_model_angle":
        raise ValueError("Policy offsets and human joint rotations are not G1 absolute joint positions")
    names = value["joint_names"]
    if (not isinstance(names, list) or not all(isinstance(name, str) for name in names)
            or len(names) != 29 or len(set(names)) != 29 or set(names) != set(JOINT_NAMES)):
        raise ValueError("Exactly the named G1 29 joints are required; no guessed mapping")
    source = value["source"]
    if (not isinstance(source, dict) or set(source) != {"capture", "retarget_method", "synthetic"}
            or type(source["synthetic"]) is not bool
            or any(not isinstance(source[key], str) or not 1 <= len(source[key]) <= 500
                   for key in ("capture", "retarget_method"))):
        raise ValueError("source must record capture, retarget_method and a synthetic boolean")
    frames = value["frames"]
    if not isinstance(frames, list) or not 3 <= len(frames) <= MAX_FRAMES:
        raise ValueError("Motion needs 3..72000 uniformly sampled frames")
    duration = (len(frames) - 1) / value["fps"]
    if not 0.1 <= duration <= 300:
        raise ValueError("Clip duration must be 0.1..300 seconds")
    indices = [names.index(name) for name in JOINT_NAMES]
    normalized = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or set(frame) != FRAME_KEYS:
            raise ValueError(f"Frame {index} has unexpected or missing fields")
        position = _vector(frame["root_position"], 3, f"frame {index} root_position")
        rotation = _vector(frame["root_quaternion_xyzw"], 4, f"frame {index} quaternion")
        if abs(sum(component * component for component in rotation) - 1.0) > 0.002:
            raise ValueError(f"Frame {index} quaternion is not unit length; normalize upstream")
        joints = _vector(frame["joint_positions"], 29, f"frame {index} joints")
        normalized.append({"root_position": position, "root_quaternion_xyzw": rotation,
                           "joint_positions": [joints[i] for i in indices]})
    return {**deepcopy(value), "joint_names": list(JOINT_NAMES), "frames": normalized}


def quality_report(motion):
    """Finite-difference metrics; thresholds prompt review, not robot limits."""
    frames, fps = motion["frames"], motion["fps"]
    joints = [frame["joint_positions"] for frame in frames]
    velocities = [[(b[j] - a[j]) * fps for j in range(29)] for a, b in zip(joints, joints[1:])]
    accelerations = [[(b[j] - a[j]) * fps for j in range(29)] for a, b in zip(velocities, velocities[1:])]
    joint_metrics = {name: {"min_rad": min(q[j] for q in joints), "max_rad": max(q[j] for q in joints),
        "range_rad": max(q[j] for q in joints) - min(q[j] for q in joints),
        "peak_speed_rad_s": max(abs(v[j]) for v in velocities),
        "peak_acceleration_rad_s2": max(abs(a[j]) for a in accelerations)} for j, name in enumerate(JOINT_NAMES)}
    positions = [frame["root_position"] for frame in frames]
    root_speed = max(math.dist(a, b) * fps for a, b in zip(positions, positions[1:]))
    root_travel = max(math.dist(positions[0], position) for position in positions)
    rotations = [frame["root_quaternion_xyzw"] for frame in frames]
    def angular_speed(a, b):
        dot = abs(sum(x * y for x, y in zip(a, b)))
        norms = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
        return 2 * math.acos(min(1.0, dot / norms)) * fps
    metrics = {"joint_speed_rad_s": max(m["peak_speed_rad_s"] for m in joint_metrics.values()),
        "joint_acceleration_rad_s2": max(m["peak_acceleration_rad_s2"] for m in joint_metrics.values()),
        "root_speed_m_s": root_speed, "root_angular_speed_rad_s": max(angular_speed(a,b) for a,b in zip(rotations, rotations[1:])),
        "root_travel_m": root_travel,
        "lower_body_range_rad": max(joint_metrics[name]["range_rad"] for name in JOINT_NAMES[:15]),
        "clip_duration_s": (len(frames)-1) / fps}
    if not all(math.isfinite(v) for v in metrics.values()) or not all(math.isfinite(v) for row in joint_metrics.values() for v in row.values()):
        raise ValueError("Numeric overflow in motion derivatives; check units and corrupted samples")
    warnings = [{"metric": key, "observed": value, "review_threshold": REVIEW_THRESHOLDS[key]}
                for key, value in metrics.items() if value > REVIEW_THRESHOLDS[key]]
    return {"format_valid": True, "frame_count": len(frames), "fps": fps,
            "synthetic_fixture": motion["source"]["synthetic"], "metrics": metrics,
            "joint_metrics": joint_metrics, "review_thresholds": REVIEW_THRESHOLDS,
            "threshold_scope": "Project triage thresholds only; not manufacturer limits or evidence of safe motion",
            "quality_warnings": warnings, "physical_feasibility_verified": False,
            "joint_limits_verified": False, "collision_checked": False,
            "training_performed": False, "robot_execution_allowed": False}


def export_csv(motion, output):
    """Export [xyz, quaternion xyzw, 29 SDK-order angles], without a header.

    Matches the reviewed upstream converter. This does not generate its NPZ:
    link poses/velocities and simulator joint ordering require that converter.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for frame in motion["frames"]:
            writer.writerow(frame["root_position"] + frame["root_quaternion_xyzw"] + frame["joint_positions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--export-csv", type=Path)
    args = parser.parse_args()
    paths = [args.input.resolve(), args.report.resolve()]
    if args.export_csv:
        paths.append(args.export_csv.resolve())
    if len(set(paths)) != len(paths):
        raise SystemExit("Input, report and export paths must differ")
    try:
        motion, digest = load_motion(args.input)
        report = quality_report(motion)
        report["source_sha256"] = digest
        if args.export_csv:
            export_csv(motion, args.export_csv)
            report["csv"] = str(args.export_csv)
            report["csv_sha256"] = hashlib.sha256(args.export_csv.read_bytes()).hexdigest()
    except (ValueError, OSError) as error:
        report = {"format_valid": False, "error": str(error), "training_performed": False, "robot_execution_allowed": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"format_valid": report["format_valid"], "report": str(args.report), "quality_warnings": len(report.get("quality_warnings", []))}))
    return 0 if report["format_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
