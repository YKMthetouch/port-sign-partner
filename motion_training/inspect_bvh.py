"""Inspect a BVH recording before retargeting; never send it to a robot.

Checks declared channels, sample counts, finite values and frame time. It does
not solve human-to-G1 inverse kinematics, infer axes/scale, or verify contacts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

MAX_BYTES = 32 * 1024 * 1024
CHANNELS = {axis + kind for axis in "XYZ" for kind in ("position", "rotation")}


def inspect(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("BVH exceeds 32 MiB; split the recording into shorter clips")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"(?m)^\s*MOTION\s*$", text)
    if len(parts) != 2 or not parts[0].lstrip().startswith("HIERARCHY"):
        raise ValueError("Expected BVH HIERARCHY followed by one MOTION section")
    hierarchy, motion = parts
    depth = 0
    for char in hierarchy:
        if char == "{": depth += 1
        elif char == "}": depth -= 1
        if depth < 0: raise ValueError("Unbalanced hierarchy braces")
    if depth != 0:
        raise ValueError("Unbalanced hierarchy braces")
    roots = re.findall(r"(?m)^\s*ROOT\s+(\S+)\s*$", hierarchy)
    names = re.findall(r"(?m)^\s*(?:ROOT|JOINT)\s+(\S+)\s*$", hierarchy)
    if len(roots) != 1 or not names or len(set(names)) != len(names):
        raise ValueError("Expected one root and unique named BVH joints")
    channel_groups = []
    for count, words in re.findall(r"(?m)^\s*CHANNELS\s+(\d+)\s+([^\r\n]+)$", hierarchy):
        channels = words.split()
        if int(count) != len(channels) or len(channels) != len(set(channels)) or not set(channels) <= CHANNELS:
            raise ValueError("Invalid BVH channel declaration")
        channel_groups.append(channels)
    if len(channel_groups) != len(names):
        raise ValueError("Every named BVH joint must have a channel declaration")
    lines = [line.strip() for line in motion.splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError("BVH MOTION section is incomplete")
    count_match = re.fullmatch(r"Frames:\s*(\d+)", lines[0])
    time_match = re.fullmatch(r"Frame Time:\s*(\S+)", lines[1])
    if not count_match or not time_match:
        raise ValueError("Missing Frames or Frame Time")
    count, frame_time = int(count_match[1]), float(time_match[1])
    if not 3 <= count <= 72000 or not math.isfinite(frame_time) or frame_time <= 0:
        raise ValueError("Invalid sample count or frame time")
    if not math.isfinite(1 / frame_time) or not math.isfinite((count-1)*frame_time):
        raise ValueError("Frame time causes numeric overflow")
    if len(lines) - 2 != count:
        raise ValueError("BVH declared frame count differs from actual samples")
    width = sum(len(group) for group in channel_groups)
    for index, line in enumerate(lines[2:]):
        values = [float(word) for word in line.split()]
        if len(values) != width or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid values or channel count in sample {index}")
    return {"structural_checks_passed": True, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "root": roots[0], "joint_names": names, "channel_groups_in_file_order": channel_groups,
            "frames": count, "frame_time_s": frame_time, "fps": 1 / frame_time,
            "duration_s": (count-1)*frame_time, "translation_unit": "must be confirmed from exporter",
            "coordinate_axes": "must be confirmed from exporter/calibration",
            "retargeting_performed": False, "g1_motion_ready": False, "training_started": False,
            "robot_execution_allowed": False,
            "next": "Retarget the human skeleton to the exact G1 model, review foot contacts, then export the named-joint JSON contract"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.report.resolve():
        raise SystemExit("Report cannot overwrite BVH input")
    try:
        result = inspect(args.input)
    except (OSError, ValueError, UnicodeError) as error:
        result = {"structural_checks_passed": False, "error": str(error), "g1_motion_ready": False,
                  "training_started": False, "robot_execution_allowed": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"passed":result["structural_checks_passed"],"report":str(args.report)}))
    raise SystemExit(0 if result["structural_checks_passed"] else 1)
