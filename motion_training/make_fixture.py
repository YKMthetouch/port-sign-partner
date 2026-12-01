"""Create a marked synthetic format fixture; not a motion-training dataset."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from motion_contract import FORMAT, ROBOT, JOINT_NAMES, UNITS, COORDINATES


def fixture():
    # Initial values copied from reviewed Unitree UNITREE_G1_29DOF_CFG.
    # A tiny sinusoid tests the derivatives. No balance/contact claim is made.
    position = dict.fromkeys(JOINT_NAMES, 0.0)
    for side in ("left", "right"):
        position[side+"_hip_pitch_joint"] = -.1
        position[side+"_knee_joint"] = .3
        position[side+"_ankle_pitch_joint"] = -.2
        position[side+"_shoulder_pitch_joint"] = .3
        position[side+"_elbow_joint"] = .97
    position.update(left_shoulder_roll_joint=.25, right_shoulder_roll_joint=-.25,
                    left_wrist_roll_joint=.15, right_wrist_roll_joint=-.15)
    frames = []
    for index in range(121):
        q = dict(position)
        q["right_shoulder_roll_joint"] -= .08 * math.sin(math.pi * index / 120) ** 2
        frames.append({"root_position": [0,0,.8], "root_quaternion_xyzw": [0,0,0,1],
                       "joint_positions": [q[name] for name in JOINT_NAMES]})
    return {"format": FORMAT, "robot": ROBOT, "fps": 60, "units": dict(UNITS),
            "coordinates": COORDINATES, "joint_reference": "absolute_model_angle",
            "joint_names": list(JOINT_NAMES),
            "source": {"capture": "synthetic format/derivative fixture, not SlimeVR recording",
                       "retarget_method": "none; named model joint fixture", "synthetic": True},
            "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "examples/synthetic_reference.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "synthetic": True, "training_performed": False}))
