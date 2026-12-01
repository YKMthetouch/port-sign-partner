"""CPU-only runtime for Unitree's pinned G1-29dof velocity ONNX policy.

Source commit: 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0

Inputs use body-frame angular velocity / projected gravity and policy-order
joint positions (rad) / velocities (rad/s). ``joint_names`` gives that order.
Commands are [vx, vy, yaw_rate], clipped to the pinned deployment ranges.
This module computes arrays only: no SDK, DDS, robot, or simulator connection.

The limited configuration reader intentionally accepts only the exact pinned
YAML and ONNX hashes. It is not a general YAML loader. A different policy or
configuration requires a separate compatibility review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np


SOURCE_COMMIT = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
CONFIG_SHA256 = "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
POLICY_SHA256 = "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
SDK_JOINT_NAMES = (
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
TERM_DIMENSIONS = (
    ("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3),
    ("joint_pos_rel", 29), ("joint_vel_rel", 29), ("last_action", 29),
)


def _exact_file(path: Path, expected_hash: str) -> bytes:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"Unsupported file content: {path.name}; SHA256={digest}")
    return content


def _array(text: str, name: str, size: int, indent: int = 0) -> np.ndarray:
    matches = re.findall(r"^" + " " * indent + re.escape(name) + r":\s*(\[[^\]]*\])", text, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one numeric array: {name}")
    values = json.loads(matches[0])
    if len(values) != size or any(type(x) not in (int, float) for x in values):
        raise ValueError(f"Invalid numeric array: {name}")
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite numeric array: {name}")
    return result


def _scalar(text: str, name: str, indent: int = 0) -> float:
    matches = re.findall(r"^" + " " * indent + re.escape(name) + r":\s*([-+0-9.eE]+)\s*$", text, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one scalar: {name}")
    value = float(matches[0])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite scalar: {name}")
    return value


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _vector(value, length: int, name: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(value, dtype=np.float32)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector with shape ({length},)")
    return array.copy()


class G1VelocityPolicy:
    """Evaluate the official feed-forward policy with its five-step histories.

    Call reset() before step(). Both methods take joint vectors in
    ``joint_names`` order, not SDK motor order or USD traversal order.
    step() returns ``(raw_action, position_target)`` as independent float32
    vectors of length 29. No joint-limit clipping or physical actuation occurs.
    Calls are synchronous and must be serialized by the caller.
    """

    def __init__(self, policy_dir):
        self.policy_dir = Path(policy_dir).resolve()
        self.policy_path = self.policy_dir / "exported" / "policy.onnx"
        self.config_path = self.policy_dir / "params" / "deploy.yaml"
        text = _exact_file(self.config_path, CONFIG_SHA256).decode("utf-8")
        _exact_file(self.policy_path, POLICY_SHA256)
        mapping = _array(text, "joint_ids_map", 29)
        if sorted(mapping.tolist()) != list(range(29)):
            raise ValueError("joint_ids_map must be a permutation of 0..28")
        self.joint_ids_map = _readonly(mapping.astype(np.int64))
        self.sdk_joint_names = SDK_JOINT_NAMES
        self.joint_names = tuple(SDK_JOINT_NAMES[i] for i in self.joint_ids_map)
        self.default_positions = _readonly(_array(text, "default_joint_pos", 29))
        self.step_dt = _scalar(text, "step_dt")
        if self.step_dt != 0.02:
            raise ValueError("Unsupported policy control interval")

        # Upstream deploy/include/FSM/State_RLBase.h::enter assigns gain[i]
        # directly to motor_cmd[i]. State_RLBase.cpp::run maps action[i] via
        # joint_ids_map[i]. Therefore gains, unlike defaults/actions, need this
        # SDK-to-policy reordering. SDK names come from UNITREE_G1_29DOF_CFG.
        self.kp = _readonly(_array(text, "stiffness", 29)[self.joint_ids_map])
        self.kd = _readonly(_array(text, "damping", 29)[self.joint_ids_map])
        self.command_limits = _readonly(np.stack([
            _array(text, name, 2, indent=6) for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
        ]))
        actions = text.split("\nactions:\n", 1)[1].split("\nobservations:\n", 1)[0]
        self.action_scale = _readonly(_array(actions, "scale", 29, indent=4))
        self.action_offset = _readonly(_array(actions, "offset", 29, indent=4))
        if not np.array_equal(self.action_offset, self.default_positions):
            raise ValueError("Expected action offset to match default positions")

        observations = text.split("\nobservations:\n", 1)[1]
        headers = list(re.finditer(r"^  ([a-z_]+):[ \t]*$", observations, re.M))
        if [m.group(1) for m in headers] != [name for name, _ in TERM_DIMENSIONS]:
            raise ValueError("Unsupported observation term order")
        self.history_length = 5
        self.observation_slices = {}
        self._scales = {}
        start = 0
        for i, ((name, size), match) in enumerate(zip(TERM_DIMENSIONS, headers)):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(observations)
            block = observations[match.end():end]
            if _scalar(block, "history_length", indent=4) != self.history_length:
                raise ValueError("Unsupported history length")
            self._scales[name] = _readonly(_array(block, "scale", size, indent=4))
            self.observation_slices[name] = slice(start, start + size * self.history_length)
            start += size * self.history_length
        self.input_size = start
        self.output_size = len(self.joint_names)
        if self.input_size != 480 or self.output_size != 29:
            raise ValueError("Unsupported observation/action dimensions")
        cv2.ocl.setUseOpenCL(False)
        self._net = cv2.dnn.readNetFromONNX(str(self.policy_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._histories = None
        self._last_action = np.zeros(29, dtype=np.float32)
        self._last_observation = None

    @property
    def last_action(self):
        return self._last_action.copy()

    @property
    def last_observation(self):
        return None if self._last_observation is None else self._last_observation.copy()

    def _terms(self, ang_vel, projected_gravity, command, joint_positions, joint_velocities, previous_action):
        # Validate every input before constructing/committing a new history.
        angular = _vector(ang_vel, 3, "ang_vel")
        gravity = _vector(projected_gravity, 3, "projected_gravity")
        commands = _vector(command, 3, "command")
        positions = _vector(joint_positions, 29, "joint_positions")
        velocities = _vector(joint_velocities, 29, "joint_velocities")
        # Matches upstream velocity_commands observation's range clamp.
        commands = np.clip(commands, self.command_limits[:, 0], self.command_limits[:, 1])
        raw = (angular, gravity, commands, positions - self.default_positions, velocities, previous_action)
        scaled = {name: values * self._scales[name] for (name, _), values in zip(TERM_DIMENSIONS, raw)}
        if not all(np.isfinite(value).all() for value in scaled.values()):
            raise ValueError("Observation scaling produced non-finite values")
        return scaled

    def _flatten(self, histories):
        # Upstream use_gym_history=false: concatenate all five frames of the
        # first term, then all five of the next. Oldest frame comes first.
        return np.ascontiguousarray(np.concatenate([histories[name].reshape(-1) for name, _ in TERM_DIMENSIONS]), dtype=np.float32)

    def reset(self, ang_vel, projected_gravity, command, joint_positions, joint_velocities):
        zero_action = np.zeros(29, dtype=np.float32)
        terms = self._terms(ang_vel, projected_gravity, command, joint_positions, joint_velocities, zero_action)
        histories = {name: np.tile(values, (self.history_length, 1)) for name, values in terms.items()}
        self._last_observation = self._flatten(histories)
        self._histories = histories
        self._last_action = zero_action

    def step(self, ang_vel, projected_gravity, command, joint_positions, joint_velocities):
        if self._histories is None:
            raise RuntimeError("Call reset() before step()")
        terms = self._terms(ang_vel, projected_gravity, command, joint_positions, joint_velocities, self._last_action)
        histories = {name: np.concatenate((self._histories[name][1:], values[None, :]), axis=0)
                     for name, values in terms.items()}
        observation = self._flatten(histories)
        self._net.setInput(observation.reshape(1, self.input_size))
        output = np.asarray(self._net.forward(), dtype=np.float32)
        if output.shape != (1, self.output_size) or not np.isfinite(output).all():
            raise RuntimeError(f"Policy returned invalid output: shape={output.shape}")
        action = output[0].copy()
        target = action * self.action_scale + self.action_offset
        if not np.isfinite(target).all():
            raise RuntimeError("Policy position targets are not finite")
        # Inference or validation failure leaves the previous histories intact.
        self._histories = histories
        self._last_observation = observation
        self._last_action = action
        return action.copy(), target.copy()


def self_test(policy_dir, joints_json=None, iterations=100):
    """Validate layout/state handling and time CPU inference, without physics."""
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    policy = G1VelocityPolicy(policy_dir)
    zeros3, zeros29 = np.zeros(3, np.float32), np.zeros(29, np.float32)
    gravity = np.array([0, 0, -1], np.float32)
    q = policy.default_positions.copy()
    policy.reset(zeros3, gravity, zeros3, q, zeros29)
    checks = {
        "input_shape_480": policy.last_observation.shape == (480,),
        "reset_gravity_history": bool(np.array_equal(policy.last_observation[15:30], np.tile(gravity, 5))),
        "reset_last_action_zero": bool(np.all(policy.last_observation[335:480] == 0)),
        "gain_reorder_waist_yaw": float(policy.kp[policy.joint_names.index("waist_yaw_joint")]) == 200.0,
        "gain_reorder_left_shoulder": float(policy.kd[policy.joint_names.index("left_shoulder_pitch_joint")]) == 10.0,
    }
    cmd = np.array([0.2, 0, 0], np.float32)
    first_action, first_target = policy.step(zeros3, gravity, cmd, q, zeros29)
    checks["command_fifo_oldest_to_newest"] = bool(np.array_equal(
        policy.last_observation[30:45], np.concatenate((np.zeros(12, np.float32), cmd))))
    checks["target_scaling"] = bool(np.allclose(first_target, first_action * 0.25 + q))
    policy.step(zeros3, gravity, cmd, q, zeros29)
    checks["previous_raw_action_in_observation"] = bool(np.array_equal(policy.last_observation[-29:], first_action))
    before = policy.last_observation
    invalid = q.copy()
    invalid[0] = np.nan
    try:
        policy.step(zeros3, gravity, cmd, invalid, zeros29)
        checks["invalid_input_does_not_change_history"] = False
    except ValueError:
        checks["invalid_input_does_not_change_history"] = bool(np.array_equal(before, policy.last_observation))
    policy.reset(zeros3, gravity, zeros3, q, zeros29)
    checks["reset_clears_prior_action"] = bool(np.all(policy.last_action == 0) and np.all(policy.last_observation[-145:] == 0))
    matches = None
    if joints_json is not None:
        joints = json.loads(Path(joints_json).read_text(encoding="utf-8-sig"))
        names = [j["name"] for j in joints if j["type"] == "PhysicsRevoluteJoint"]
        missing = [name for name in policy.joint_names if names.count(name) != 1]
        checks["all_29_names_unique_in_usd"] = not missing
        matches = {"policy_joints": 29, "usd_revolute_joints": len(names), "missing_or_duplicate": missing}
    for _ in range(10):
        policy.step(zeros3, gravity, cmd, q, zeros29)
    durations = []
    finite = True
    for _ in range(iterations):
        start = time.perf_counter()
        raw, target = policy.step(zeros3, gravity, cmd, q, zeros29)
        durations.append((time.perf_counter() - start) * 1000)
        finite = finite and bool(np.isfinite(raw).all() and np.isfinite(target).all())
    checks["finite_outputs_all_iterations"] = finite
    return {
        "passed": all(checks.values()), "checks": checks, "joint_name_match": matches,
        "source_commit": SOURCE_COMMIT, "onnx_sha256": POLICY_SHA256, "config_sha256": CONFIG_SHA256,
        "input_shape": [1, policy.input_size], "output_shape": [1, policy.output_size],
        "backend": "OpenCV DNN / CPU", "opencv_version": cv2.__version__,
        "iterations": iterations, "cpu_ms": {"median": float(np.median(durations)), "p95": float(np.percentile(durations, 95)), "max": max(durations)},
        "benchmark_inputs": "synthetic standing state, 0.2m/s command; no physics feedback",
        "robot_connected": False, "walking_validated": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--policy-dir", type=Path, default=Path(__file__).resolve().parent / "policies/unitree_g1_29dof_velocity_v0")
    parser.add_argument("--joints-json", type=Path)
    parser.add_argument("--iterations", type=int, default=100)
    arguments = parser.parse_args()
    report = self_test(arguments.policy_dir, arguments.joints_json, arguments.iterations)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)
