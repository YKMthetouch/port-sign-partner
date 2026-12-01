"""Pure, bounded G1 arm-SDK packet and observation contract.

This module imports no SDK, opens no transport and makes no mode changes. It is
an arm-only candidate, not a firmware compatibility or physical safety verdict.
Sources and interpretation: notes/custom_arm_api/ARM_SDK_CONTRACT.txt.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import struct

TOPIC = "rt/arm_sdk"
STATE_TOPIC = "rt/lowstate"
CONTRACT = "g1_arm_sdk/v1"
MOTOR_COUNT = 35
WEIGHT_INDEX = 29
CONTROL_HZ = 50
KP = 60.0
KD = 1.5
MAX_STATE_AGE_S = 0.1
UINT32_MAX = 0xFFFFFFFF
_MOTOR_FIELDS = {"mode", "q", "dq", "tau", "kp", "kd", "reserve"}
_PACKET_FIELDS = {"contract", "profile", "topic", "mode_pr", "mode_machine", "motor_cmd", "reserve", "crc"}
_STATE_FIELDS = {"tick", "mode_machine", "mode_pr", "motor_count", "q", "dq", "tau_est", "crc_valid"}


class ContractError(ValueError):
    pass


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ContractError(f"{name}: finite numeric value required")
    return float(value)


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ContractError(f"{name}: integer in {low}..{high} required")
    return value


def _time(value, name):
    value = _number(value, name)
    if value < 0:
        raise ContractError(f"{name}: negative monotonic time")
    return value


def _vector(value, count, name):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ContractError(f"{name}: expected exactly {count} values")
    return tuple(_number(x, name) for x in value)


@dataclass(frozen=True)
class ArmProfile:
    name: str
    sdk_indices: tuple[int, ...]
    joint_names: tuple[str, ...]
    limits: tuple[tuple[float, float], ...]
    torque_limits: tuple[float, ...]
    kp: float = KP
    kd: float = KD
    hz: int = CONTROL_HZ


_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
_LEFT_LIMITS = ((-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618),
                (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443))
_RIGHT_LIMITS = (_LEFT_LIMITS[0], (-2.2515, 1.5882), *_LEFT_LIMITS[2:])


def _make_profile(name, count):
    indices = tuple(range(15, 15 + count)) + tuple(range(22, 22 + count))
    names = tuple(f"{side}_{part}_joint" for side in ("left", "right") for part in _PARTS[:count])
    torques = ((25.0,) * 5 + (5.0,) * 2)[:count] * 2
    return ArmProfile(name, indices, names, _LEFT_LIMITS[:count] + _RIGHT_LIMITS[:count], torques)


PROFILES = {"g1_29_arms14": _make_profile("g1_29_arms14", 7),
            "g1_23_arms10": _make_profile("g1_23_arms10", 5)}


def get_profile(name):
    if type(name) is not str or name not in PROFILES:
        raise ContractError("Explicit g1_29_arms14 or g1_23_arms10 profile required; no automatic DOF inference")
    return PROFILES[name]


def _profile(profile):
    if not isinstance(profile, ArmProfile) or profile != get_profile(profile.name):
        raise ContractError("Unreviewed arm profile")
    return profile


def validate_targets(profile, targets, *, margin=0.0):
    profile = _profile(profile)
    margin = _number(margin, "margin")
    if margin < 0:
        raise ContractError("Negative joint-limit margin")
    values = _vector(targets, len(profile.sdk_indices), "targets")
    for name, q, (low, high) in zip(profile.joint_names, values, profile.limits):
        if not low + margin <= q <= high - margin:
            raise ContractError(f"Joint outside reviewed model range: {name}")
    return values


def validate_target_step(previous, target, dt, *, max_speed=0.5):
    """Reject a step above the project command-rate bound; never silently clip."""
    if not isinstance(previous, (list, tuple)) or not previous:
        raise ContractError("Previous targets required")
    a, b = _vector(previous, len(previous), "previous"), _vector(target, len(previous), "target")
    dt, speed = _number(dt, "dt"), _number(max_speed, "max_speed")
    if not 0 < dt <= 0.1 or not 0 < speed <= 0.5:
        raise ContractError("Target rate check requires dt in (0,.1] and max_speed in (0,.5]")
    if any(abs(x-y) > speed * dt + 1e-9 for x, y in zip(a, b)):
        raise ContractError("Target step exceeds command velocity bound")
    return b


@dataclass(frozen=True)
class StateSample:
    profile_name: str
    tick: int
    mode_machine: int
    mode_pr: int
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tau_est: tuple[float, ...]
    received_at: float
    sequence: int
    max_age_s: float


class LowStateGuard:
    """A session-local gate. Invalid data invalidates the session; no auto-reset.

    Tick units are not assumed. Forward uint32 rollover is accepted. Duplicate
    ticks do not refresh receipt time. Plausibility thresholds below are local
    screening bounds, not manufacturer limits or a physical motion approval.
    """
    def __init__(self, profile, max_age_s=MAX_STATE_AGE_S):
        self.profile = _profile(profile)
        self.max_age_s = _number(max_age_s, "max_age_s")
        if not 0 < self.max_age_s <= MAX_STATE_AGE_S:
            raise ContractError("State age bound must be in (0,.1]")
        self.sample = None
        self.invalidated = False
        self.reason = None
        self.observed_count = 0
        self._last_receipt = None

    def invalidate(self, reason):
        self.invalidated, self.reason = True, str(reason)

    def observe(self, snapshot, received_at):
        if self.invalidated:
            raise ContractError("State session invalidated; create a new guarded session")
        try:
            return self._observe(snapshot, received_at)
        except (ValueError, TypeError, OverflowError) as error:
            self.invalidate(error)
            raise ContractError(str(error)) from error

    def _observe(self, snapshot, received_at):
        receipt = _time(received_at, "received_at")
        if self._last_receipt is not None and receipt < self._last_receipt:
            raise ContractError("Receipt clock moved backwards")
        if not isinstance(snapshot, dict) or set(snapshot) != _STATE_FIELDS:
            raise ContractError("Unexpected state fields")
        if snapshot["crc_valid"] is not True:
            raise ContractError("LowState CRC was not verified")
        _integer(snapshot["motor_count"], MOTOR_COUNT, MOTOR_COUNT, "motor_count")
        tick = _integer(snapshot["tick"], 0, UINT32_MAX, "tick")
        mode_machine = _integer(snapshot["mode_machine"], 0, 255, "mode_machine")
        mode_pr = _integer(snapshot["mode_pr"], 0, 1, "mode_pr")
        count = len(self.profile.sdk_indices)
        q = _vector(snapshot["q"], count, "q")
        dq = _vector(snapshot["dq"], count, "dq")
        tau = _vector(snapshot["tau_est"], count, "tau_est")
        for value, (low, high) in zip(q, self.profile.limits):
            if not low - .05 <= value <= high + .05:
                raise ContractError("Measured arm position outside plausible model range")
        if any(abs(value) > 12 for value in dq):
            raise ContractError("Measured arm velocity outside local plausibility bound")
        if any(abs(value) > 2 * limit for value, limit in zip(tau, self.profile.torque_limits)):
            raise ContractError("Measured arm torque outside local plausibility bound")
        if self.sample is not None:
            if (mode_machine, mode_pr) != (self.sample.mode_machine, self.sample.mode_pr):
                raise ContractError("Robot mode changed during guarded session")
            delta = (tick - self.sample.tick) & UINT32_MAX
            if delta == 0:
                self._last_receipt = receipt
                return False
            if delta >= 0x80000000:
                raise ContractError("Robot tick moved backwards/restarted")
        self.observed_count += 1
        self.sample = StateSample(self.profile.name, tick, mode_machine, mode_pr, q, dq, tau,
                                  receipt, self.observed_count, self.max_age_s)
        self._last_receipt = receipt
        return True

    def require_fresh(self, now):
        if self.invalidated or self.sample is None:
            raise ContractError("No valid state session")
        _fresh(self.sample, now)
        return self.sample


def _fresh(sample, now):
    if not isinstance(sample, StateSample):
        raise ContractError("Validated StateSample required")
    age = _time(now, "now") - _time(sample.received_at, "received_at")
    if not 0 <= age <= sample.max_age_s or not 0 < sample.max_age_s <= MAX_STATE_AGE_S:
        raise ContractError("LowState is stale or from the future")


def extract_low_state(message, profile, *, crc_checker):
    """Convert an already received HG message, reading active motor values only.

    CRC calculation necessarily covers the complete official message. Motor
    measurements outside the explicit profile are never used for DOF inference.
    The caller stamps local monotonic time on actual receive, not robot time.
    """
    profile = _profile(profile)
    if not callable(crc_checker):
        raise ContractError("Explicit LowState CRC checker required")
    if len(message.motor_state) != MOTOR_COUNT:
        raise ContractError("Wrong HG motor slot count")
    expected = _integer(crc_checker(message), 0, UINT32_MAX, "calculated state CRC")
    stored = _integer(message.crc, 0, UINT32_MAX, "stored state CRC")
    return {"tick": message.tick, "mode_machine": message.mode_machine, "mode_pr": message.mode_pr,
            "motor_count": len(message.motor_state),
            "q": [message.motor_state[i].q for i in profile.sdk_indices],
            "dq": [message.motor_state[i].dq for i in profile.sdk_indices],
            "tau_est": [message.motor_state[i].tau_est for i in profile.sdk_indices],
            "crc_valid": expected == stored}


def _zero_motor():
    return {"mode": 0, "q": 0.0, "dq": 0.0, "tau": 0.0, "kp": 0.0, "kd": 0.0, "reserve": 0}


def build_packet(profile, targets, weight, state, now, *, controller_condition_verified=False):
    """Prepare a packet only. Caller must also check guard validity every cycle."""
    profile = _profile(profile)
    values = validate_targets(profile, targets)
    _fresh(state, now)
    if state.profile_name != profile.name:
        raise ContractError("State and command profiles differ")
    weight = _number(weight, "weight")
    if not 0 <= weight <= 1:
        raise ContractError("Weight outside [0,1]")
    if weight > 0 and controller_condition_verified is not True:
        raise ContractError("Controller condition verification is required before arm weight > 0")
    motors = [_zero_motor() for _ in range(MOTOR_COUNT)]
    for index, q in zip(profile.sdk_indices, values):
        motors[index].update(q=q, kp=KP, kd=KD)
    motors[WEIGHT_INDEX]["q"] = weight
    packet = {"contract": CONTRACT, "profile": profile.name, "topic": TOPIC,
              "mode_pr": 0, "mode_machine": state.mode_machine, "motor_cmd": motors,
              "reserve": [0, 0, 0, 0], "crc": 0}
    validate_packet(packet)
    return packet


def validate_packet(packet):
    if not isinstance(packet, dict) or set(packet) != _PACKET_FIELDS:
        raise ContractError("Unexpected packet fields")
    if packet["contract"] != CONTRACT or packet["topic"] != TOPIC:
        raise ContractError("Only the reviewed arm-SDK topic/contract is supported")
    profile = get_profile(packet["profile"])
    _integer(packet["mode_pr"], 0, 0, "mode_pr")
    _integer(packet["mode_machine"], 0, 255, "mode_machine")
    _integer(packet["crc"], 0, 0, "crc placeholder")
    if not isinstance(packet["reserve"], list) or len(packet["reserve"]) != 4:
        raise ContractError("Invalid reserved words")
    for value in packet["reserve"]:
        _integer(value, 0, 0, "reserved word")
    motors = packet["motor_cmd"]
    if not isinstance(motors, list) or len(motors) != MOTOR_COUNT:
        raise ContractError("Exactly 35 HG motor slots required")
    active = set(profile.sdk_indices)
    for index, motor in enumerate(motors):
        if not isinstance(motor, dict) or set(motor) != _MOTOR_FIELDS:
            raise ContractError("Unexpected motor command fields")
        _integer(motor["mode"], 0, 0, "motor mode")
        _integer(motor["reserve"], 0, 0, "motor reserve")
        for field in ("q", "dq", "tau", "kp", "kd"):
            _number(motor[field], field)
        if index in active:
            if motor["dq"] != 0 or motor["tau"] != 0 or motor["kp"] != KP or motor["kd"] != KD:
                raise ContractError("Only fixed 60/1.5 PD, dq=0 and tau=0 arm commands are supported")
        elif index == WEIGHT_INDEX:
            if not 0 <= motor["q"] <= 1 or any(motor[field] != 0 for field in ("dq", "tau", "kp", "kd")):
                raise ContractError("Weight slot may contain only q in [0,1]")
        elif motor != _zero_motor():
            raise ContractError("Non-arm motor slots must stay exactly zero")
    validate_targets(profile, [motors[i]["q"] for i in profile.sdk_indices])
    return profile


def build_release_packet(previous_packet, weight):
    """Retain the last target and only reduce authority; never start new motion.

    This is permitted for bounded release when telemetry is unavailable. It does
    not establish that the robot received it or that the arms physically stopped.
    The backend must bound fade duration and eventually transmit weight=0.
    """
    validate_packet(previous_packet)
    weight = _number(weight, "release weight")
    if not 0 <= weight <= previous_packet["motor_cmd"][WEIGHT_INDEX]["q"]:
        raise ContractError("Release weight must be nonnegative and non-increasing")
    packet = deepcopy(previous_packet)
    packet["motor_cmd"][WEIGHT_INDEX]["q"] = weight
    return packet


def packet_crc(packet):
    """Official HG C-layout CRC, independent of DDS CDR serialization."""
    validate_packet(packet)
    values = [packet["mode_pr"], packet["mode_machine"]]
    for motor in packet["motor_cmd"]:
        values.extend(motor[field] for field in ("mode", "q", "dq", "tau", "kp", "kd", "reserve"))
    values.extend(packet["reserve"])
    values.append(0)
    data = struct.pack('<2B2x' + 'B3x5fI' * MOTOR_COUNT + '5I', *values)
    crc = UINT32_MAX
    for word, in struct.iter_unpack('<I', data[:-4]):
        bit = 1 << 31
        for _ in range(32):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & UINT32_MAX
            if word & bit:
                crc ^= 0x04C11DB7
            bit >>= 1
    return crc


def sdk_message_from_packet(packet, *, message_factory, crc_calculator):
    """Use explicitly supplied SDK data factory/CRC; no SDK init or publishing."""
    profile = validate_packet(packet)
    if not callable(message_factory) or not callable(crc_calculator):
        raise ContractError("Explicit SDK data factory and CRC function required")
    message = message_factory()
    if len(message.motor_cmd) != MOTOR_COUNT:
        raise ContractError("SDK message layout differs")
    message.mode_pr, message.mode_machine = packet["mode_pr"], packet["mode_machine"]
    for index in (*profile.sdk_indices, WEIGHT_INDEX):
        for field, value in packet["motor_cmd"][index].items():
            setattr(message.motor_cmd[index], field, value)
    active = {*profile.sdk_indices, WEIGHT_INDEX}
    for index, motor in enumerate(message.motor_cmd):
        if index not in active and any(getattr(motor, field) != value for field, value in _zero_motor().items()):
            raise ContractError("SDK factory produced nonzero non-arm fields")
    if list(message.reserve) != [0, 0, 0, 0]:
        raise ContractError("SDK factory produced nonzero reserved fields")
    calculated = _integer(crc_calculator(message), 0, UINT32_MAX, "SDK CRC")
    if calculated != packet_crc(packet):
        raise ContractError("SDK CRC does not match the pinned HG wire contract")
    message.crc = calculated
    return message
