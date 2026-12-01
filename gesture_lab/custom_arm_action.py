"""G1 registered custom-action RPC contract, with an injected transport.

No SDK import, DDS initialization, joint command, policy deployment or network
operation occurs on import or construction. The caller owns the live transport,
operator authorization, action review, state freshness and physical supervision.
Reference: notes/custom_arm_api/CONTRACT.txt (pinned official C++ G1 SDK).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Callable, Iterable

ARM_SERVICE_NAME = "arm"
ARM_API_VERSION = "1.0.0.14"
GET_ACTION_LIST = 7107
EXECUTE_CUSTOM_ACTION = 7108
STOP_CUSTOM_ACTION = 7113
ACTION_STATE_TOPIC = "rt/arm/action/state"
MAX_JSON_BYTES = 256 * 1024
MAX_NAME_BYTES = 512


def _name(value):
    if (not isinstance(value, str) or not value or not value.strip()
            or len(value.encode("utf-8")) > MAX_NAME_BYTES
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError("Expected a nonempty registered action name without control characters")
    return value


def _decode(payload):
    if isinstance(payload, bytes):
        if len(payload) > MAX_JSON_BYTES:
            raise ValueError("Arm response exceeds local JSON size bound")
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_BYTES:
            raise ValueError("Arm response exceeds local JSON size bound")
        def invalid(value):
            raise ValueError("Non-finite JSON number is not accepted")
        payload = json.loads(payload, parse_constant=invalid)
    return payload


@dataclass(frozen=True)
class RegisteredCustomAction:
    name: str
    duration_seconds: float


@dataclass(frozen=True)
class ArmActionInventory:
    presets: tuple[dict, ...]
    custom_actions: tuple[RegisteredCustomAction, ...]

    @property
    def custom_by_name(self):
        return {item.name: item for item in self.custom_actions}


def parse_action_inventory(payload) -> ArmActionInventory:
    """Parse the two lists observed from this G1, without authorizing their use."""
    payload = _decode(payload)
    if not isinstance(payload, list) or len(payload) != 2 or not all(isinstance(x, list) for x in payload):
        raise ValueError("Expected [preset_actions, registered_custom_actions]")
    presets, customs = payload
    if len(presets) > 1024 or len(customs) > 1024:
        raise ValueError("Action inventory exceeds local item bound")
    ids, preset_rows = set(), []
    for row in presets:
        if not isinstance(row, dict) or type(row.get("id")) is not int:
            raise ValueError("Preset action must contain an integer id")
        _name(row.get("name"))
        if row["id"] in ids:
            raise ValueError("Duplicate preset action id")
        ids.add(row["id"])
        preset_rows.append(dict(row))
    names, custom_rows = set(), []
    for row in customs:
        if not isinstance(row, dict):
            raise ValueError("Invalid custom action entry")
        name, duration = _name(row.get("name")), row.get("time")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Custom action must contain a finite positive reported duration")
        if name in names:
            raise ValueError("Duplicate custom action name")
        names.add(name)
        custom_rows.append(RegisteredCustomAction(name, float(duration)))
    return ArmActionInventory(tuple(preset_rows), tuple(custom_rows))


@dataclass(frozen=True)
class ArmActionState:
    action_id: int
    name: str
    holding: bool

    def is_custom(self, expected_name=None):
        return self.action_id == 100 and (expected_name is None or self.name == expected_name)


def parse_action_state(payload) -> ArmActionState:
    """Decode state only; this does not prove freshness, completion or safety."""
    payload = _decode(payload)
    if (not isinstance(payload, dict) or type(payload.get("id")) is not int
            or type(payload.get("holding")) is not bool):
        raise ValueError("Expected arm state JSON with integer id and boolean holding")
    return ArmActionState(payload["id"], _name(payload.get("name")), payload["holding"])


class CustomArmActionClient:
    """Small high-level RPC adapter; custom names are denied unless allowlisted.

    An allowlist limits addressing; it is not proof that a motion is suitable for
    the current person, firmware, posture or surroundings. GetActionList never
    populates this allowlist automatically. StopCustomAction is not an E-stop.
    """

    def __init__(self, rpc_call: Callable[[int, str], tuple[int, str]], *, allowed_names: Iterable[str] = ()):
        if not callable(rpc_call):
            raise TypeError("rpc_call must be callable")
        if isinstance(allowed_names, (str, bytes)):
            raise TypeError("allowed_names must be an iterable of complete action names")
        self._rpc_call = rpc_call
        self.allowed_names = frozenset(_name(name) for name in allowed_names)

    @classmethod
    def from_sdk(cls, existing_arm_client, *, allowed_names=()):
        """Adapt an already initialized G1 arm client; no constructor/Init call.

        _RegistApi only updates the existing Python SDK's local API table. It
        does not register a new motion on the robot or send a request.
        """
        rpc_call = getattr(existing_arm_client, "_Call", None)
        register = getattr(existing_arm_client, "_RegistApi", None)
        if not callable(rpc_call) or not callable(register):
            raise TypeError("Expected an initialized SDK arm client with _Call and _RegistApi")
        adapter = cls(rpc_call, allowed_names=allowed_names)
        for api_id in (GET_ACTION_LIST, EXECUTE_CUSTOM_ACTION, STOP_CUSTOM_ACTION):
            register(api_id, 0)
        return adapter

    def _call(self, api_id, parameter):
        response = self._rpc_call(api_id, parameter)
        if not isinstance(response, (tuple, list)) or len(response) != 2 or type(response[0]) is not int:
            raise ValueError("RPC transport must return (integer code, response data)")
        return response

    def ExecuteCustomAction(self, action_name: str):
        name = _name(action_name)
        if name not in self.allowed_names:
            raise ValueError("Custom action name is not in the explicit allowlist")
        parameter = json.dumps({"action_name": name}, ensure_ascii=False, separators=(",", ":"))
        code, _ = self._call(EXECUTE_CUSTOM_ACTION, parameter)
        return code

    def StopCustomAction(self):
        # C++ G1 StopCustomAction sends a default-constructed, empty string.
        code, _ = self._call(STOP_CUSTOM_ACTION, "")
        return code

    def GetActionList(self):
        code, payload = self._call(GET_ACTION_LIST, "")
        return (code, None) if code != 0 else (code, parse_action_inventory(payload))
