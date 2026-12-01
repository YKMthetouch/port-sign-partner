"""Closed task-plan schema: proposals are data until a human accepts them.

No SDK, camera, model, network or filesystem side effects are implemented here.
The original instruction is a bounded audit/display string, never executable
code or authority to add operations to the fixed handsign-support workflow.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import re
import uuid

from signal_catalog import PERSONAS, VOICES, SPEECH_RATES, DEFAULT_VOICE

SUPPORTED_SIGNALS = ("CALL", "DONE")
PLAN_SECONDS = 120.0
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


def validate_plan(*, session_id, task="handsign_support", persona="standard",
                  signals=None, instruction="", voice=DEFAULT_VOICE, speech_rate="normal"):
    if not isinstance(session_id, str) or not _ID.fullmatch(session_id):
        raise ValueError("A current session_id is required")
    if task != "handsign_support":
        raise ValueError("Only handsign_support is implemented; hazard prediction, transport and custom motion are unsupported")
    if not isinstance(persona, str) or persona not in PERSONAS:
        raise ValueError("persona must be standard, gentle or kansai")
    validate_voice(voice, speech_rate)
    if signals is None:
        signals = list(SUPPORTED_SIGNALS)
    if (not isinstance(signals, list) or not 1 <= len(signals) <= 2
            or any(not isinstance(item, str) or item not in SUPPORTED_SIGNALS for item in signals)
            or len(set(signals)) != len(signals)):
        raise ValueError("signals must be a nonempty unique subset of CALL and DONE")
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 1000:
        raise ValueError("instruction must contain 1..1000 characters")
    if any(ord(char) < 32 and char not in "\n\t" for char in instruction):
        raise ValueError("instruction contains unsupported control characters")
    return {"session_id": session_id, "task": task, "persona": persona,
            "voice": voice, "speech_rate": speech_rate,
            "signals": [item for item in SUPPORTED_SIGNALS if item in signals],
            "instruction": instruction.strip()}


def validate_voice(voice, speech_rate):
    if not isinstance(voice, str) or voice not in VOICES:
        raise ValueError("Unsupported voice")
    if not isinstance(speech_rate, str) or speech_rate not in SPEECH_RATES:
        raise ValueError("Unsupported speech rate")


def _time(now):
    if type(now) not in (int, float) or not math.isfinite(now):
        raise ValueError("now must be finite")
    return float(now)


def public_plan(value):
    """Return only fixed public fields, including explicitly untrusted text."""
    if not isinstance(value, dict):
        return None
    return deepcopy({key: value[key] for key in (
        "plan_id", "session_id", "task", "persona", "voice", "speech_rate", "signals", "instruction",
        "source", "status", "created_at", "expires_at", "decided_at",
        "applied_session_id", "steps", "reason", "instruction_is_untrusted_data",
        "camera_started", "robot_commands_sent") if key in value})


class TaskPlans:
    def __init__(self):
        self.current = None
        self._seen = OrderedDict()

    def snapshot(self, now):
        now = _time(now)
        result = public_plan(self.current)
        if result and result["status"] == "pending" and now >= result["expires_at"]:
            result.update(status="expired", reason="approval_deadline")
        return result

    def propose(self, *, now, source="agent", **fields):
        now = _time(now)
        if source not in ("agent", "manual"):
            raise ValueError("Unsupported proposal source")
        definition = validate_plan(**fields)
        fingerprint = hashlib.sha256(json.dumps({**definition, "source": source}, sort_keys=True,
            ensure_ascii=False).encode("utf-8")).hexdigest()
        if fingerprint in self._seen:
            # Retries never create a new proposal or extend an approval lease.
            previous = public_plan(self._seen[fingerprint])
            if previous["status"] == "pending" and now >= previous["expires_at"]:
                previous.update(status="expired", reason="approval_deadline")
            return previous, False
        current = self.snapshot(now)
        if current and current["status"] == "pending":
            raise ValueError("A plan is awaiting human review; resolve it before proposing another")
        plan = {**definition, "plan_id": str(uuid.uuid4()), "source": source,
                "status": "pending", "created_at": now, "expires_at": now + PLAN_SECONDS,
                "decided_at": None, "applied_session_id": None, "reason": None,
                "instruction_is_untrusted_data": True, "camera_started": False,
                "robot_commands_sent": False,
                "steps": ["人が作業内容と対象の姿勢を確認する",
                          "操作者がPCカメラを開始して合図を待つ",
                          "認識した合図を復唱し、人が確認する",
                          "作業開始を案内し、登録動作で姿勢を返して腕を戻す",
                          "人が動作の結果を確認する"]}
        self.current = plan
        self._seen[fingerprint] = plan
        while len(self._seen) > 128:
            self._seen.popitem(last=False)
        return public_plan(plan), True

    def require_pending(self, plan_id, session_id, now):
        plan = self.snapshot(now)
        if not plan or plan["plan_id"] != plan_id or plan["session_id"] != session_id:
            raise ValueError("Stale task plan; review the current plan")
        if plan["status"] != "pending":
            raise ValueError("This task plan is no longer awaiting approval")
        return plan

    def decide(self, accepted, plan_id, session_id, *, now, applied_session_id=None):
        if type(accepted) is not bool:
            raise ValueError("accepted must be a boolean")
        self.require_pending(plan_id, session_id, now)
        if accepted and (not isinstance(applied_session_id, str) or not _ID.fullmatch(applied_session_id)):
            raise ValueError("Accepted plans require the resulting session identity")
        self.current.update(status="accepted" if accepted else "rejected", decided_at=_time(now),
                            applied_session_id=applied_session_id, reason="human_accepted" if accepted else "human_rejected")
        return self.snapshot(now)

    def invalidate(self, reason, now):
        if self.current and self.snapshot(now)["status"] == "pending":
            self.current.update(status="rejected", reason=reason, decided_at=_time(now))
