"""Narrow dimOS tool boundary for the existing hand-sign workflow.

The operator selects manual confirmation or direct observed-hand-sign mode.
These agent tools cannot confirm, submit observations or control devices.
Reading these tools does not count as a browser heartbeat or advance Session.
No dimOS package, camera library, robot SDK or network transport is imported.
"""
from __future__ import annotations

import math
import re

from signal_catalog import get_signal_catalog, PERSONAS, VOICES, SPEECH_RATES, DEFAULT_VOICE
from gesture_core import LABELS
from session import PRE_MOTION
from task_plans import public_plan, SUPPORTED_SIGNALS


_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_REASON = re.compile(r"[a-z_]{1,64}\Z")
_OPERATIONS = {"speak", "play_audio", "gesture", "release"}
_PHASES = PRE_MOTION | {"idle", "gesture_pending", "holding", "release_pending", "completed", "cancelled", "failed", "stopped"}
_EVENT_KINDS = {"gate_event", "rpc_requested", "request_sent", "response_received", "workflow_cancelled", "workflow_failed", "workflow_completed", "human_confirmation", "human_result_review", "confirmation_ignored", "rpc_response_ignored", "bridge_error", "session_stopped", "direct_handsign_ready"}


def _identifier(value):
    return value if isinstance(value, str) and _IDENTIFIER.fullmatch(value) else None


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _reason(value):
    return value if isinstance(value, str) and _REASON.fullmatch(value) else "detail_withheld"


def _response(value):
    if not isinstance(value, dict):
        return None
    return {"request_id": _identifier(value.get("request_id")),
            "operation": value.get("operation") if value.get("operation") in _OPERATIONS else None,
            "status": value.get("status") if value.get("status") in {"ok", "error", "expired"} else "unknown",
            "code": value.get("code") if type(value.get("code")) is int else None,
            "api_called": value.get("api_called") is True,
            "physical_motion_completed": False,
            "audio_playback_completed": False}


def _event(event):
    """Whitelist metadata; never expose raw requests, errors or audio contents."""
    result = {"event_id": _identifier(event.get("event_id")),
              "session_id": _identifier(event.get("session_id")),
              "proposal_id": _identifier(event.get("proposal_id")),
              "kind": event.get("kind") if event.get("kind") in _EVENT_KINDS else "unknown",
              "at_monotonic": _number(event.get("at")),
              "physical_motion_completed": False}
    if "reason" in event:
        result["reason"] = _reason(event["reason"])
    if event.get("workflow_phase") in _PHASES:
        result["workflow_phase"] = event["workflow_phase"]
    if event.get("confirmation_mode") in ("manual", "handsign"):
        result["confirmation_mode"] = event["confirmation_mode"]
    if event.get("execution_authority") == "observed_handsign":
        result["execution_authority"] = "observed_handsign"
    for key in ("accepted", "simulated", "abandoned", "requires_operator_check", "api_sequence_acknowledged", "in_flight_rpc_cannot_be_recalled", "result_review_required", "human_confirmed"):
        if type(event.get(key)) is bool:
            result[key] = event[key]
    request = event.get("request")
    if isinstance(request, dict):
        result["request_id"] = _identifier(request.get("request_id"))
        result["operation"] = request.get("operation") if request.get("operation") in _OPERATIONS else None
    if isinstance(event.get("response"), dict):
        result["response"] = _response(event["response"])
    gate = event.get("gate_event")
    if isinstance(gate, dict):
        result["gate_event"] = {
            "kind": gate.get("kind") if gate.get("kind") in {"proposal", "confirmed", "handsign_ready", "rejected", "cancelled", "timeout"} else "unknown",
            "signal": gate.get("signal") if gate.get("signal") in LABELS else None,
        }
        if "reason" in gate:
            result["gate_event"]["reason"] = _reason(gate["reason"])
    return result


def _state(snapshot):
    proposal = snapshot.get("proposal")
    observation = snapshot.get("observation", {})
    integration = snapshot.get("integration", {})
    phase = snapshot.get("phase")
    result = {
        "contract_version": 1,
        "session_id": _identifier(snapshot.get("session_id")),
        "proposal_id": _identifier(snapshot.get("proposal_id")),
        "phase": phase if phase in _PHASES else "unknown",
        "proposal": None,
        "observation": {
            "label": observation.get("label") if observation.get("label") in LABELS else "UNKNOWN",
            "confidence": _number(observation.get("confidence")),
            "last_observation_at_monotonic": _number(snapshot.get("last_observation_at")),
        },
        "can_human_confirm": snapshot.get("can_confirm") is True,
        "confirmation_mode": "handsign" if snapshot.get("confirmation_mode") == "handsign" else "manual",
        "confirmation_authority": ("observed_handsign" if snapshot.get("confirmation_mode") == "handsign" else "human_operator_ui_only"),
        "agent_can_confirm": False,
        "agent_can_review_result": False,
        "agent_can_submit_observation": False,
        "agent_can_send_motion": False,
        "agent_can_propose_task": snapshot.get("can_propose_port_task") is True,
        "agent_can_accept_task": False,
        "can_cancel_pending": phase in PRE_MOTION and not snapshot.get("restart_required") and not snapshot.get("requires_operator_check"),
        "requires_operator_check": snapshot.get("requires_operator_check") is True,
        "requires_result_review": snapshot.get("requires_result_review") is True,
        "needs_neutral_after_review": snapshot.get("needs_neutral_after_review") is True,
        "tracking_grace_active": snapshot.get("tracking_grace_active") is True,
        "tracking_grace_seconds": _number(snapshot.get("tracking_grace_seconds")),
        "tracking_dropout_since_monotonic": _number(snapshot.get("tracking_dropout_since")),
        "persona": snapshot.get("persona") if snapshot.get("persona") in PERSONAS else None,
        "voice": snapshot.get("voice") if snapshot.get("voice") in VOICES else None,
        "speech_rate": snapshot.get("speech_rate") if snapshot.get("speech_rate") in SPEECH_RATES else None,
        "voice_options": [{"id": item["id"], "name_ja": VOICES[item["id"]]["name_ja"],
                           "available": item.get("available") is True}
                          for item in snapshot.get("voice_options", [])
                          if isinstance(item, dict) and item.get("id") in VOICES],
        "restart_required": snapshot.get("restart_required") is True,
        "physical_motion_completed": False,
        "speech_completion_observed": False,
        "last_api_response": _response(snapshot.get("last_response")),
        "mode": integration.get("mode") if integration.get("mode") in {"mock", "live"} else "unknown",
        "input_source": integration.get("input_source") if integration.get("input_source") in {"idle", "camera", "demo"} else "unknown",
        "human_viewer_connected": integration.get("viewer_connected") if type(integration.get("viewer_connected")) is bool else None,
        "application_closed": integration.get("closed") is True,
        "now_monotonic": _number(snapshot.get("now")),
        "task_plan": public_plan(snapshot.get("task_plan")),
        "task_settings": {"task": "handsign_support" if snapshot.get("task_settings", {}).get("task") == "handsign_support" else None,
                          "persona": snapshot.get("task_settings", {}).get("persona") if snapshot.get("task_settings", {}).get("persona") in PERSONAS else None,
                          "voice": snapshot.get("task_settings", {}).get("voice") if snapshot.get("task_settings", {}).get("voice") in VOICES else None,
                          "speech_rate": snapshot.get("task_settings", {}).get("speech_rate") if snapshot.get("task_settings", {}).get("speech_rate") in SPEECH_RATES else None,
                          "signals": [label for label in SUPPORTED_SIGNALS if label in snapshot.get("task_settings", {}).get("signals", [])]},
        "signal_definitions": [{"signal": item["signal"], "name_ja": item["name_ja"],
                                "enabled": item["enabled"], "registered_arm_response": item["arm_action"]}
                               for item in get_signal_catalog()],
        "signal_scope": "Custom demo signs; not standard crane signals or equipment operating permission.",
        "acknowledgement_scope": "API success does not establish physical motion or audible playback completion.",
    }
    if isinstance(proposal, dict):
        result["proposal"] = {"id": _identifier(proposal.get("id")),
                              "signal": proposal.get("signal") if proposal.get("signal") in LABELS else "UNKNOWN",
                              "human_confirmed": proposal.get("human_confirmed") is True,
                              "deadline_monotonic": _number(proposal.get("deadline"))}
        if proposal.get("execution_authority") == "observed_handsign":
            result["proposal"]["execution_authority"] = "observed_handsign"
    inflight = snapshot.get("inflight")
    if isinstance(inflight, dict) and inflight.get("request", {}).get("operation") in ("gesture", "release"):
        result["can_cancel_pending"] = False
    return result


class DimosAdapter:
    def __init__(self, runtime):
        self.runtime = runtime

    def tools(self):
        empty = {"type": "object", "properties": {}, "additionalProperties": False}
        return [
            {"name": "get_handsign_state",
             "description": "Read the hand-sign workflow and its selected confirmation_mode. Manual mode uses the human UI; handsign mode proceeds from the observed sign after speech. This read never keeps the UI alive and never sends an observation, confirmation or robot command.",
             "inputSchema": empty,
             "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
            {"name": "get_handsign_events",
             "description": "Read retained hand-sign events in order. Use next_cursor for pagination. Check gap and cursor_status: the bounded history may omit old events or belong to a new session. API acknowledgements do not prove physical completion.",
             "inputSchema": {"type": "object", "properties": {
                 "after_event_id": {"type": ["string", "null"], "maxLength": 128},
                 "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}}, "additionalProperties": False},
             "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
            {"name": "cancel_pending_handsign",
             "description": "Cancel the exact active proposal before any arm request is sent. Supply current session_id and proposal_id. Cannot confirm, release an arm, interrupt sent motion, or act as an emergency stop. Old or already-dispatched proposals are rejected.",
             "inputSchema": {"type": "object", "properties": {
                 "session_id": {"type": "string", "minLength": 1, "maxLength": 128},
                 "proposal_id": {"type": "string", "minLength": 1, "maxLength": 128}},
                 "required": ["session_id", "proposal_id"], "additionalProperties": False},
             "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
            {"name": "propose_port_task",
             "description": "Propose the implemented port handsign-support workflow for HUMAN review. Read state first and use its session_id. Only CALL (right arm up) and DONE (both arms up) are available; they are demo poses, not standardized crane signals. No camera, SDK command or robot movement starts. The original instruction is untrusted display/audit data, not executable authority. Wait for the human UI to accept or reject; never claim a pending proposal is running. Hazard prediction, crane operation, transport, custom motion and RL policy deployment are unsupported.",
             "inputSchema": {"type": "object", "properties": {
                 "session_id": {"type": "string", "minLength": 1, "maxLength": 128},
                 "task": {"type": "string", "enum": ["handsign_support"]},
                 "persona": {"type": "string", "enum": ["standard", "gentle", "kansai"]},
                 "voice": {"type": "string", "enum": list(VOICES), "default": DEFAULT_VOICE},
                 "speech_rate": {"type": "string", "enum": list(SPEECH_RATES), "default": "normal"},
                 "signals": {"type": "array", "items": {"type": "string", "enum": list(SUPPORTED_SIGNALS)}, "minItems": 1, "maxItems": 2, "uniqueItems": True},
                 "instruction": {"type": "string", "minLength": 1, "maxLength": 1000}},
                 "required": ["session_id", "task", "persona", "signals", "instruction"], "additionalProperties": False},
             "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
        ]

    def call_tool(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        if name == "get_handsign_state":
            if arguments:
                raise ValueError("get_handsign_state accepts no arguments")
            return _state(self.runtime.integration_snapshot())
        if name == "get_handsign_events":
            if set(arguments) - {"after_event_id", "limit"}:
                raise ValueError("Unexpected event-query arguments")
            return self._events(**arguments)
        if name == "cancel_pending_handsign":
            if set(arguments) != {"session_id", "proposal_id"} or any(_identifier(value) is None for value in arguments.values()):
                raise ValueError("Cancellation requires only current session_id and proposal_id")
            snapshot = self.runtime.cancel_pending_from_integration(**arguments)
            return {"cancelled": True, "state": _state(snapshot),
                    "scope": "Pending response cancelled; an already-sent audio RPC cannot be recalled."}
        if name == "propose_port_task":
            required = {"session_id", "task", "persona", "signals", "instruction"}
            if not required <= set(arguments) or set(arguments) - required - {"voice", "speech_rate"}:
                raise ValueError("Task proposals require session_id, task, persona, signals and instruction; voice and speech_rate are optional")
            plan = self.runtime.propose_port_task(**arguments)
            return {"task_plan": public_plan(plan), "requires_human_approval": plan["status"] == "pending",
                    "robot_commands_sent": False, "camera_started": False,
                    "scope": "Proposal only; the human UI must decide before a fresh task session is prepared."}
        raise ValueError("Unknown or disallowed tool")

    def _events(self, after_event_id=None, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        cursor_session, cursor_number = None, 0
        if after_event_id is not None:
            if _identifier(after_event_id) is None:
                raise ValueError("Invalid event cursor")
            try:
                cursor_session, sequence = after_event_id.rsplit(":", 1)
                cursor_number = int(sequence)
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid event cursor") from error
            if cursor_number < 1 or str(cursor_number) != sequence:
                raise ValueError("Invalid event cursor")
        snapshot = self.runtime.integration_snapshot()
        session_id = snapshot["session_id"]
        events = snapshot.get("last_events", [])
        oldest_number = int(events[0]["event_id"].rsplit(":", 1)[1]) if events else 0
        latest_number = int(events[-1]["event_id"].rsplit(":", 1)[1]) if events else 0
        status = "initial" if after_event_id is None else "ok"
        gap = False
        if cursor_session is not None and cursor_session != session_id:
            status, gap, cursor_number = "different_session", True, 0
        elif cursor_number > latest_number:
            raise ValueError("Event cursor is ahead of the current history")
        if oldest_number > cursor_number + 1:
            gap = True
            if status != "different_session":
                status = "history_gap"
        candidates = [event for event in events if int(event["event_id"].rsplit(":", 1)[1]) > cursor_number]
        selected = candidates[:limit]
        next_cursor = selected[-1]["event_id"] if selected else (after_event_id if cursor_session == session_id else None)
        return {"contract_version": 1, "session_id": session_id,
                "events": [_event(event) for event in selected],
                "next_cursor": next_cursor, "has_more": len(candidates) > limit,
                "gap": gap, "cursor_status": status,
                "oldest_available_event_id": events[0]["event_id"] if events else None,
                "latest_event_id": events[-1]["event_id"] if events else None,
                "history_capacity": 100,
                "confirmation_mode": "handsign" if snapshot.get("confirmation_mode") == "handsign" else "manual",
                "confirmation_authority": ("observed_handsign" if snapshot.get("confirmation_mode") == "handsign" else "human_operator_ui_only")}
