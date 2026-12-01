"""Display-only G1 responses for the gesture prototype; no SDK or transport.

GestureGate events are synchronous and have no proposal correlation token. This
adapter accepts that existing format in sequence. For asynchronous responses,
copy the proposal_id from candidate_echo into the input event; timestamps alone
cannot identify an old response whose sender has replaced its original time.

There is no command queue. gesture_request describes a simulated response for
review and is never sent to a robot. Neither an acknowledgement nor a displayed
gesture means that an API was called or physical motion completed.
"""
from __future__ import annotations

import math


PREVIEW_ACTIONS = {"CALL": "high wave", "HOLD": "reject", "DONE": "clap"}
SIGNAL_NAMES = {"CALL": "呼びかけ", "HOLD": "保留", "DONE": "完了"}
EVENT_KINDS = frozenset({"proposal", "confirmed", "handsign_ready", "rejected", "cancelled", "timeout"})
STATES = frozenset({"idle", "awaiting_confirmation", "confirmed", "rejected",
                    "cancelled", "timeout", "feedback_failed", "handsign_ready"})


def _time(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def dispatch_gate_event(gate, adapter, event, *, fault=None):
    """Synchronously dispatch a freshly emitted gate event and align failure.

    A failed candidate echo cancels the pending proposal in GestureGate,
    so a later Y cannot confirm a question that was not successfully presented.
    The resulting gate cancellation is logged separately; feeding it back into
    the adapter would replace the useful feedback_failed state. A failure after
    human confirmation keeps that human decision and only fails the response.

    Call this immediately after Gate emits the event, using its clock. The
    follow-up cancellation explicitly records feedback_failed as its reason.
    """
    responses = adapter.handle(event, fault=fault)
    followups = []
    if any(response["kind"] == "feedback_failed" and
           response.get("phase") == "candidate_echo" for response in responses):
        followups = gate.cancel(event["at"], reason="feedback_failed")
    return {"feedback_events": responses, "feedback_snapshot": adapter.snapshot(),
            "gate_followup_events": followups}


class SimFeedbackAdapter:
    """Translate gate events to explicit, simulated candidate and reply records.

    handle(event, fault=None) returns zero or more response dictionaries. fault
    can be "timeout" or "error" for a proposal/confirmation response. A failed
    echo closes the proposal and a later confirmation cannot request a gesture.
    tick(now) independently expires a pending proposal at its deadline.

    Old timestamps, duplicate events, unmatched signals and mismatched optional
    proposal_id values are ignored. Snapshot is read-only and does not advance
    time. Its gesture_request is the most recent simulated confirmation intent,
    not a queued or executing command; a new proposal clears it immediately.
    """

    def __init__(self, *, signal_definitions=None, human_confirmation_required=True):
        self._human_confirmation_required = human_confirmation_required
        # The standalone legacy preview keeps its historical demo assignments.
        # Session supplies the reviewed pose catalog for the current MVP.
        self._actions = (dict(PREVIEW_ACTIONS) if signal_definitions is None else
                         {key: item["arm_action"] for key, item in signal_definitions.items() if item["enabled"]})
        self._names = (dict(SIGNAL_NAMES) if signal_definitions is None else
                       {key: item["name_ja"] for key, item in signal_definitions.items()})
        self._mapping = "arbitrary_demo_assignment" if signal_definitions is None else "same_pose_registered_action"
        self._state = "idle"
        self._pending = None
        self._counter = 0
        self._last_now = None
        self._seen = set()
        self._message = "合図を待っています。G1への接続はありません。"
        self._gesture_request = None
        self._last_response = None

    def _advance(self, now):
        if self._last_now is not None and now < self._last_now:
            return False
        if now != self._last_now:
            self._seen.clear()
        self._last_now = now
        return True

    def _emit(self, kind, state, pending, now, message, **details):
        response = {
            "kind": kind, "state": state, "signal": pending["signal"],
            "proposal_id": pending["proposal_id"], "at": now,
            "source": "simulated", "robot_connected": False,
            "api_called": False, "physical_motion_completed": False,
            "effect": "display_only", "message": message,
            "gesture_request": None, **details,
        }
        self._state = state
        self._message = message
        self._gesture_request = response["gesture_request"]
        self._last_response = dict(response)
        return response

    def _expire(self, now):
        if self._pending is None or now < self._pending["deadline"]:
            return []
        pending, self._pending = self._pending, None
        return [self._emit(
            "timeout", "timeout", pending, now,
            "確認の期限が切れました。合図をやり直してください。",
            reason="confirmation_deadline", deadline=pending["deadline"],
        )]

    def tick(self, now):
        """Expire a proposal using the same monotonic clock as gate events."""
        now = _time(now, "now")
        if not self._advance(now):
            return []
        return self._expire(now)

    def handle(self, event, *, fault=None):
        """Handle one gate event. Invalid shape raises before changing state."""
        if not isinstance(event, dict):
            raise ValueError("event must be a dictionary")
        kind, signal = event.get("kind"), event.get("signal")
        if not isinstance(kind, str) or kind not in EVENT_KINDS:
            raise ValueError("unsupported gate event kind")
        if not isinstance(signal, str) or signal not in self._actions:
            raise ValueError("unsupported demo signal")
        now = _time(event.get("at"), "event.at")
        deadline = _time(event.get("deadline"), "event.deadline") if kind == "proposal" else None
        if deadline is not None and deadline <= now:
            raise ValueError("a proposal deadline must be later than its timestamp")
        proposal_id = event.get("proposal_id")
        if proposal_id is not None and not isinstance(proposal_id, str):
            raise ValueError("proposal_id must be a string")
        reason = event.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("reason must be a string")
        if fault not in (None, "timeout", "error"):
            raise ValueError("fault must be timeout, error, or None")
        if fault is not None and kind not in ("proposal", "confirmed"):
            raise ValueError("fault injection applies to proposal or confirmed")

        # A stale asynchronous response cannot advance the current transaction's
        # clock or expire it. Call tick() separately for real elapsed time.
        if kind != "proposal":
            if self._pending is None or self._pending["signal"] != signal:
                return []
            if proposal_id is not None and proposal_id != self._pending["proposal_id"]:
                return []
        if not self._advance(now):
            return []
        fingerprint = (kind, signal, now, deadline, reason, proposal_id)
        if fingerprint in self._seen:
            return []
        self._seen.add(fingerprint)
        responses = self._expire(now)

        if kind == "proposal":
            # Gate never proposes while another proposal is live. Ignore such
            # input instead of silently assigning a response to a replacement.
            if self._pending is not None:
                return responses
            self._counter += 1
            pending = {"proposal_id": f"sim-{self._counter:06d}",
                       "signal": signal, "at": now, "deadline": deadline}
            self._pending = pending
            self._gesture_request = None
            if fault is not None:
                self._pending = None
                responses.append(self._emit(
                    "feedback_failed", "feedback_failed", pending, now,
                    "候補の復唱に失敗しました（模擬故障）。応答要求を取り消しました。",
                    phase="candidate_echo", failure=fault,
                ))
            else:
                responses.append(self._emit(
                    "candidate_echo", "awaiting_confirmation", pending, now,
                    (f"「{self._names[signal]}（{signal}）」という合図ですか？ Y/Nで確認してください。"
                     if self._human_confirmation_required else
                     f"「{self._names[signal]}（{signal}）」を復唱し、開始案内後に同じ姿勢を要求します。"),
                    phase="candidate_echo", deadline=deadline,
                    candidate_gesture=self._actions[signal],
                    gesture_mapping=self._mapping,
                ))
            return responses

        # Expiry wins at the exact boundary; no acknowledgement is generated.
        if self._pending is None:
            return responses
        pending, self._pending = self._pending, None
        if kind == "confirmed":
            if fault is not None:
                responses.append(self._emit(
                    "feedback_failed", "feedback_failed", pending, now,
                    "確認は受け付けましたが、応答に失敗しました（模擬故障）。応答要求は残していません。",
                    phase="confirmation_response", failure=fault,
                ))
            else:
                responses.append(self._emit(
                    "confirmation_response", "confirmed", pending, now,
                    f"「{self._names[signal]}（{signal}）」の確認を受け付けました。応答は模擬表示です。",
                    phase="confirmation_response", gesture_request=self._actions[signal],
                    gesture_mapping=self._mapping,
                ))
        elif kind == "handsign_ready":
            responses.append(self._emit(
                "handsign_response", "handsign_ready", pending, now,
                f"「{self._names[signal]}（{signal}）」の観測を受け付けました。人の確認操作はありません。",
                phase="handsign_response", gesture_request=self._actions[signal],
                gesture_mapping=self._mapping, human_confirmed=False,
            ))
        elif kind == "rejected":
            responses.append(self._emit(
                "cancelled", "rejected", pending, now,
                "訂正を受け付けました。合図をやり直してください。", reason="rejected",
            ))
        elif kind == "cancelled":
            responses.append(self._emit(
                "cancelled", "cancelled", pending, now,
                "候補を取り消しました。合図をやり直してください。", reason=reason or "cancelled",
            ))
        else:
            responses.append(self._emit(
                "timeout", "timeout", pending, now,
                "確認の期限が切れました。合図をやり直してください。",
                reason="gate_timeout", deadline=pending["deadline"],
            ))
        return responses

    def snapshot(self):
        """Return independent UI state; gesture_request is historical intent."""
        pending = self._pending
        return {
            "state": self._state,
            "pending": pending["signal"] if pending else None,
            "proposal_id": pending["proposal_id"] if pending else None,
            "deadline": pending["deadline"] if pending else None,
            "message": self._message, "gesture_request": self._gesture_request,
            "last_now": self._last_now,
            "last_response": dict(self._last_response) if self._last_response else None,
            "source": "simulated", "robot_connected": False,
            "api_called": False, "physical_motion_completed": False,
            "command_queue_length": 0,
        }
