"""Audited voice/text ingress with no SDK, motion mapping, or replay queue."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import math
import time
import uuid

from intent_commands import COMMAND_CATALOG, STOP_INTENTS, get_command_catalog, normalize_command_request, parse_instruction, is_application_stop
from locomotion_intents import parse_locomotion_instruction


def command_echo(intent, state, reason=None, *, persona="standard", fallback=""):
    if persona not in ("standard", "gentle", "kansai"):
        raise ValueError("Unsupported command persona")
    if state == "rejected":
        return fallback
    label = {"MOVE_LEFT": "クレーンの左移動", "MOVE_RIGHT": "クレーンの右移動",
             "HOIST_UP": "巻き上げ", "HOIST_DOWN": "巻き下げ", "STOP": "停止",
             "EMERGENCY_STOP": "急停止", "WORK_COMPLETE": "作業完了"}[intent]
    # Announce the meaning of the signal, never claim a crane/robot moved.
    # Execution availability and stop failures remain explicit record/UI fields.
    attention = intent != "WORK_COMPLETE"
    if persona == "kansai":
        return f"{label}の合図やで。" + ("周りに気をつけてな。" if attention else "")
    if persona == "gentle":
        return f"{label}の合図だよ。" + ("周りに気をつけてね。" if attention else "")
    return f"{label}の合図です。" + ("周囲にご注意ください。" if attention else "")


class MotionCommandCoordinator:
    """Resolve one utterance once; recognized motions stay unavailable.

    ``stop_callback(intent)`` must stop application dispatch only. It must not
    send an arm release or pretend to operate a physical emergency-stop circuit.
    Call serially under the owning runtime's lock. This object owns no devices.
    """
    def __init__(self, stop_callback=None, event_sink=None, clock=time.monotonic, motion_callback=None,
                 signal_stop_motions=False, locomotion_callback=None, locomotion_active=None):
        if stop_callback is not None and not callable(stop_callback):
            raise ValueError("stop_callback must be callable")
        if event_sink is not None and not callable(event_sink):
            raise ValueError("event_sink must be callable")
        self.stop_callback, self.event_sink, self.clock = stop_callback, event_sink, clock
        if motion_callback is not None and not callable(motion_callback):
            raise ValueError("motion_callback must be callable")
        self.motion_callback = motion_callback
        self.signal_stop_motions = bool(signal_stop_motions)
        if locomotion_callback is not None and not callable(locomotion_callback):
            raise ValueError('locomotion_callback must be callable')
        if locomotion_active is not None and not callable(locomotion_active):
            raise ValueError('locomotion_active must be callable')
        self.locomotion_callback = locomotion_callback
        self.locomotion_active = locomotion_active
        self._cache = {}
        self._history = deque(maxlen=100)
        self._events = deque(maxlen=200)
        self._last_now = None

    def _now(self):
        now = self.clock()
        if type(now) not in (float, int) or not math.isfinite(now) or (self._last_now is not None and now < self._last_now):
            raise ValueError("Command clock must be finite and monotonic")
        self._last_now = now
        return now

    def _emit(self, kind, record):
        event = {"kind": kind, "event_id": "command-" + str(uuid.uuid4()), **deepcopy(record)}
        if self.event_sink is not None:
            self.event_sink(deepcopy(event))
        self._events.append(event)

    def submit(self, payload, *, persona="standard"):
        request = normalize_command_request(payload)
        if persona not in ("standard", "gentle", "kansai"):
            raise ValueError("Unsupported command persona")
        fingerprint = (request["text"], request["source"])
        identity = request["utterance_id"]
        if identity in self._cache:
            previous, record = self._cache[identity]
            if previous != fingerprint:
                raise ValueError("utterance_id was already used with different content")
            return {**deepcopy(record), "duplicate": True}
        if len(self._cache) >= 4096:
            raise ValueError("Command history limit reached; start a new session")
        locomotion = parse_locomotion_instruction(request['text'])
        parsed = locomotion if locomotion is not None else parse_instruction(request["text"])
        # A plain stop during walking must stop the walking controller, rather
        # than start a crane receipt gesture. Negated/question input stays inert.
        if (locomotion is None and parsed['status']=='recognized' and parsed['intent'] in STOP_INTENTS
                and self.locomotion_active is not None and self.locomotion_active()):
            locomotion = {'status':'recognized','intent':'LOCOMOTION_STOP','reason':None,
                          'echo_text':'G1の移動指令を停止します。','command':{'type':'stop'}}
            parsed = locomotion
        application_stop = locomotion is None and is_application_stop(request['text'])
        if application_stop:
            parsed.update(status='recognized',intent='STOP',reason='explicit_application_stop',
                candidate_intents=['STOP'],echo_text='ロボットの動作送信を中断します。')
        record = {"command_id": str(uuid.uuid4()), **request, "persona": persona,
                  "at": self._now(), "intent": parsed["intent"], "recognized": parsed["status"] == "recognized",
                  "state": parsed["status"], "reason": parsed["reason"],
                  "candidate_intents": parsed.get("candidate_intents",[parsed['intent']] if parsed['intent'] else []), "echo_text": parsed["echo_text"],
                  "motion_dispatched": False, "physical_motion_completed": False,
                  "robot_emergency_stop_executed": False, "app_stop_requested": False,
                  "work_completed": False, "duplicate": False, "queued_for_later_execution": False}
        if locomotion is not None:
            record.update(domain='locomotion',command=deepcopy(parsed.get('command')))
        try:
            # Record intent before crossing even the application-stop boundary.
            self._emit("command_recognized" if record["recognized"] else "command_rejected", record)
        except Exception:
            record.update(state="rejected", reason="audit_unavailable",
                          echo_text="指示を記録できないため処理を実行していません。")
        else:
            if record["recognized"]:
                if locomotion is not None:
                    record.update(state='locomotion_disabled',reason='locomotion_not_enabled')
                    if self.locomotion_callback is not None:
                        try:
                            result=self.locomotion_callback(deepcopy(record))
                            if not isinstance(result,dict):raise ValueError('Locomotion callback must return status')
                            for field in ('state','reason','locomotion_started','workflow_id','app_stop_requested'):
                                if field in result:record[field]=result[field]
                        except Exception:
                            # Cache uncertain outcomes too: retrying the same
                            # utterance must never dispatch a second movement.
                            record.update(state='locomotion_failed',reason='locomotion_callback_failed',locomotion_started=False)
                    if record['state']=='locomotion_disabled':
                        record['echo_text']='G1本体の移動は、この起動設定では無効です。'
                    elif record['state']=='locomotion_blocked':
                        record['echo_text']='G1本体の移動指令は受け付けられません。画面の状態を確認してください。'
                    elif record['state']=='locomotion_failed':
                        record['echo_text']='移動指令の処理に失敗しました。機体の状態を確認してください。'
                elif application_stop or (record["intent"] in STOP_INTENTS and not self.signal_stop_motions):
                    if self.stop_callback is None:
                        record.update(state="app_stop_unavailable", reason="stop_callback_unavailable")
                    else:
                        record["app_stop_requested"] = True
                        try:
                            self.stop_callback(record["intent"])
                            record.update(state="app_stop_requested", reason="application_stop_only")
                        except Exception:
                            record.update(state="app_stop_failed", reason="stop_callback_failed")
                else:
                    record.update(state="blocked_motion_unavailable", reason="motion_asset_not_registered")
                    if self.motion_callback is not None:
                        result = self.motion_callback(deepcopy(record))
                        if not isinstance(result, dict):
                            raise ValueError("Motion callback must return a status dictionary")
                        # Physical completion cannot be asserted by an ingress callback.
                        for field in ("state", "reason", "custom_workflow_started", "workflow_id", "app_stop_requested"):
                            if field in result:
                                record[field] = result[field]
                if locomotion is None:
                    record["echo_text"] = command_echo(record["intent"], record["state"], record["reason"], persona=persona)
                try:
                    self._emit("command_resolved", record)
                except Exception:
                    # An already requested stop cannot be rolled back or retried.
                    record["audit_error"] = "resolution_log_failed"
        self._cache[identity] = fingerprint, deepcopy(record)
        self._history.append(deepcopy(record))
        return deepcopy(record)

    def snapshot(self):
        return {"last_command": deepcopy(self._history[-1]) if self._history else None,
                "history": deepcopy(list(self._history)), "events": deepcopy(list(self._events)),
                "command_queue_length": 0, "motion_execution_available": False,
                "robot_emergency_stop_available": False,
                "command_catalog": get_command_catalog(signal_stop_motions=self.signal_stop_motions)}
