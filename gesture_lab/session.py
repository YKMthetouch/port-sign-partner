"""Correlate observations, human decisions and asynchronous high-level RPCs.

Only the supplied bridge can execute an RPC. This module imports no SDK and
never opens a network connection. API acknowledgement is not physical motion
or speech completion. Stopping this application is not a robot emergency stop.
All methods must be called serially, using one monotonic clock.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import math
import time
import uuid

from feedback import SimFeedbackAdapter
from gesture_core import GestureGate, LABELS
from signal_catalog import (SIGNAL_CATALOG, PERSONAS, audio_clip_name,
                            english_speech_text, get_signal_catalog, speech_text,
                            VOICES, SPEECH_RATES, get_voice_options, get_speech_rates)


PRE_MOTION = frozenset({"echo_pending", "echo_settling", "awaiting_confirmation",
                        "reply_pending", "reply_settling"})
HANDSIGN_TRACKING_GRACE_SECONDS = .35


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


class Session:
    """One interaction session; one RPC in flight, with no motion retry queue.

    ``observe`` must be called continuously, including UNKNOWN/0 for missing
    tracking. ``tick`` polls the bridge and advances timers without observations.
    ``respond`` requires the currently displayed proposal_id; stale UI input is
    rejected. ``cancel`` abandons unsent work. Each acknowledged imitation pose
    is released once after its configured dwell; cancellation while holding requests
    release early. ``stop`` sends nothing further and closes the bridge.

    A failed/uncertain RPC, logging failure, or cancellation after sending an
    unacknowledged gesture requires a new session. ``requires_operator_check``
    flags uncertain physical effects, not an automatic recovery request.
    """

    def __init__(self, bridge, clock=time.monotonic, event_sink=None, *,
                 hold_seconds=2.0, rpc_timeout=3.0, observation_timeout=.5,
                 speech_pause_seconds=1.0, stable_seconds=.6, confirm_timeout=10.0,
                 voice_mode="wav_ja", persona="standard", voice="haruka", speech_rate="normal",
                 confirmation_mode="manual"):
        self.bridge, self.clock, self.event_sink = bridge, clock, event_sink
        if confirmation_mode not in ("manual", "handsign"):
            raise ValueError("confirmation_mode must be manual or handsign")
        self.confirmation_mode = confirmation_mode
        if voice_mode not in ("wav_ja", "tts_en"):
            raise ValueError("voice_mode must be wav_ja or tts_en")
        self.voice_mode = voice_mode
        if not isinstance(persona, str) or persona not in PERSONAS:
            raise ValueError("persona must be standard, gentle or kansai")
        self.persona = persona
        if not isinstance(voice, str) or voice not in VOICES or not isinstance(speech_rate, str) or speech_rate not in SPEECH_RATES:
            raise ValueError("Unsupported voice or speech rate")
        self.voice, self.speech_rate = voice, speech_rate
        self._voice_options = get_voice_options()
        for name, value, allow_zero in (("hold_seconds", hold_seconds, True),
                    ("rpc_timeout", rpc_timeout, False),
                    ("observation_timeout", observation_timeout, False),
                    ("speech_pause_seconds", speech_pause_seconds, True)):
            value = _number(value, name)
            if value < 0 or (not allow_zero and value == 0):
                raise ValueError(f"{name} is out of range")
            setattr(self, name, value)
        self.session_id = str(uuid.uuid4())
        self.gate = GestureGate(stable_seconds=stable_seconds, confirm_timeout=confirm_timeout)
        self.feedback = SimFeedbackAdapter(signal_definitions=SIGNAL_CATALOG,
                                           human_confirmation_required=confirmation_mode == "manual")
        self._last_now = None
        self._last_observation = None
        self._tracking_invalid_since = None
        self._observation = {"label": "UNKNOWN", "confidence": 0.0}
        self._phase = "idle"
        self._message = "合図を待っています。"
        self._proposal = None
        self._inflight = None
        self._settle_at = None
        self._release_at = None
        self._gesture_submitted = False
        self._holding = False
        self._active = False
        self._halted = False
        self._stopped = False
        self._requires_operator_check = False
        self._requires_result_review = False
        self._needs_neutral_after_review = confirmation_mode == "handsign"
        if self._needs_neutral_after_review:
            self._message = "一度中立姿勢に戻してから、合図を出してください。復唱後に同じ姿勢を返します。"
        self._result_review = None
        self._log_error = None
        self._events = deque(maxlen=100)
        self._event_counter = 0
        self._last_response = None
        self._ever_ready = False

    def _now(self, now):
        now = _number(self.clock() if now is None else now, "now")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("now must be monotonically non-decreasing")
        self._last_now = now
        return now

    def _backend(self):
        state = self.bridge.snapshot()
        if not isinstance(state, dict):
            raise ValueError("bridge snapshot must be a dictionary")
        return state

    def _emit(self, kind, now, **details):
        self._event_counter += 1
        event = {"event_id": f"{self.session_id}:{self._event_counter}",
                 "session_id": self.session_id,
                 "proposal_id": self._proposal["id"] if self._proposal else None,
                 "kind": kind, "at": now, "physical_motion_completed": False,
                 **details}
        self._events.append(deepcopy(event))
        if self.event_sink is not None:
            try:
                self.event_sink(deepcopy(event))
            except Exception as exc:
                self._log_error = str(exc)
                self._requires_operator_check |= self._gesture_submitted or self._holding
                self._active = False
                self._halted = True
                self._phase = "failed"
                self._message = "ログを保存できないため送信を停止しました。"
                for gate_event in self.gate.cancel(now, reason="logging_failed"):
                    self.feedback.handle(gate_event)
                raise
        return event

    def _gate_event(self, event):
        responses = self.feedback.handle(event)
        self._emit("gate_event", event["at"], gate_event=event, feedback_events=responses)

    def _clear_pending_gate(self, now, reason):
        for event in self.gate.cancel(now, reason=reason):
            self._gate_event(event)

    def _fail(self, reason, now, *, uncertain=False):
        self._active = False
        self._halted = True
        self._settle_at = self._release_at = None
        self._requires_operator_check |= uncertain or self._holding
        self._phase = "failed"
        self._message = "応答処理に失敗しました。接続状態を確認して新しいセッションを開始してください。"
        self._clear_pending_gate(now, reason)
        self._emit("workflow_failed", now, reason=reason,
                   requires_operator_check=self._requires_operator_check)

    def _send(self, operation, payload, phase, now):
        if self._stopped or self._halted or self._inflight is not None:
            return False
        backend = self._backend()
        if not backend.get("ready") or backend.get("busy"):
            self._fail("bridge_not_ready", now, uncertain=self._gesture_submitted)
            return False
        if self._proposal is None:
            raise RuntimeError("Cannot send without a proposal identity")
        expires = now + self.rpc_timeout
        if phase == "echo_pending" or (self.confirmation_mode == "handsign" and
                                       phase in ("reply_pending", "gesture_pending")):
            expires = min(expires, self._proposal["deadline"])
        if expires <= now:
            self._cancel("proposal_deadline", now)
            return False
        request = {"version": 1, "session_id": self.session_id,
                   "proposal_id": self._proposal["id"], "request_id": str(uuid.uuid4()),
                   "operation": operation, "payload": payload, "expires_at": expires}
        # Persist intent before crossing the bridge boundary. If this fails, the
        # bridge is not called; the UI has a fail-closed state and original error.
        self._emit("rpc_requested", now, request=request, workflow_phase=phase)
        self._phase = phase
        self._inflight = {"request": request, "phase": phase, "abandoned": False}
        if operation == "gesture":
            self._gesture_submitted = True
        try:
            submitted = self.bridge.submit(deepcopy(request))
            if submitted is False:
                raise RuntimeError("Bridge rejected the request")
        except Exception as exc:
            self._inflight = None
            self._fail("bridge_submit_failed", now, uncertain=operation in ("gesture", "release"))
            self._emit("bridge_error", now, error=str(exc))
            return False
        self._emit("request_sent", now, request=request, workflow_phase=phase)
        return True

    def _speak(self, kind, now):
        signal = self._proposal["signal"]
        phase = "echo_pending" if kind == "echo" else "reply_pending"
        if self.voice_mode == "wav_ja":
            return self._send("play_audio", {"clip": audio_clip_name(signal, kind, self.persona, self.voice, self.speech_rate)}, phase, now)
        text = english_speech_text(signal, kind)
        return self._send("speak", {"text": text}, phase, now)

    def _cancel(self, reason, now):
        if self._stopped or self._halted:
            return
        self._clear_pending_gate(now, reason)
        self._active = False
        self._tracking_invalid_since = None
        self._settle_at = self._release_at = None
        if self._inflight is not None:
            self._inflight["abandoned"] = True
            if self._inflight["request"]["operation"] in ("gesture", "release"):
                self._requires_operator_check = True
                self._halted = True
        self._phase = "cancelled"
        self._message = "候補と未送信の応答を取り消しました。"
        self._emit("workflow_cancelled", now, reason=reason,
                   in_flight_rpc_cannot_be_recalled=self._inflight is not None,
                   requires_operator_check=self._requires_operator_check)
        if self._holding and not self._halted and self._inflight is None:
            self._send("release", {}, "release_pending", now)

    def _observe_valid(self):
        try:
            confidence = _number(self._observation["confidence"], "confidence")
        except ValueError:
            return False
        return self.gate.min_confidence <= confidence <= 1

    def _fresh(self, now):
        return self._last_observation is not None and now - self._last_observation <= self.observation_timeout

    def _before_poll(self, now):
        if self._stopped or self._halted:
            return
        backend = self._backend()
        if backend.get("ready"):
            self._ever_ready = True
        elif self._ever_ready:
            self._fail("bridge_disconnected", now, uncertain=self._gesture_submitted)
            return
        if self._active and self._phase in PRE_MOTION and not self._fresh(now):
            self._cancel("observation_gap", now)
        if (self.confirmation_mode == "handsign" and self._active and self._phase in PRE_MOTION
                and self._tracking_invalid_since is not None
                and now - self._tracking_invalid_since >= HANDSIGN_TRACKING_GRACE_SECONDS):
            self._cancel("tracking_lost", now)
        if (self.confirmation_mode == "handsign" and self._active and self._phase in PRE_MOTION
                and self._proposal is not None and now >= self._proposal["deadline"]):
            self._cancel("proposal_deadline", now)
        if self._active and self.gate.snapshot()["pending"] is not None:
            deadline = self.gate.snapshot()["confirmation_deadline"]
            if now >= deadline:
                self._cancel("confirmation_deadline", now)
        if self._inflight is not None and now >= self._inflight["request"]["expires_at"]:
            operation = self._inflight["request"]["operation"]
            self._inflight["abandoned"] = True
            self._fail("rpc_timeout", now, uncertain=operation in ("gesture", "release"))

    def _response(self, response, now):
        if not isinstance(response, dict):
            self._emit("rpc_response_ignored", now, reason="not_a_dictionary")
            return
        request = self._inflight["request"] if self._inflight else None
        if request is None or any(response.get(key) != request[key]
                                 for key in ("session_id", "proposal_id", "request_id")):
            self._emit("rpc_response_ignored", now, reason="unmatched_identity")
            return
        job, self._inflight = self._inflight, None
        malformed = (response.get("version") != 1
                     or response.get("status") not in ("ok", "error", "expired")
                     or response.get("source") not in ("mock_sdk", "live_sdk")
                     or type(response.get("api_called")) is not bool
                     or response.get("physical_motion_completed") is not False
                     or response.get("operation", request["operation"]) != request["operation"])
        if response.get("status") == "ok" and (type(response.get("code")) is not int or response["code"] != 0):
            malformed = True
        try:
            duration = _number(response.get("audio_duration_seconds", 0.0), "audio_duration_seconds")
            if not 0 <= duration <= 60:
                malformed = True
        except ValueError:
            duration = 0
            malformed = True
        backend = self._backend()
        if response.get("source") != backend.get("source", response.get("source")):
            malformed = True
        if backend.get("mode") == "mock" and response.get("api_called") is not False:
            malformed = True
        if malformed:
            self._fail("malformed_rpc_response", now, uncertain=request["operation"] in ("gesture", "release"))
            return
        self._last_response = deepcopy(response)
        self._emit("response_received", now, response=response, workflow_phase=job["phase"],
                   abandoned=job["abandoned"] or self._halted or self._stopped)
        if job["abandoned"] or self._halted or self._stopped:
            return
        if response["status"] != "ok":
            self._fail("rpc_" + response["status"], now,
                       uncertain=request["operation"] in ("gesture", "release"))
            return
        if job["phase"] == "echo_pending":
            if not self._active:
                return
            self._phase = "echo_settling"
            self._settle_at = now + max(self.speech_pause_seconds, duration)
            self._message = ("候補の復唱要求を受け付けました。合図を保ったまま開始案内を待ってください。"
                             if self.confirmation_mode == "handsign" else
                             "候補の復唱要求を受け付けました。画面の確認ボタンが有効になるまで待ってください。")
        elif job["phase"] == "reply_pending":
            if not self._active:
                return
            self._phase = "reply_settling"
            self._settle_at = now + max(self.speech_pause_seconds, duration)
            self._message = "開始案内の発話要求を受け付けました。応答動作まで待機しています。"
        elif job["phase"] == "gesture_pending":
            if SIGNAL_CATALOG[self._proposal["signal"]]["requires_release"]:
                self._holding = True
                self._phase = "holding"
                self._release_at = now + self.hold_seconds
                self._message = "腕の応答APIが成功しました。設定時間後に解除を要求します。"
            else:
                self._complete(now)
        elif job["phase"] == "release_pending":
            self._holding = False
            self._complete(now)

    def _complete(self, now):
        self._active = False
        self._phase = "completed"
        self._requires_result_review = self.confirmation_mode == "manual"
        self._needs_neutral_after_review = self.confirmation_mode == "handsign"
        self._result_review = None
        self._message = ("応答APIの処理を終えました。実際の動作は未確認です。一度中立姿勢に戻して次の合図を出してください。"
                         if self.confirmation_mode == "handsign" else
                         "応答APIの処理を終えました。音声と姿勢が返ったか、実際の結果を確認してください。")
        self._emit("workflow_completed", now, api_sequence_acknowledged=True,
                   confirmation_mode=self.confirmation_mode,
                   result_review_required=self._requires_result_review,
                   physical_motion_completed=False)

    def _after_poll(self, now):
        if self._stopped or self._halted:
            return
        if (self.confirmation_mode == "handsign" and self._active and self._phase in PRE_MOTION
                and not self._observe_valid()):
            # Keep raw invalid tracking and settle timestamps. Neither a ready
            # audio ACK nor elapsed pacing authorizes dispatch during dropout.
            return
        if self._phase == "echo_settling" and now >= self._settle_at:
            self._settle_at = None
            if self.confirmation_mode == "handsign":
                if not (self._active and self._fresh(now) and self._observe_valid()
                        and self._observation["label"] == self._proposal["signal"]):
                    self._cancel("tracking_lost", now)
                    return
                for event in self.gate.consume_handsign(now):
                    self._gate_event(event)
                    if event["kind"] == "handsign_ready":
                        self._proposal["execution_authority"] = "observed_handsign"
                        self._emit("direct_handsign_ready", now,
                                   execution_authority="observed_handsign", human_confirmed=False)
                        self._speak("confirmed", now)
                    else:
                        self._cancel(event["kind"], now)
            else:
                self._phase = "awaiting_confirmation"
                self._message = f"「{SIGNAL_CATALOG[self._proposal['signal']]['name_ja']}」で合っていますか？"
        if self._phase == "reply_settling" and now >= self._settle_at:
            self._settle_at = None
            if self._active and self._fresh(now):
                self._send("gesture", {"name": SIGNAL_CATALOG[self._proposal["signal"]]["arm_action"]}, "gesture_pending", now)
        if self._phase == "holding" and now >= self._release_at:
            self._release_at = None
            self._send("release", {}, "release_pending", now)

    def _poll(self, now):
        try:
            responses = self.bridge.poll()
        except Exception as exc:
            self._fail("bridge_poll_failed", now, uncertain=self._gesture_submitted)
            self._emit("bridge_error", now, error=str(exc))
            return
        for response in responses:
            self._response(response, now)
        self._after_poll(now)

    def observe(self, label, confidence, now=None):
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError("Unknown observation label")
        now = self._now(now)
        self._before_poll(now)
        if self._stopped or self._halted:
            return self.snapshot()
        previous_observation = self._last_observation
        self._last_observation = now
        self._observation = {"label": label, "confidence": confidence}
        # Invalid confidence is represented safely in the JSON snapshot.
        try:
            self._observation["confidence"] = _number(confidence, "confidence")
        except ValueError:
            self._observation["confidence"] = 0.0
        if self._requires_result_review:
            # Read new poses for display, but do not create another proposal
            # until the human has reviewed the preceding physical result.
            self._poll(now)
            return self.snapshot()
        if self._needs_neutral_after_review:
            if label == "UNKNOWN" and self._observe_valid():
                self._needs_neutral_after_review = False
            else:
                # UNKNOWN/0 clears a stale candidate without counting tracking
                # loss, T pose, or an old neutral observation as a real reset.
                for event in self.gate.update("UNKNOWN", 0.0, now):
                    self._gate_event(event)
                self._poll(now)
                return self.snapshot()
        if previous_observation is not None and now - previous_observation > self.observation_timeout:
            for event in self.gate.update("UNKNOWN", 0.0, now):
                self._gate_event(event)
        if self.confirmation_mode == "handsign" and self._active and self._phase in PRE_MOTION:
            if not self._observe_valid():
                if self._tracking_invalid_since is None:
                    self._tracking_invalid_since = now
                # _before_poll already enforced a grace window started by an
                # earlier frame. Do not refresh it or feed a fabricated pose.
                self._poll(now)
                return self.snapshot()
            self._tracking_invalid_since = None
        if self._active and self._phase in ("reply_pending", "reply_settling"):
            if label != self._proposal["signal"] or not self._observe_valid():
                self._cancel("tracking_lost" if not self._observe_valid() else "signal_changed", now)
        busy_after_confirmation = self._phase in ("reply_pending", "reply_settling", "gesture_pending", "holding", "release_pending")
        if not busy_after_confirmation:
            enabled = label == "UNKNOWN" or SIGNAL_CATALOG[label]["enabled"]
            events = self.gate.update(label if enabled else "UNKNOWN", confidence if enabled else 0.0, now)
            for event in events:
                if event["kind"] == "proposal":
                    if self._inflight is not None or not self._backend().get("ready"):
                        # Never queue a new proposal behind a stale RPC.
                        self._clear_pending_gate(now, "bridge_busy")
                        continue
                    self._proposal = {"id": str(uuid.uuid4()), "signal": event["signal"],
                                      "deadline": event["deadline"], "human_confirmed": False}
                    self._gesture_submitted = False
                    self._result_review = None
                    self._active = True
                    self._gate_event(event)
                    self._message = ("候補を復唱しています。合図を保ったまま開始案内を待ってください。"
                                     if self.confirmation_mode == "handsign" else
                                     "候補を復唱しています。まだ確認・動作送信はできません。")
                    self._speak("echo", now)
                else:
                    self._gate_event(event)
                    self._cancel(event.get("reason", event["kind"]), now)
            if not enabled and not self._active:
                self._message = "T字姿勢を認識しました。一致する登録動作が未確認のため、表示だけ行います。"
        self._poll(now)
        return self.snapshot()

    def respond(self, accepted, proposal_id, now=None):
        if not isinstance(accepted, bool):
            raise ValueError("accepted must be a bool")
        now = self._now(now)
        self._before_poll(now)
        if self.confirmation_mode == "handsign":
            self._emit("confirmation_ignored", now, reason="handsign_mode_has_no_manual_confirmation")
            return self.snapshot()
        # Do not poll here: a click made while echo was pending must not become
        # valid merely because its acknowledgement happened to arrive together.
        if self._stopped or self._halted or not self._proposal or proposal_id != self._proposal["id"]:
            self._emit("confirmation_ignored", now, reason="stale_or_inactive_proposal")
            return self.snapshot()
        if accepted and not self.snapshot()["can_confirm"]:
            self._emit("confirmation_ignored", now, reason="echo_not_ready_or_proposal_closed")
            return self.snapshot()
        if not accepted and self.gate.snapshot()["pending"] is None:
            self._emit("confirmation_ignored", now, reason="proposal_closed")
            return self.snapshot()
        for event in self.gate.respond(accepted, now):
            self._gate_event(event)
            if event["kind"] == "confirmed":
                self._proposal["human_confirmed"] = True
                self._emit("human_confirmation", now, accepted=True)
                self._speak("confirmed", now)
            else:
                self._cancel(event["kind"], now)
        return self.snapshot()

    def cancel(self, reason="operator_cancel", now=None):
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        now = self._now(now)
        self._cancel(reason, now)
        return self.snapshot()

    def record_result_review(self, accepted, proposal_id, now=None, simulated=False):
        """Record the operator's post-action observation without sending an RPC.

        This is a human report, not sensor-based proof of motion completion.
        The runtime must expose it only through the human operator interface.
        """
        if type(accepted) is not bool or type(simulated) is not bool:
            raise ValueError("accepted and simulated must be booleans")
        if not self._requires_result_review or not self._proposal or proposal_id != self._proposal["id"]:
            raise ValueError("No matching result is awaiting human review")
        now = self._now(now)
        self._result_review = {"accepted": accepted, "simulated": simulated,
                               "human_reported_motion_completed": accepted and not simulated,
                               "proposal_id": proposal_id, "at": now}
        self._requires_result_review = False
        self._needs_neutral_after_review = accepted
        if not accepted:
            self._requires_operator_check = True
            self._halted = True
            if not self._stopped:
                self._phase = "failed"
            self._message = "期待した応答を確認できませんでした。機体の状態を確認してから再開してください。"
        elif not self._stopped:
            self._message = "結果の確認を記録しました。一度中立姿勢に戻してから、次の合図を出してください。"
        self._emit("human_result_review", now, accepted=accepted, simulated=simulated,
                   human_reported_motion_completed=accepted and not simulated,
                   physical_motion_completed=False)
        return self.snapshot()

    def stop(self, now=None):
        now = self._now(now)
        if self._stopped:
            return self.snapshot()
        self._requires_operator_check |= self._holding or (self._inflight is not None and self._inflight["request"]["operation"] in ("gesture", "release"))
        self._active = False
        self._stopped = True
        self._settle_at = self._release_at = None
        if self._inflight:
            self._inflight["abandoned"] = True
        self._phase = "stopped"
        self._message = "アプリの送信を停止しました。機体の非常停止・動作停止の保証ではありません。"
        try:
            self._clear_pending_gate(now, "app_stopped")
            self._emit("session_stopped", now, requires_operator_check=self._requires_operator_check,
                       robot_emergency_stop=False)
        finally:
            self.bridge.close()
        return self.snapshot()

    def tick(self, now=None):
        now = self._now(now)
        if self._stopped:
            return self.snapshot()
        self._before_poll(now)
        self._poll(now)
        return self.snapshot()

    def snapshot(self):
        backend = self._backend()
        feedback = self.feedback.snapshot()
        feedback["workflow_message"] = self._message
        can_confirm = (self.confirmation_mode == "manual" and not self._stopped and not self._halted and self._active
                       and self._phase == "awaiting_confirmation" and self._inflight is None
                       and self.gate.snapshot()["pending"] is not None
                       and bool(backend.get("ready")))
        return deepcopy({"session_id": self.session_id, "phase": self._phase,
                "confirmation_mode": self.confirmation_mode,
                "proposal_id": self._proposal["id"] if self._proposal else None,
                "proposal": self._proposal, "can_confirm": can_confirm,
                "gate": self.gate.snapshot(), "feedback": feedback,
                "message": self._message, "backend": backend,
                "last_events": list(self._events), "inflight": self._inflight,
                "command_queue_length": 0, "last_response": self._last_response,
                "observation": self._observation, "last_observation_at": self._last_observation,
                "tracking_dropout_since": self._tracking_invalid_since,
                "tracking_grace_active": (self.confirmation_mode == "handsign" and self._active
                    and self._phase in PRE_MOTION and self._tracking_invalid_since is not None),
                "tracking_grace_seconds": HANDSIGN_TRACKING_GRACE_SECONDS if self.confirmation_mode == "handsign" else 0,
                "requires_operator_check": self._requires_operator_check,
                "requires_result_review": self._requires_result_review,
                "needs_neutral_after_review": self._needs_neutral_after_review,
                "needs_neutral": self._needs_neutral_after_review,
                "result_review": self._result_review,
                "persona": self.persona, "persona_info": PERSONAS[self.persona],
                "voice": self.voice, "speech_rate": self.speech_rate,
                "voice_options": self._voice_options, "speech_rates": get_speech_rates(),
                "signal_catalog": get_signal_catalog(),
                "speech": ({phase: speech_text(self._proposal["signal"], phase, self.persona) for phase in ("echo", "confirmed")}
                           if self._proposal else None),
                "stopped": self._stopped, "restart_required": self._halted or self._stopped,
                "log_error": self._log_error, "physical_motion_completed": False,
                "speech_completion_observed": False,
                "timing_note": "Pauses are application pacing after API ACK, not measured audio or motion completion.",
                "settings": {"hold_seconds": self.hold_seconds, "rpc_timeout": self.rpc_timeout,
                    "observation_timeout": self.observation_timeout,
                    "speech_pause_seconds": self.speech_pause_seconds, "voice_mode": self.voice_mode,
                    "confirmation_mode": self.confirmation_mode}})
