"""Thread-safe desktop workflow; camera frames remain in memory only.

The HTTP layer owns authentication. Every action additionally names the active
session, and confirmation actions name the displayed proposal. Mock SDK is the
default; live transport requires an explicit mode and interface at construction.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
import uuid

from bridge_client import BridgeClient
from gesture_core import LABELS
from session import PRE_MOTION, Session
from task_plans import TaskPlans, SUPPORTED_SIGNALS, validate_plan, validate_voice
from signal_catalog import DEFAULT_VOICE
from command_runtime import MotionCommandCoordinator
from intent_commands import normalize_command_request, get_command_catalog
from speech_input import LocalSpeechInput, validate_audio_request
from command_audio import command_clip, announcement_text
from announcement_player import AnnouncementPlayer
from bridge_router import BridgeRouter
from custom_motion_registry import CustomMotionRegistry
from custom_motion_workflow import CustomMotionWorkflow
from learned_arm_registry import LearnedArmRegistry
from learned_arm_client import LearnedArmClient
from learned_motion_workflow import LearnedMotionWorkflow
from builtin_crane import BuiltinCraneRegistry, BuiltinCraneWorkflow
from locomotion_client import LocomotionClient


ROOT = Path(__file__).resolve().parent
SDK_PYTHON = ROOT.parent / "humanoid_hackathon_env/.pixi/envs/default/python.exe"
ACTION_FIELDS = {
    "demo": {"label"}, "camera_start": {"index", "variant", "mirror", "recognition_scheme"},
    "camera_stop": set(), "confirm": {"proposal_id"}, "reject": {"proposal_id"},
    "cancel": set(), "stop": set(), "restart": {"persona", "voice", "speech_rate"},
    "result_review": {"proposal_id", "accepted"},
    "task_propose_manual": {"persona", "voice", "speech_rate", "signals", "instruction"},
    "task_accept": {"plan_id"}, "task_reject": {"plan_id"},
    "command_submit": {"text", "source", "utterance_id"},
    "sensor_start": {"mode"}, "sensor_stop": set(),
}
PERSONAS = frozenset({"standard", "gentle", "kansai"})


class DeskRuntime:
    def __init__(self, mode="mock", interface=None, mock_fault="none", sdk_python=None,
                 run_dir=None, camera_factory=None, view_timeout=2.0,
                 interface_address=None, dds_trace_path=None, persona="standard",
                 voice=DEFAULT_VOICE, speech_rate="normal", confirmation_mode="manual",
                 motion_backend="registered", arm_profile=None, enable_arm_output=False,
                 learned_manifest=None, reference_labels=None,
                 sensor_transport="sdk", sensor_ssh_config=None, enable_locomotion_output=False,
                 enable_surroundings_audio=False):
        if mode not in ("mock", "live"):
            raise ValueError("unsupported mode")
        if confirmation_mode not in ("manual", "handsign"):
            raise ValueError("unsupported confirmation mode")
        if mode == "live" and not any(isinstance(value, str) and value.strip()
                                      for value in (interface, interface_address)):
            raise ValueError("live mode requires an explicit interface or local IPv4 address")
        if not isinstance(persona, str) or persona not in PERSONAS:
            raise ValueError("unsupported persona")
        validate_voice(voice, speech_rate)
        if mode == "live" and mock_fault != "none":
            raise ValueError("mock faults are unavailable in live mode")
        if type(view_timeout) not in (int, float) or not math.isfinite(view_timeout) or view_timeout <= 0:
            raise ValueError("view_timeout must be positive and finite")
        if type(enable_surroundings_audio) is not bool:
            raise ValueError('Explicit boolean surroundings audio flag required')
        self.enable_surroundings_audio = enable_surroundings_audio
        self.mode, self.interface, self.mock_fault = mode, interface, mock_fault
        self.interface_address, self.dds_trace_path = interface_address, dds_trace_path
        self.persona = persona
        self.confirmation_mode = confirmation_mode
        self.voice, self.speech_rate = voice, speech_rate
        if motion_backend not in ('registered','learned_arm','builtin'):
            raise ValueError('Unsupported motion backend')
        if mode=='live' and motion_backend=='learned_arm' and arm_profile is None:
            raise ValueError('Confirm and explicitly select the physical G1 arm profile')
        if sensor_transport not in ('sdk','ssh'):
            raise ValueError('Unsupported sensor transport')
        self.motion_backend=motion_backend
        self.arm_profile=arm_profile or 'g1_29_arms14'
        self.enable_arm_output=bool(enable_arm_output)
        if type(enable_locomotion_output) is not bool:
            raise ValueError('Explicit boolean locomotion flag required')
        if enable_locomotion_output and motion_backend != 'builtin':
            raise ValueError('Language locomotion requires the builtin motion backend')
        if enable_locomotion_output and mode == 'live' and not interface_address:
            raise ValueError('Live locomotion requires the explicit wired IPv4 address')
        self.enable_locomotion_output = enable_locomotion_output
        self._locomotion = None
        self._locomotion_record = None
        self.learned_manifest,self.reference_labels=learned_manifest,reference_labels
        self.sensor_transport=sensor_transport
        self.sensor_ssh_config=(sensor_ssh_config or ROOT.parent/'integrations/g1_sensor_ssh/config.example.json')
        self._arm_client=None
        self.sdk_python = Path(sdk_python or SDK_PYTHON)
        self._camera_factory = camera_factory
        self._lock = threading.RLock()
        self._quit = threading.Event()
        self._thread = None
        self._closed = False
        self._errored = False
        self._bridge = self._session = None
        self._camera = None
        self._camera_status = self._empty_camera()
        self._camera_started_at = None
        self._camera_sequence = None
        self._reset_camera_diagnostics()
        self._seen_crane_events = OrderedDict()
        self._input_source, self._input_label = "idle", "UNKNOWN"
        self._camera_scheme = "demo"
        self._last_error = None
        self._audio_cue = None
        self._audio_sequence = self._audio_epoch = 0
        self.view_timeout = float(view_timeout)
        self._view_at = None
        self._view_disconnected = False
        self._requests = OrderedDict()
        self._result_review = None
        self._task_plans = TaskPlans()
        self._task_settings = {"task": None, "persona": persona, "voice": voice,
                               "speech_rate": speech_rate, "signals": list(SUPPORTED_SIGNALS)}
        self._filtered_signal = None
        self._speech = LocalSpeechInput()
        self._speech.status()  # Probe before the viewer lease or runtime thread can start.
        self._voice_epoch = 0
        self._voice_transcripts = OrderedDict()
        self._commands = None
        self._custom_registry = (LearnedArmRegistry(learned_manifest,profile=self.arm_profile,labels_path=reference_labels)
            if motion_backend=='learned_arm' else BuiltinCraneRegistry() if motion_backend=='builtin' else CustomMotionRegistry())
        self._custom_motion = None
        self._deferred_custom_close = False
        self._command_audio_meta = {}
        self._camera_notice = None
        self._announcements = None
        self._sensors = None
        self._sensor_status = {"running": False, "mode": mode, "state": "idle",
                               "camera": {"state": "idle", "stale": True, "age_seconds": None, "people_count": None},
                               "lidar": {"state": "idle", "stale": True, "age_seconds": None, "points": [], "topic_verified": False},
                               "warning": {"level": "unknown", "message": "周囲の監視は開始していません。"}}
        self._last_warning_event = None
        self._warning_audio_meta = None
        self._sensor_epoch = str(uuid.uuid4())
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        self.run_dir = Path(run_dir) if run_dir is not None else ROOT / "runs/desk" / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.run_dir / "events.jsonl"
        if self.log_file.exists():
            self.log_file = self.run_dir / f"events-{run_id}.jsonl"
        self._log = self.log_file.open("x", encoding="utf-8")
        try:
            self._new_session()
            self._thread = threading.Thread(target=self._loop, name="G1DeskRuntime", daemon=True)
            self._thread.start()
        except BaseException:
            if self._locomotion is not None:
                self._locomotion.close()
            if self._bridge is not None:
                self._bridge.close()
            if self._arm_client is not None:
                self._arm_client.close()
            self._log.close()
            raise

    @staticmethod
    def _empty_camera():
        return {"running": False, "state": "stopped", "error": None,
                "label": "UNKNOWN", "confidence": 0.0, "at": None,
                "sequence": 0, "people": 0, "inference_ms": 0.0,
                "thread_alive": False}

    def _reset_camera_diagnostics(self):
        self._camera_diagnostic = None
        self._camera_diagnostic_logged_at = None

    def _observe_camera_diagnostic(self, state, now):
        """Keep a small scalar summary; never retain images or landmark arrays.

        This does not consume recognition events or renew any viewer lease.
        Logging uses the same failure path as other runtime evidence.
        """
        if not state.get("running") or state.get("at") is None:
            return
        result = state.get("crane_result")
        result = result if isinstance(result, dict) else {}

        def finite(value):
            return value if type(value) in (int, float) and math.isfinite(value) else None

        def integer(value):
            return value if type(value) is int and value >= 0 else None

        def code(value):
            # Fixed diagnostic codes only; no arbitrary free text/coordinates.
            return value if (isinstance(value, str) and 0 < len(value) <= 80
                             and value.isascii() and all(c.islower() or c.isdigit() or c == "_" for c in value)) else None

        reasons = result.get("reasons")
        reasons = reasons if isinstance(reasons, (list, tuple)) else []
        candidate = result.get("candidate")
        if not isinstance(candidate, str) or candidate not in {"MOVE_LEFT", "MOVE_RIGHT", "HOIST_UP", "HOIST_DOWN", "STOP", "EMERGENCY_STOP", "WORK_COMPLETE"}:
            candidate = None
        self._camera_diagnostic = {
            "observed_at": finite(state.get("at")), "sampled_at": now,
            "sequence": integer(state.get("sequence")), "people": integer(state.get("people")),
            "state": code(state.get("state")), "inference_ms": finite(state.get("inference_ms")),
            "recognizer_status": code(result.get("status")),
            "reasons": [value for item in reasons[:4] if (value := code(item)) is not None],
            "armed": result.get("armed") is True, "candidate": candidate,
            "event_sequence": integer(result.get("event_sequence")),
        }
        if self._camera_diagnostic_logged_at is None or now-self._camera_diagnostic_logged_at >= 1.0:
            self._record({"kind": "camera_diagnostic", "session_id": self._session.session_id,
                          "at": now, "diagnostic": deepcopy(self._camera_diagnostic),
                          "observation_only": True, "images_recorded": False, "landmarks_recorded": False})
            self._camera_diagnostic_logged_at = now

    def _camera_diagnostics_snapshot(self, camera, now):
        last = deepcopy(self._camera_diagnostic)
        at = last.get("observed_at") if last else None
        live = bool(last and not self._closed and self._input_source == "camera"
                    and camera.get("running") and at is not None and 0 <= now-at <= .5)
        return {"last_observation": last, "last_not_live": not live,
                "observation_only": True, "images_recorded": False, "landmarks_recorded": False,
                "log_interval_seconds": 1.0}

    def _clear_audio(self):
        self._audio_cue = None
        self._audio_epoch += 1

    def _invalidate_voice(self):
        self._voice_epoch += 1
        self._voice_transcripts.clear()

    def _record_command(self, event):
        self._record({**event, "session_id": self._session.session_id})

    def _announcement_meta(self, intent, event_id, *, allow_g1=True):
        clip = command_clip(intent, self.persona, self.voice, self.speech_rate)
        path = ROOT / "assets/audio" / (clip + ".wav")
        state = self._session.snapshot()
        custom_speaker_free=(not self._custom_busy() or (self.motion_backend=='learned_arm'
            and self._custom_motion.snapshot()['phase']=='motion_wait'))
        use_g1 = (allow_g1 and custom_speaker_free and self.mode == "live" and not state["stopped"] and not state["restart_required"]
                  and state["phase"] in {"idle", "cancelled", "completed"}
                  and (self._input_source == "idle" or
                       (self._input_source == "camera" and self._camera_scheme == "crane"))
                  and self._announcements is not None)
        available = path.is_file()
        source = "pc"
        if use_g1 and available:
            if self._announcements.submit(clip, event_id):
                source = "g1"
        return {"clip": clip, "url": "/command-audio/" + clip + ".wav", "source": source, "available": available}

    def _reset_announcements(self):
        # Source switches end pending notifications before the legacy workflow
        # can own the G1 speaker. No old notification may cross that boundary.
        if self._announcements is not None:
            if self._announcements.stop().get("thread_alive"):
                raise RuntimeError("音声処理の終了待ちです。少し待ってから入力を切り替えてください。")
        self._announcements = AnnouncementPlayer(self.sdk_python, mode=self.mode, interface=self.interface,
            interface_address=self.interface_address,
            run_dir=self.run_dir / ("announcements-" + self._session.session_id))
        # Builtin gestures already have a ready audio transport. A second
        # eager discovery can block camera_start while cancelling this idle
        # notifier; initialize that optional notifier only when it is used.
        if self.mode=='live' and self.motion_backend!='builtin':self._announcements.warmup()

    def _stop_sensors(self):
        if self._sensors is not None:
            self._sensors.stop(timeout=2)
            self._sensor_status = self._sensors.snapshot()
        self._last_warning_event = None
        self._warning_audio_meta = None

    def sensor_snapshot(self):
        with self._lock:
            return deepcopy(self._sensor_status)

    def sensor_frame(self):
        with self._lock:
            return self._sensors.frame() if self._sensors is not None else None

    def _command_stop(self, intent):
        # Session.stop closes dispatch; it sends neither a release nor an E-stop.
        self.action({"action": "stop", "session_id": self._session.session_id})

    def _take_crane_event(self, result, now):
        """Consume the retained recognition event once, never a frame pulse.

        The camera owns the neutral-pose latch. The runtime independently checks
        event age and identity so polling gaps cannot lose or repeat a command.
        """
        if not isinstance(result, dict) or result.get('event_valid') is not True:
            return None
        event = result.get('latest_event')
        run = result.get('recognizer_run_id')
        if not isinstance(event, dict) or not isinstance(run, str):
            return None
        try:
            uuid.UUID(run)
        except (ValueError, AttributeError):
            return None
        sequence, observed = event.get('sequence'), event.get('observed_at')
        confidence = event.get('confidence')
        if (type(sequence) is not int or sequence <= 0
                or type(observed) not in (int, float) or not math.isfinite(observed)
                or not 0 <= now-observed <= .6
                or type(confidence) not in (int, float) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
                or event.get('intent') not in {'MOVE_LEFT','MOVE_RIGHT','HOIST_UP','HOIST_DOWN',
                                              'STOP','EMERGENCY_STOP','WORK_COMPLETE'}):
            return None
        key = (run, sequence)
        if key in self._seen_crane_events or len(self._seen_crane_events) >= 4096:
            return None
        # Remember rejected/busy commands too: they must not execute later.
        self._seen_crane_events[key] = True
        return event

    def _custom_busy(self):
        return bool(self._custom_motion is not None and self._custom_motion.snapshot()['owns_bridge'])

    def _locomotion_busy(self):
        if self._locomotion is None:
            return False
        state = self._locomotion.snapshot()
        return bool(state.get('busy') or state.get('requires_operator_check'))

    def _stop_locomotion(self, reason, *, force=False):
        if self._locomotion is not None and (force or self._locomotion_busy()):
            return self._locomotion.stop(self._session.session_id, reason=reason)
        return None

    def _tick_locomotion(self):
        if self._locomotion is None:
            return
        self._locomotion.tick()
        for reply in self._locomotion.poll():
            self._record({'kind':'locomotion_reply', 'reply':reply,
                          'session_id':self._session.session_id,
                          'physical_motion_completed':False})

    def _locomotion_snapshot(self):
        transport = self._locomotion.snapshot() if self._locomotion is not None else None
        status = (transport or {}).get('status') or {}
        phase = status.get('phase', 'idle') if self.enable_locomotion_output else 'disabled'
        if transport and (transport.get('error') or transport.get('requires_operator_check')):
            phase = 'failed'
        elif transport and transport.get('stop_pending'):
            phase = 'stopping'
        elif phase == 'error':
            phase = 'failed'
        elif transport and transport.get('has_pending') and phase not in {'moving','starting'}:
            phase = 'stopping' if transport.get('stop_pending') else 'starting'
        return {'format':'g1_locomotion_status/v1', 'enabled':self.enable_locomotion_output,
                'phase':phase, 'busy':self._locomotion_busy(),
                'reason':status.get('reason'), 'error':(transport or {}).get('error'),
                'command':deepcopy(self._locomotion_record), 'transport':transport,
                'nominal_only':True, 'camera_control_enabled':False,
                'limits':{'translation_m':.30, 'rotation_deg':30, 'linear_m_s':.10, 'angular_rad_s':.15}}

    def _start_locomotion_command(self, record):
        if not self.enable_locomotion_output or self._locomotion is None:
            return {'state':'locomotion_disabled','reason':'locomotion_not_enabled','locomotion_started':False}
        if record.get('source') not in {'text','voice'}:
            return {'state':'locomotion_blocked','reason':'language_input_only','locomotion_started':False}
        command = record['command']
        if command['type'] == 'stop':
            # Explicit robot stop also interrupts arm dispatch. This is a
            # high-level zero-velocity request, not the physical E-stop circuit.
            self._invalidate_voice()
            self._stop_custom('language_robot_stop')
            request_id = self._stop_locomotion('language_stop', force=True)
            result = {'state':'locomotion_stopping' if request_id else 'locomotion_blocked',
                    'reason':None if request_id else 'locomotion_worker_unavailable',
                    'locomotion_started':False,'workflow_id':request_id}
            self._locomotion_record = {**deepcopy(record), **result}
            return result
        state = self._session.snapshot()
        transport = self._locomotion.snapshot()
        custom_state = self._custom_motion.snapshot() if self._custom_motion is not None else {}
        pending = self._task_plans.snapshot(time.monotonic())
        if (self._errored or self._view_disconnected or self._locomotion_busy() or self._custom_busy()
                or not transport.get('ready') or state['stopped'] or state['restart_required']
                or state.get('requires_operator_check') or state.get('requires_result_review')
                or custom_state.get('requires_operator_check')
                or state.get('inflight') or state['phase'] not in {'idle','completed','cancelled'}
                or self._deferred_custom_close or self._input_source == 'demo'
                or (pending and pending.get('status') == 'pending')
                or (self._announcements is not None and self._announcements.snapshot().get('busy'))):
            return {'state':'locomotion_blocked','reason':'other_workflow_active','locomotion_started':False}
        # A language move owns the robot until its terminal status. End the
        # camera source before dispatch so retained signs cannot follow it.
        self._stop_camera()
        if self._camera is not None:
            return {'state':'locomotion_blocked','reason':'camera_stopping','locomotion_started':False}
        self._input_source, self._input_label = 'idle', 'UNKNOWN'
        self._invalidate_voice()
        self._camera_notice = None
        self._clear_audio()
        direction = command['direction'] if command['type']=='move' else 'turn_'+command['direction']
        try:
            identity = self._locomotion.move(direction, self._session.session_id,
                distance_m=command.get('distance_m'), angle_degrees=command.get('angle_deg'),
                source=record['source'], request_id=record['command_id'])
        except (ValueError, RuntimeError) as error:
            return {'state':'locomotion_blocked','reason':str(error),'locomotion_started':False}
        result = {'state':'locomotion_started','reason':None,'locomotion_started':True,'workflow_id':identity}
        self._locomotion_record = {**deepcopy(record), **result}
        return result

    def _camera_announcement_intent(self, intent, source):
        # This choice comes from the actual camera source, never an HTTP field.
        if (source == 'camera' and intent == 'EMERGENCY_STOP'
                and self._input_source == 'camera' and self._camera_scheme == 'crane'
                and self._camera_status.get('recognition_profile') == 'camera_static_poses_v1'):
            return 'STOP'
        return intent

    def _start_custom_command(self, record):
        """All modalities enter the explicitly selected motion workflow."""
        if self._locomotion_busy():
            return {'state':'blocked_motion_unavailable','reason':'locomotion_active','custom_workflow_started':False}
        if self.motion_backend=='builtin' and self.mode=='live' and not self.enable_arm_output:
            return {'state':'blocked_motion_unavailable','reason':'arm_output_disabled','custom_workflow_started':False}
        # While a movement is active, a stop signal interrupts immediately and
        # is never queued as a new arm movement. From idle it is a crane sign.
        if record['intent'] in {'STOP','EMERGENCY_STOP'} and self._custom_busy():
            self._command_stop(record['intent'])
            return {'state':'app_stop_requested','reason':'interrupted_active_motion',
                'custom_workflow_started':False,'app_stop_requested':True}
        state = self._session.snapshot()
        announcement_busy=(self._announcements is not None and self._announcements.snapshot().get('busy',False))
        if (state['restart_required'] or state['stopped'] or state.get('inflight')
                or state['phase'] not in {'idle','completed','cancelled'}
                or self._deferred_custom_close
                or announcement_busy
                or self._input_source == 'demo'
                or (self._input_source == 'camera' and self._camera_scheme != 'crane')):
            return {'state':'blocked_motion_unavailable','reason':'other_workflow_active','custom_workflow_started':False}
        extra={'reference_id':record.get('reference_id')} if self.motion_backend=='learned_arm' else {}
        spoken_intent = self._camera_announcement_intent(record['intent'], record['source'])
        if spoken_intent != record['intent']:
            extra['announcement_intent'] = spoken_intent
        custom = self._custom_motion.start(record['intent'],record['source'],record['command_id'],
            self._session.session_id,persona=self.persona,voice=self.voice,rate=self.speech_rate,**extra)
        started = bool(custom.get('owns_bridge') and not custom.get('start_rejected'))
        return {'state':'custom_motion_preparing' if started else 'blocked_motion_unavailable',
            'reason':custom.get('start_rejected') or custom.get('reason'),
            'custom_workflow_started':started,'workflow_id':record['command_id']}

    def _stop_custom(self, reason):
        if self._custom_motion is None:
            return False
        flow=self._custom_motion.snapshot()
        response=flow.get('last_response') or {}
        if (flow.get('format')=='builtin_crane_workflow/v1'
                and flow.get('phase')=='finished_unverified' and not flow.get('owns_bridge')
                and not flow.get('requires_operator_check') and not flow.get('stop_requested')
                and response.get('operation')=='release' and response.get('status')=='ok'
                and type(response.get('code')) is int and response['code']==0):
            return False
        if self._custom_busy() or flow['motion_dispatched']:
            self._custom_motion.stop(reason)
            return True
        return False

    def _drain_custom_stop(self, reason, timeout=None):
        if not self._stop_custom(reason):
            return
        # A builtin action ACK and its single release can each consume a
        # 12-second workflow deadline. Preserve that bounded cleanup window.
        if timeout is None:timeout=26.0 if self.motion_backend=='builtin' else 6.0
        deadline = time.monotonic()+timeout
        while self._custom_busy() and time.monotonic()<deadline:
            self._custom_motion.tick()
            time.sleep(.01)
        self._record({'kind':'custom_motion_shutdown','session_id':self._session.session_id,
            'physical_motion_completed':False,'stop_status':self._custom_motion.snapshot()})

    def _record_custom(self, event):
        self._record(event)
        # The mock worker does not play sound. Expose the same approved WAV to
        # the PC view only after its correlated mock audio acknowledgement.
        if event.get('kind') == 'custom_motion_audio_acknowledged' and self.mode == 'mock':
            meta = {'clip':event['clip'],'url':'/command-audio/'+event['clip']+'.wav',
                    'source':'pc','available':True}
            self._command_audio_meta[event['proposal_id']] = meta
            if self._camera_notice and self._camera_notice['command_id'] == event['proposal_id']:
                self._camera_notice['audio'] = meta

    def transcribe(self, value):
        pcm = validate_audio_request(value)
        with self._lock:
            if self._closed or value["session_id"] != self._session.session_id:
                raise ValueError("音声入力中に画面が切り替わりました。もう一度話してください。")
            epoch = self._voice_epoch
        result = self._speech.transcribe(pcm)
        with self._lock:
            if self._closed or epoch != self._voice_epoch or value["session_id"] != self._session.session_id:
                raise ValueError("音声入力後に停止・入力切替がありました。結果を破棄しました。")
            self._voice_transcripts[value["utterance_id"]] = {"text": result["text"], "at": time.monotonic(), "epoch": epoch}
            while len(self._voice_transcripts) > 32:
                self._voice_transcripts.popitem(last=False)
            return {**result, "session_id": value["session_id"], "utterance_id": value["utterance_id"]}

    def _record(self, event):
        # Persist before acknowledging an event to Session. Logging errors then
        # invoke Session's fail-closed path instead of silently losing evidence.
        self._log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self._log.flush()
        kind = event.get("kind")
        if kind == "request_sent":
            request = event["request"]
            self._requests[request["request_id"]] = deepcopy(request)
            while len(self._requests) > 128:
                self._requests.popitem(last=False)
        elif kind == "response_received":
            response = event["response"]
            request = self._requests.pop(response.get("request_id"), None)
            if (self.mode == "mock" and request and request["operation"] == "play_audio"
                    and response.get("status") == "ok" and not event.get("abandoned")):
                self._audio_sequence += 1
                self._audio_cue = {"request_id": request["request_id"],
                    "proposal_id": request["proposal_id"], "session_id": request["session_id"],
                    "clip": request["payload"]["clip"], "sequence": self._audio_sequence}
        elif kind in ("workflow_cancelled", "workflow_failed", "session_stopped"):
            self._clear_audio()
        elif kind == "gate_event" and event.get("gate_event", {}).get("kind") in ("timeout", "cancelled", "rejected"):
            self._clear_audio()
        elif kind == "gate_event" and event.get("gate_event", {}).get("kind") == "proposal":
            self._result_review = None
        elif kind == "workflow_completed":
            self._result_review = {"session_id": event["session_id"],
                "proposal_id": event["proposal_id"],
                "status": "unverified" if self.confirmation_mode == "handsign" else "pending",
                "signal": self._session.snapshot()["proposal"]["signal"],
                "simulated": self.mode == "mock", "human_reported_motion_completed": False,
                "requested_at": event["at"], "reviewed_at": None}
        elif kind == "human_result_review" and self._result_review is not None:
            self._result_review.update(status="accepted" if event["accepted"] else "rejected",
                reviewed_at=event["at"],
                human_reported_motion_completed=bool(event["accepted"] and self.mode == "live"))

    def _new_session(self):
        self._invalidate_voice()
        if self._locomotion is not None:
            self._locomotion.close()
            self._locomotion = None
        self._locomotion_record = None
        if self._arm_client is not None:
            self._arm_client.close()
            self._arm_client=None
        if self._announcements is not None:
            self._announcements.stop()
        self._stop_sensors()
        bridge = BridgeClient(self.sdk_python, mode=self.mode, interface=self.interface,
                              mock_fault=self.mock_fault, interface_address=self.interface_address,
                              dds_trace_path=self.dds_trace_path or self.run_dir / "dds.log",
                              audio_only=(self.motion_backend=='learned_arm' or
                                  (self.motion_backend=='builtin' and self.mode=='live' and not self.enable_arm_output)),
                              require_builtin_actions=self.motion_backend=='builtin')
        self._bridge = bridge
        try:
            bridge.start()
            router = BridgeRouter(bridge)
            self._session = Session(router.endpoint('legacy'), event_sink=self._record, voice_mode="wav_ja",
                                    confirm_timeout=15.0, persona=self.persona,
                                    voice=self.voice, speech_rate=self.speech_rate,
                                    confirmation_mode=self.confirmation_mode)
        except BaseException:
            bridge.close()
            raise
        self._requests.clear()
        self._seen_crane_events.clear()
        self._reset_camera_diagnostics()
        self._clear_audio()
        self._input_source, self._input_label = "idle", "UNKNOWN"
        self._last_error = None
        self._errored = False
        self._result_review = None
        self._task_settings = {"task": None, "persona": self.persona, "voice": self.voice,
                               "speech_rate": self.speech_rate, "signals": list(SUPPORTED_SIGNALS)}
        self._filtered_signal = None
        if self.motion_backend=='learned_arm':
            self._arm_client=LearnedArmClient(self.sdk_python,mode=self.mode,profile=self.arm_profile,
                manifest=self.learned_manifest,labels=self.reference_labels,
                interface_address=self.interface_address,enable_arm_output=self.enable_arm_output,
                run_dir=self.run_dir/('arms-'+self._session.session_id))
            self._arm_client.start()
            self._custom_motion=LearnedMotionWorkflow(router.endpoint('custom'),self._custom_registry,
                self._arm_client,event_sink=self._record_custom)
        elif self.motion_backend=='builtin':
            self._custom_motion = BuiltinCraneWorkflow(router.endpoint('custom'), self._custom_registry,
                event_sink=self._record_custom)
        else:
            self._custom_motion = CustomMotionWorkflow(router.endpoint('custom'), self._custom_registry,
                event_sink=self._record_custom, signal_stop_motions=True)
        self._deferred_custom_close = False
        if self.enable_locomotion_output:
            self._locomotion = LocomotionClient(self.sdk_python, mode=self.mode,
                interface_address=self.interface_address, enable_locomotion_output=True,
                run_dir=self.run_dir / ('locomotion-'+self._session.session_id))
            self._locomotion.start()
        self._commands = MotionCommandCoordinator(self._command_stop, self._record_command,
            motion_callback=self._start_custom_command, signal_stop_motions=True,
            locomotion_callback=self._start_locomotion_command, locomotion_active=self._locomotion_busy)
        self._command_audio_meta = {}
        self._camera_notice = None
        self._announcements = AnnouncementPlayer(self.sdk_python, mode=self.mode, interface=self.interface,
                                                 interface_address=self.interface_address,
                                                 run_dir=self.run_dir / ("announcements-" + self._session.session_id))
        if self.mode=='live' and self.motion_backend!='builtin':self._announcements.warmup()

    def _task_idle(self):
        state = self._session.snapshot()
        return (not self._closed and not self._errored and not self._custom_busy() and not self._locomotion_busy() and self._input_source == "idle"
                and self._camera is None and state["phase"] in {"idle", "cancelled", "completed"}
                and not state.get("inflight") and not state.get("requires_result_review")
                and not state.get("requires_operator_check") and not state.get("restart_required")
                and bool(state.get("backend", {}).get("ready")))

    def _task_snapshot(self, now):
        plan = self._display_task_plan(self._task_plans.snapshot(now))
        pending = bool(plan and plan["status"] == "pending")
        idle = self._task_idle()
        return {"task_plan": plan, "task_settings": deepcopy(self._task_settings),
                "can_propose_port_task": idle and not pending,
                "can_decide_port_task": idle and pending and plan["session_id"] == self._session.session_id}

    def _display_task_plan(self, plan):
        if plan is not None and self.confirmation_mode == "handsign":
            plan = deepcopy(plan)
            plan["steps"] = ["作業内容と対象の姿勢を設定する",
                             "PCカメラを開始し、最初に両腕を下げて映す",
                             "認識した合図を復唱する（確認ボタンの操作は不要）",
                             "作業開始を案内し、登録動作で姿勢を返して腕を戻す",
                             "次の合図の前に一度両腕を下げる"]
        return plan

    def _record_task(self, kind, plan, **details):
        self._record({"event_id": "task-" + str(uuid.uuid4()), "kind": kind,
                      "session_id": self._session.session_id, "plan_id": plan["plan_id"],
                      "at": time.monotonic(), "source": plan["source"],
                      "task": plan["task"], "persona": plan["persona"],
                      "voice": plan["voice"], "speech_rate": plan["speech_rate"],
                      "signals": plan["signals"], "physical_motion_completed": False,
                      "robot_commands_sent": False, **details})

    def _propose_port_task(self, *, source, session_id, task="handsign_support",
                           persona="standard", signals=None, instruction="",
                           voice=DEFAULT_VOICE, speech_rate="normal"):
        # Call only under the runtime lock. Text is provenance, not instructions
        # to the executor. The closed schema determines every allowed operation.
        definition = validate_plan(session_id=session_id, task=task, persona=persona,
                                   signals=signals, instruction=instruction, voice=voice, speech_rate=speech_rate)
        if session_id != self._session.session_id:
            raise ValueError("Stale session; read the current state before proposing work")
        if not self._task_idle():
            raise ValueError("Stop the input and resolve the active operation/results before proposing work")
        plan, created = self._task_plans.propose(now=time.monotonic(), source=source, **definition)
        if created:
            try:
                self._record_task("task_plan_proposed", plan)
            except Exception as error:
                self._task_plans.invalidate("logging_failed", time.monotonic())
                self._handle_failure(error)
                raise
        return self._display_task_plan(plan)

    def propose_port_task(self, *, session_id, task="handsign_support", persona="standard",
                          signals=None, instruction="", voice=DEFAULT_VOICE, speech_rate="normal"):
        """Create a reviewable agent proposal without starting camera or SDK work."""
        with self._lock:
            return self._propose_port_task(source="agent", session_id=session_id,
                task=task, persona=persona, signals=signals, instruction=instruction,
                voice=voice, speech_rate=speech_rate)

    def _observe_for_task(self, label, confidence, now):
        if self._custom_busy() or self._locomotion_busy():
            return
        allowed = label not in SUPPORTED_SIGNALS or label in self._task_settings["signals"]
        self._filtered_signal = None if allowed else label
        self._session.observe(label if allowed else "UNKNOWN", confidence if allowed else 0.0, now)

    def _stop_camera(self):
        if self._camera is not None:
            self._camera.stop(timeout=2.0)
            self._camera_status = deepcopy(self._camera.snapshot())
            if not self._camera_status.get("thread_alive", False):
                self._camera = None
        self._camera_started_at = self._camera_sequence = None

    def _change_source(self):
        self._stop_locomotion('source_changed')
        self._stop_custom('source_changed')
        self._invalidate_voice()
        self._camera_notice = None
        self._reset_announcements()
        self._input_source, self._input_label = "idle", "UNKNOWN"
        self._clear_audio()
        if not self._session.snapshot().get("requires_result_review"):
            self._session.cancel("source_changed")
        self._stop_camera()
        if self._camera is not None:
            raise RuntimeError("カメラの終了待ちです。終了してから入力を切り替えてください。")

    def _camera_failure(self, message):
        self._stop_locomotion('camera_error')
        self._stop_custom('camera_error')
        self._last_error = str(message)
        self._input_source, self._input_label = "idle", "UNKNOWN"
        self._clear_audio()
        try:
            self._session.cancel("camera_error")
        finally:
            self._stop_camera()
        self._camera_status["error"] = str(message)

    def _step(self):
        now = time.monotonic()
        if self._deferred_custom_close:
            self._stop_locomotion('application_stop')
            self._tick_locomotion()
            self._custom_motion.tick()
            if not self._custom_busy():
                self._session.stop(now)
                self._deferred_custom_close = False
            return
        if self._view_at is not None and not self._view_disconnected and now - self._view_at >= self.view_timeout:
            # Apply cancellation before polling a reply that could otherwise
            # advance reply_settling into a new gesture after the UI vanished.
            self._view_disconnected = True
            self._invalidate_voice()
            self._stop_locomotion('ui_disconnected')
            self._stop_custom('ui_disconnected')
            self._input_source, self._input_label = "idle", "UNKNOWN"
            self._clear_audio()
            try:
                # Preserve a finished/stopped result when no interaction is
                # active. Only a live workflow needs a cancellation event.
                if self._session.snapshot()["phase"] not in {"idle", "completed", "cancelled", "failed", "stopped"}:
                    self._session.cancel("ui_disconnected", now)
            finally:
                self._stop_camera()
                self._stop_sensors()
                if self._announcements is not None:
                    self._announcements.stop()
            return
        self._tick_locomotion()
        if self._sensors is not None:
            self._sensor_status = self._sensors.snapshot()
            warning = self._sensor_status.get("warning", {})
            warning['audio_enabled'] = self.enable_surroundings_audio
            sequence = warning.get("alarm_sequence", 0)
            event_id = self._sensor_epoch + ":" + str(sequence) if sequence else None
            warning["event_id"] = event_id
            if event_id and event_id != self._last_warning_event and warning.get("level") in {"notice", "warning"}:
                self._last_warning_event = event_id
                people = self._sensor_status.get("camera", {}).get("people_count") or 0
                intent = "NOTICE_PERSON" if people > 0 else "NOTICE_OBSTACLE"
                self._warning_audio_meta = (self._announcement_meta(intent, "sensor-" + str(event_id),
                    allow_g1=self._sensor_status.get("mode") == "live")
                    if self.enable_surroundings_audio else None)
                warning["audio"] = self._warning_audio_meta
                warning["echo_text"] = announcement_text(intent, self.persona)
                self._record({"kind": "surroundings_warning", "event_id": "warning-"+str(uuid.uuid4()),
                              "session_id": self._session.session_id, "at": now, "warning": deepcopy(warning),
                              "physical_motion_completed": False, "motion_commands_sent": False})
            if event_id == self._last_warning_event and warning.get("level") in {"notice", "warning"}:
                warning["audio"] = deepcopy(self._warning_audio_meta)
        if self._input_source == "demo":
            self._observe_for_task(self._input_label, 1.0, now)
        elif self._input_source == "camera":
            state = self._camera.snapshot()
            self._camera_status = deepcopy(state)
            self._observe_camera_diagnostic(state, now)
            if state.get("error"):
                self._camera_failure(state["error"])
                return
            if (self.motion_backend in ('learned_arm','builtin') and state.get('state') != 'starting'
                    and state.get('recognition_scheme') != 'crane'):
                self._camera_failure('このモードでは港湾合図の認識結果だけを受け付けます。')
                return
            observed_at = state.get("at")
            if observed_at is None and state.get("state") == "starting" and now - self._camera_started_at <= 5.0:
                self._session.tick(now)
                return
            if (type(observed_at) not in (int, float) or not math.isfinite(observed_at)
                    or observed_at > now + .1 or now - observed_at > .5 or not state.get("running")):
                self._camera_failure("カメラの観測が止まったため、確認待ちを取り消しました。")
                return
            sequence = state.get("sequence")
            if sequence != self._camera_sequence:
                self._camera_sequence = sequence
                self._input_label = state["label"]
                # The source timestamp determines freshness; Session itself is
                # advanced using one current monotonic clock in serial order.
                if state.get("recognition_scheme", "demo") == "crane":
                    # Crane candidates never become the legacy CALL/DONE actions.
                    self._session.tick(now)
                    crane = state.get("crane_result") or {}
                    event = self._take_crane_event(crane, now)
                    if event:
                        intent = event['intent']
                        spoken_intent = self._camera_announcement_intent(intent, 'camera')
                        identity = "camera-" + str(uuid.uuid4())
                        routed = self._start_custom_command({'intent':intent,'source':'camera','command_id':identity,
                            'reference_id':event.get('reference_id')})
                        self._camera_notice = {"command_id": identity, "intent": intent, "announcement_intent": spoken_intent, "at": now,
                            "state": routed['state'], "source": "camera", "motion_dispatched": False,
                            "reason":routed.get('reason'),'custom_workflow_started':routed.get('custom_workflow_started',False),
                            "echo_text": announcement_text(spoken_intent, self.persona),
                            "audio": None if routed.get('custom_workflow_started') else self._announcement_meta(spoken_intent, identity)}
                else:
                    self._observe_for_task(state["label"], state["confidence"], now)
            else:
                self._session.tick(now)
        else:
            self._session.tick(now)
        # Source/view freshness and cancellation must win before an audio
        # timer can advance a custom motion into its execute RPC.
        if self._custom_motion is not None:
            self._custom_motion.tick()

    def _handle_failure(self, error):
        self._invalidate_voice()
        self._stop_locomotion('runtime_error')
        self._last_error = str(error)
        self._errored = True
        self._input_source, self._input_label = "idle", "UNKNOWN"
        self._clear_audio()
        try:
            self._drain_custom_stop('runtime_error')
            self._session.stop()
        except Exception as cleanup_error:
            self._last_error += f"; shutdown: {cleanup_error}"
            self._bridge.close()
        try:
            self._stop_camera()
            self._stop_sensors()
            if self._announcements is not None:
                self._announcements.stop()
        except Exception as cleanup_error:
            self._last_error += f"; camera shutdown: {cleanup_error}"

    def _loop(self):
        while not self._quit.wait(.03):
            with self._lock:
                if self._closed:
                    break
                if not self._errored:
                    try:
                        self._step()
                    except Exception as error:
                        self._handle_failure(error)

    def snapshot(self):
        with self._lock:
            state = self._session.snapshot()
            state["last_events"] = state["last_events"][-20:]
            camera = self._camera.snapshot() if self._camera is not None else self._camera_status
            state["desk"] = {"mode": self.mode, "input_source": self._input_source,
                "motion_backend":self.motion_backend,"arm_profile":self.arm_profile,
                "arm_output_enabled":self.enable_arm_output if self.mode=='live' else False,
                "input_label": self._input_label, "camera": deepcopy(camera),
                "audio_cue": deepcopy(self._audio_cue), "audio_epoch": self._audio_epoch,
                "log_file": str(self.log_file), "last_error": self._last_error,
                "viewer_connected": None if self._view_at is None else not self._view_disconnected,
                "view_timeout": self.view_timeout,
                "persona": self.persona, "confirmation_mode": self.confirmation_mode,
                "surroundings_audio_enabled": self.enable_surroundings_audio,
                "result_review": deepcopy(self._result_review),
                "filtered_signal": self._filtered_signal,
                "closed": self._closed, "worker_alive": bool(self._thread and self._thread.is_alive())}
            state["now"] = time.monotonic()
            state["desk"]["camera_diagnostics"] = self._camera_diagnostics_snapshot(camera, state["now"])
            commands = self._commands.snapshot()
            if commands["last_command"] is not None:
                commands["last_command"]["audio"] = self._command_audio_meta.get(commands["last_command"]["command_id"])
            state["desk"].update(command=commands["last_command"], command_history=commands["history"][-20:],
                                 command_catalog=get_command_catalog(signal_stop_motions=True), voice_input=self._speech.status(),
                                 command_input={"available": not self._closed, "motion_execution_available": False})
            state["desk"].update(camera_notice=deepcopy(self._camera_notice), sensors=deepcopy(self._sensor_status),
                                 announcements=self._announcements.snapshot() if self._announcements is not None else None)
            state['desk']['custom_motion'] = {'registry':self._custom_registry.snapshot(),
                'workflow':self._custom_motion.snapshot() if self._custom_motion else None,
                'deferred_application_stop':self._deferred_custom_close}
            state['desk']['locomotion'] = self._locomotion_snapshot()
            state.update(self._task_snapshot(state["now"]))
            return state

    def view_heartbeat(self):
        """Mark an authenticated view as present without mutating recognition."""
        with self._lock:
            if not self._closed:
                self._view_at = time.monotonic()
                self._view_disconnected = False

    def integration_snapshot(self):
        """Read workflow and retained events without acting as a human viewer.

        Consumers must sanitize this internal snapshot before exposing it as
        agent tool output. In particular, SDK diagnostics and paths are not
        part of the integration contract. This method never ticks the Session.
        """
        with self._lock:
            state = self._session.snapshot()
            state["integration"] = {
                "mode": self.mode,
                "input_source": self._input_source,
                "viewer_connected": None if self._view_at is None else not self._view_disconnected,
                "closed": self._closed,
                "result_review": deepcopy(self._result_review),
                "persona": self.persona,
                "confirmation_mode": self.confirmation_mode,
            }
            state["now"] = time.monotonic()
            state.update(self._task_snapshot(state["now"]))
            return state

    def cancel_pending_from_integration(self, session_id, proposal_id):
        """Cancel only a correlated proposal whose arm request is unsent.

        This capability is deliberately narrower than the human UI's cancel.
        It cannot release a held arm, interrupt an arm request, acknowledge a
        proposal, create an observation, or keep the human-view lease alive.
        """
        with self._lock:
            if self._closed:
                raise ValueError("Application is closed")
            state = self._session.snapshot()
            if not isinstance(session_id, str) or session_id != state["session_id"]:
                raise ValueError("Stale session; read the latest hand-sign state")
            if not isinstance(proposal_id, str) or not proposal_id or proposal_id != state["proposal_id"]:
                raise ValueError("Stale proposal; read the latest hand-sign state")
            inflight = state.get("inflight")
            if (state["phase"] not in PRE_MOTION or state["restart_required"]
                    or state["requires_operator_check"]
                    or (inflight is not None and inflight["request"]["operation"] in ("gesture", "release"))):
                raise ValueError("Only an active proposal before arm dispatch can be cancelled")
            try:
                self._clear_audio()
                self._session.cancel("integration_cancel")
            except Exception as error:
                self._handle_failure(error)
                raise RuntimeError("Integration cancellation failed; inspect the operator screen") from error
            return self.integration_snapshot()

    def frame(self):
        with self._lock:
            if self._input_source != "camera" or self._camera is None:
                return None
            return self._camera.frame()

    def _validate_action(self, value):
        if not isinstance(value, dict):
            raise ValueError("action must be a JSON object")
        action = value.get("action")
        if not isinstance(action, str) or action not in ACTION_FIELDS:
            raise ValueError("unsupported action")
        allowed = {"action", "session_id"} | ACTION_FIELDS[action]
        if set(value) - allowed:
            raise ValueError("unexpected action fields")
        if not isinstance(value.get("session_id"), str) or value["session_id"] != self._session.session_id:
            raise ValueError("表示が古くなっています。最新の画面を確認してください。")
        if action in ("confirm", "reject", "result_review"):
            proposal = value.get("proposal_id")
            if not isinstance(proposal, str) or proposal != self._session.snapshot()["proposal_id"]:
                raise ValueError("確認対象が変わっています。最新の候補を確認してください。")
        if action == "result_review":
            if type(value.get("accepted")) is not bool:
                raise ValueError("accepted must be a boolean")
            if self._result_review is None or self._result_review["status"] != "pending":
                raise ValueError("確認待ちの動作結果はありません。")
        if action == "restart" and (not isinstance(value.get("persona", self.persona), str)
                                    or value.get("persona", self.persona) not in PERSONAS):
            raise ValueError("unsupported persona")
        if action == "restart":
            validate_voice(value.get("voice", self.voice), value.get("speech_rate", self.speech_rate))
        if action == "demo" and (not isinstance(value.get("label"), str) or value["label"] not in LABELS):
            raise ValueError("unsupported demo label")
        if action == "camera_start":
            if type(value.get("index", 0)) is not int or not 0 <= value.get("index", 0) <= 9:
                raise ValueError("camera index must be between 0 and 9")
            if value.get("variant", "lite") not in ("lite", "full") or type(value.get("mirror", True)) is not bool:
                raise ValueError("invalid camera configuration")
            if value.get("recognition_scheme", "demo") not in ("demo", "crane"):
                raise ValueError("unsupported recognition scheme")
        if action == "command_submit":
            normalize_command_request({key: value.get(key) for key in ("text", "source", "utterance_id")})
        if action == "sensor_start":
            if value.get("mode") not in ("mock", "live") or (value.get("mode") == "live" and self.mode != "live"):
                raise ValueError("実センサーを使うには、接続先を指定した実機モードで起動してください。")
        if action == "task_propose_manual":
            validate_plan(session_id=value["session_id"], persona=value.get("persona", self.persona),
                          signals=value.get("signals", list(SUPPORTED_SIGNALS)),
                          voice=value.get("voice", self.voice), speech_rate=value.get("speech_rate", self.speech_rate),
                          instruction=value.get("instruction", "画面の手動設定から港湾合図支援を提案"))
            if not self._task_idle():
                raise ValueError("入力を停止し、進行中の操作・結果確認を終えてから提案してください。")
        if action in ("task_accept", "task_reject"):
            self._task_plans.require_pending(value.get("plan_id"), value["session_id"], time.monotonic())
            if not self._task_idle():
                raise ValueError("進行中の操作・結果確認を終えてから計画を確認してください。")
        return action

    def action(self, value):
        with self._lock:
            if self._closed:
                raise RuntimeError("アプリは終了しています。")
            action = self._validate_action(value)
            if self.motion_backend in ('learned_arm','builtin') and (action=='demo' or
                    (action=='camera_start' and value.get('recognition_scheme','crane')!='crane')):
                raise ValueError('この起動モードはクレーン合図専用です。港湾合図の入力を選択してください。')
            if action == "command_submit":
                payload = {key: value[key] for key in ("text", "source", "utterance_id")}
                if payload["source"] == "voice":
                    transcript = self._voice_transcripts.get(payload["utterance_id"])
                    if (not transcript or transcript["text"] != payload["text"]
                            or transcript["epoch"] != self._voice_epoch
                            or time.monotonic() - transcript["at"] > 30):
                        raise ValueError("音声の結果が古いか一致しません。もう一度話してください。")
                record = self._commands.submit(payload, persona=self.persona)
                if record.get('domain') != 'locomotion' and record.get("recognized") and not record.get("duplicate") and not record.get('custom_workflow_started'):
                    self._command_audio_meta[record["command_id"]] = self._announcement_meta(record["intent"], record["command_id"])
                return self.snapshot()
            if action == "sensor_stop":
                self._stop_sensors()
                self._reset_announcements()
                return self.snapshot()
            if action == "sensor_start":
                if self._sensors is not None:
                    previous = self._sensors.snapshot()
                    # A timed-out stop clears running before releasing ownership.
                    # Check both the monitor thread and its actual source process
                    # and reader threads before replacing the old facade.
                    source = getattr(self._sensors, "source", None)
                    source_state = source.snapshot() if source is not None else {}
                    if (any(previous.get(key) for key in ("running", "thread_alive", "worker_alive"))
                            or any(source_state.get(key) for key in ("running", "thread_alive", "worker_alive"))):
                        raise ValueError("前の周囲監視の処理が終了していません。終了を待ってから再開してください。")
                from sensor_source import G1SensorSource
                from surroundings_monitor import SurroundingsMonitor
                self._sensor_epoch = str(uuid.uuid4())
                self._last_warning_event = None
                self._warning_audio_meta = None
                self._sensors = SurroundingsMonitor(G1SensorSource(mode=value["mode"],
                    interface_address=self.interface_address, sdk_python=self.sdk_python,
                    transport=self.sensor_transport if value['mode']=='live' else 'sdk',
                    ssh_config_path=self.sensor_ssh_config))
                self._sensors.start()
                self._sensor_status = self._sensors.snapshot()
                return self.snapshot()
            if action == "demo" and self.mode != "mock":
                raise ValueError("実機モードでは模擬入力を使用できません。")
            current = self._session.snapshot()
            if self._locomotion_busy() and action in {'demo','camera_start','restart','task_accept'}:
                raise ValueError('G1の移動・停止処理が進行中、または機体の状態が未確認です。')
            if self._custom_busy() and action in {'demo','camera_start','restart','task_accept'}:
                raise ValueError('独自モーションの応答・停止処理が進行中です。終了を待ってください。')
            if (action == 'restart' and self.mode == 'live' and self._custom_motion is not None
                    and self._custom_motion.snapshot()['requires_operator_check']):
                raise ValueError('独自モーションの実機状態が未確認です。現地で確認してください。')
            task = self._task_plans.snapshot(time.monotonic())
            if task and task["status"] == "pending" and action in ("demo", "camera_start", "restart"):
                raise ValueError("作業計画を承認または却下してから、入力を開始してください。")
            if current["restart_required"] and action not in ("restart", "stop", "cancel", "camera_stop", "result_review"):
                raise ValueError("新しいセッションを開始してから操作してください。")
            if self._result_review is not None and self._result_review["status"] == "pending":
                if action in ("restart", "confirm", "reject", "cancel", "camera_start") or (action == "demo" and value["label"] != "UNKNOWN"):
                    raise ValueError("前の動作結果を確認してから、次の合図に進んでください。")
            active_motion = (current["phase"] == "holding" or
                (current.get("inflight") is not None and
                 current["inflight"]["request"]["operation"] in ("gesture", "release")))
            if action == "restart" and self.mode == "live" and (current["requires_operator_check"] or active_motion):
                raise ValueError("機体の状態が未確認です。現地で確認してからアプリを起動し直してください。")
            if action == "task_propose_manual":
                self._propose_port_task(source="manual", session_id=value["session_id"],
                    persona=value.get("persona", self.persona),
                    voice=value.get("voice", self.voice), speech_rate=value.get("speech_rate", self.speech_rate),
                    signals=value.get("signals", list(SUPPORTED_SIGNALS)),
                    instruction=value.get("instruction", "画面の手動設定から港湾合図支援を提案"))
                return self.snapshot()
            try:
                if action == "demo":
                    if self._input_source != "demo" or self._input_label != value["label"]:
                        self._change_source()
                        self._input_source, self._input_label = "demo", value["label"]
                elif action == "camera_start":
                    self._change_source()
                    self._camera_scheme = value.get("recognition_scheme", "crane" if self.motion_backend in ('learned_arm','builtin') else "demo")
                    if self._camera_factory is None:
                        from camera_source import CameraSource
                        self._camera = CameraSource(reference_labels_path=self.reference_labels)
                    else:
                        self._camera = self._camera_factory()
                    self._camera_started_at = time.monotonic()
                    camera_options = {"index": value.get("index", 0), "variant": value.get("variant", "lite"), "mirror": value.get("mirror", True)}
                    if "recognition_scheme" in value:
                        camera_options["recognition_scheme"] = value["recognition_scheme"]
                    elif self.motion_backend in ('learned_arm','builtin'):
                        camera_options['recognition_scheme']='crane'
                    self._camera.start(**camera_options)
                    self._input_source = "camera"
                    self._last_error = None
                elif action == "camera_stop":
                    self._change_source()
                elif action in ("confirm", "reject"):
                    self._session.respond(action == "confirm", value["proposal_id"])
                elif action == "result_review":
                    self._session.record_result_review(value["accepted"], value["proposal_id"],
                                                       simulated=self.mode == "mock")
                    if not value["accepted"]:
                        self._input_source, self._input_label = "idle", "UNKNOWN"
                        self._clear_audio()
                        self._stop_camera()
                elif action == "cancel":
                    self._invalidate_voice()
                    self._stop_locomotion('operator_cancel')
                    self._clear_audio()
                    self._stop_custom('operator_cancel')
                    self._session.cancel("operator_cancel")
                elif action == "stop":
                    self._stop_locomotion('application_stop')
                    self._invalidate_voice()
                    self._task_plans.invalidate("application_stopped", time.monotonic())
                    self._clear_audio()
                    self._input_source, self._input_label = "idle", "UNKNOWN"
                    try:
                        if self._stop_custom('application_stop') and self._custom_busy():
                            self._deferred_custom_close = True
                        else:
                            self._session.stop()
                    finally:
                        self._stop_camera()
                        self._stop_sensors()
                        self._announcements.stop()
                elif action == "restart":
                    self._task_plans.invalidate("session_restarted", time.monotonic())
                    self._clear_audio()
                    self._input_source, self._input_label = "idle", "UNKNOWN"
                    self._stop_camera()
                    if self._camera is not None:
                        raise RuntimeError("カメラがまだ終了していません。")
                    self._session.stop()
                    self.persona = value.get("persona", self.persona)
                    self.voice = value.get("voice", self.voice)
                    self.speech_rate = value.get("speech_rate", self.speech_rate)
                    self._new_session()
                    if self._view_at is not None:
                        self._view_at = time.monotonic()
                        self._view_disconnected = False
                elif action in ("task_accept", "task_reject"):
                    decided_at = time.monotonic()
                    plan = self._task_plans.require_pending(value["plan_id"], value["session_id"], decided_at)
                    accepted = action == "task_accept"
                    self._record_task("task_plan_decision", plan, accepted=accepted)
                    if accepted:
                        # Only a human UI decision reaches this block. Initialize
                        # a fresh correlated session, but keep all inputs stopped.
                        self._session.stop()
                        self.persona = plan["persona"]
                        self.voice, self.speech_rate = plan["voice"], plan["speech_rate"]
                        self._new_session()
                        self._task_settings = {"task": plan["task"], "persona": plan["persona"],
                                               "voice": plan["voice"], "speech_rate": plan["speech_rate"],
                                               "signals": list(plan["signals"])}
                        if self._view_at is not None:
                            self._view_at = time.monotonic()
                            self._view_disconnected = False
                    decided = self._task_plans.decide(accepted, plan["plan_id"], plan["session_id"],
                        now=decided_at, applied_session_id=self._session.session_id if accepted else None)
                    self._record_task("task_plan_accepted" if accepted else "task_plan_rejected", decided)
                return self.snapshot()
            except Exception as error:
                self._handle_failure(error)
                raise

    def close(self):
        self._quit.set()
        with self._lock:
            if not self._closed:
                self._invalidate_voice()
                self._closed = True
                self._input_source, self._input_label = "idle", "UNKNOWN"
                self._clear_audio()
                try:
                    if self._locomotion is not None:
                        self._locomotion.close()
                    self._drain_custom_stop('application_close')
                    self._session.stop()
                finally:
                    try:
                        self._stop_camera()
                        self._stop_sensors()
                        if self._announcements is not None:
                            self._announcements.stop()
                        if self._arm_client is not None:
                            self._arm_client.close()
                    finally:
                        self._log.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
