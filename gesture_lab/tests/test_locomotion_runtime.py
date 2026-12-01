"""Desk integration for language locomotion; all transport and input are fake.

This suite stops the periodic application thread and steps the real runtime
explicitly. No subprocess, DDS, camera, microphone, or speech model is started.
"""
import base64
from copy import deepcopy
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from desk_runtime import DeskRuntime
from test_desk_runtime import FakeBridge, FakeAnnouncements, fast_session
from test_multimodal_runtime import CraneCamera, FakeSpeech


class FakeLocomotion:
    instances = []

    def __init__(self, executable, *, mode, **options):
        self.mode, self.options = mode, options
        self.ready = self.busy = self.closed = self._stop_latched = False
        self.moves, self.stops, self.replies = [], [], []
        self.phase, self.error, self.reason = "idle", None, None
        self.pending = self.requires_operator_check = False
        self.tick_count = self.close_count = 0
        self.on_move = None
        self.instances.append(self)

    def start(self):
        self.ready = True

    def move(self, direction, session_id, **fields):
        if self.on_move:
            self.on_move()
        self.moves.append(dict(direction=direction, session_id=session_id, **fields))
        self.busy, self.phase = True, "moving"
        return fields["request_id"]

    def stop(self, session_id, reason="operator_stop"):
        if self._stop_latched:
            return "stop-one"
        self.stops.append({"session_id": session_id, "reason": reason})
        self._stop_latched, self.busy, self.pending = True, True, True
        self.phase, self.reason = "stopping", reason
        return "stop-one"

    def finish(self, phase="finished_unverified"):
        self.busy = self.pending = False
        self.phase = phase

    def tick(self):
        self.tick_count += 1

    def poll(self):
        values, self.replies = self.replies, []
        return values

    def snapshot(self):
        return {"ready": self.ready and not self.closed, "mode": self.mode,
                "busy": self.busy, "has_pending": self.pending,
                "stop_pending": self.pending and self._stop_latched,
                "requires_operator_check": self.requires_operator_check,
                "error": self.error,
                "status": {"phase": self.phase, "reason": self.reason},
                "physical_motion_completed": False}

    def close(self):
        self.close_count += 1
        self.closed, self.ready = True, False


class LocomotionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        FakeLocomotion.instances = []
        patch("desk_runtime.BridgeClient", FakeBridge).start()
        patch("desk_runtime.AnnouncementPlayer", FakeAnnouncements).start()
        patch("desk_runtime.LocomotionClient", FakeLocomotion).start()
        patch("desk_runtime.LocalSpeechInput", FakeSpeech).start()
        patch("desk_runtime.Session", fast_session).start()
        # Fail immediately if a future refactor bypasses the fake boundaries.
        for target in ("locomotion_client.LocomotionClient.__init__",
                       "announcement_player.AnnouncementPlayer.__init__",
                       "desk_runtime.LearnedArmClient"):
            guard = patch(target, side_effect=AssertionError("Real transport in offline test")).start()
            self.addCleanup(guard.assert_not_called)

    def make(self, **kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        options = {"motion_backend": "builtin", "enable_locomotion_output": True,
                   "confirmation_mode": "handsign", **kwargs}
        runtime = DeskRuntime(run_dir=temporary.name, camera_factory=CraneCamera, **options)
        self.addCleanup(runtime.close)
        runtime._quit.set()
        runtime._thread.join(1)
        self.assertFalse(runtime._thread.is_alive())
        return runtime

    def action(self, runtime, action, **fields):
        return runtime.action({"action": action, "session_id": runtime.snapshot()["session_id"], **fields})

    def command(self, runtime, text="G1、前へ20センチ", identity="move-one", source="text"):
        return self.action(runtime, "command_submit", text=text, source=source, utterance_id=identity)

    def camera_event(self, runtime, intent):
        self.action(runtime, "camera_start", recognition_scheme="crane")
        runtime._camera.push("UNKNOWN", .99)
        runtime._camera.value["crane_result"] = {
            "recognizer_run_id": str(uuid.uuid4()), "event_valid": True,
            "latest_event": {"sequence": 1, "intent": intent,
                             "observed_at": time.monotonic(), "confidence": .99}}
        runtime._step()

    def test_disabled_flag_creates_no_locomotion_transport_or_crane_fallback(self):
        runtime = self.make(enable_locomotion_output=False)
        state = self.command(runtime)
        self.assertEqual(FakeLocomotion.instances, [])
        self.assertEqual(state["desk"]["locomotion"]["phase"], "disabled")
        self.assertFalse(state["desk"]["locomotion"]["enabled"])
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_disabled")
        self.assertEqual(runtime._bridge.requests, [])
        self.assertEqual(runtime._announcements.calls, [])
        # Disabling locomotion still preserves normal crane language input.
        state = self.command(runtime, "右へ移動", "crane")
        self.assertEqual(state["desk"]["command"]["intent"], "MOVE_RIGHT")
        self.assertTrue(state["desk"]["command"]["custom_workflow_started"])

    def test_explicit_move_stops_camera_before_dispatch_and_duplicate_never_repeats(self):
        runtime = self.make()
        self.action(runtime, "camera_start", recognition_scheme="crane")
        camera = runtime._camera
        runtime._locomotion.on_move = lambda: self.assertTrue(camera.stopped)
        state = self.command(runtime)
        command = state["desk"]["command"]
        self.assertEqual(command["state"], "locomotion_started")
        self.assertEqual(command["domain"], "locomotion")
        self.assertEqual(state["desk"]["input_source"], "idle")
        self.assertIsNone(runtime._camera)
        self.assertEqual(runtime._locomotion.moves, [{
            "direction": "forward", "session_id": state["session_id"],
            "distance_m": .2, "angle_degrees": None, "source": "text",
            "request_id": command["command_id"]}])
        self.command(runtime)
        runtime._step()
        self.assertEqual(len(runtime._locomotion.moves), 1)
        self.assertEqual(runtime._bridge.requests, [])
        self.assertEqual(runtime._announcements.calls, [])

    def test_camera_that_has_not_exited_blocks_dispatch(self):
        runtime = self.make()
        self.action(runtime, "camera_start", recognition_scheme="crane")
        runtime._camera.stuck = True
        state = self.command(runtime)
        self.assertEqual(state["desk"]["command"]["reason"], "camera_stopping")
        self.assertEqual(runtime._locomotion.moves, [])
        runtime._camera.stuck = False

    def test_turn_maps_angle_and_mock_live_have_same_explicit_enable(self):
        for mode in ("mock", "live"):
            with self.subTest(mode=mode):
                runtime = self.make(mode=mode, interface_address="192.168.123.99")
                state = self.command(runtime, "G1、右へ30度旋回")
                self.assertEqual(state["desk"]["command"]["intent"], "LOCOMOTION_TURN")
                move = runtime._locomotion.moves[0]
                self.assertEqual((move["direction"], move["angle_degrees"]), ("turn_right", 30))
                self.assertIsNone(move["distance_m"])
                self.assertTrue(runtime._locomotion.options["enable_locomotion_output"])
                self.assertEqual(runtime._bridge.requests, [])
                runtime.close()

    def test_arm_workflow_blocks_move_and_rejected_move_does_not_queue(self):
        runtime = self.make()
        self.command(runtime, "右へ移動", "arm")
        self.assertTrue(runtime._custom_busy())
        state = self.command(runtime)
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_blocked")
        self.assertEqual(runtime._locomotion.moves, [])
        # A rejected utterance remains rejected after ownership changes.
        with patch.object(runtime, "_custom_busy", return_value=False):
            duplicate = self.command(runtime)
        self.assertEqual(duplicate["desk"]["command"]["command_id"], state["desk"]["command"]["command_id"])
        self.assertEqual(runtime._locomotion.moves, [])

    def test_moving_blocks_second_move_crane_and_source_restart(self):
        runtime = self.make()
        self.command(runtime)
        second = self.command(runtime, "G1、後ろへ10センチ", "second")
        self.assertEqual(second["desk"]["command"]["state"], "locomotion_blocked")
        crane = self.command(runtime, "右へ移動", "crane")
        self.assertEqual(crane["desk"]["command"]["reason"], "locomotion_active")
        for action in ("camera_start", "restart"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.action(runtime, action)
        runtime._locomotion.finish()
        runtime._step()
        self.assertEqual(len(runtime._locomotion.moves), 1)
        self.assertEqual(runtime._bridge.requests, [])

    def test_arm_unknown_physical_state_blocks_even_after_bridge_ownership_ends(self):
        runtime = self.make()
        status = deepcopy(runtime._custom_motion.snapshot())
        status.update(owns_bridge=False, requires_operator_check=True)
        with patch.object(runtime._custom_motion, "snapshot", return_value=status):
            state = self.command(runtime)
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_blocked")
        self.assertEqual(runtime._locomotion.moves, [])

    def test_camera_crane_and_forged_locomotion_events_never_walk(self):
        for intent in ("MOVE_RIGHT", "LOCOMOTION_MOVE"):
            with self.subTest(intent=intent):
                runtime = self.make()
                self.camera_event(runtime, intent)
                self.assertEqual(runtime._locomotion.moves, [])
                if intent == "MOVE_RIGHT":
                    self.assertEqual(runtime._custom_motion.snapshot()["context"]["source"], "camera")
                    self.assertTrue(any(r["operation"] == "gesture" for r in runtime._bridge.requests))
                else:
                    self.assertEqual(runtime._bridge.requests, [])
                runtime.close()
        runtime = self.make()
        with self.assertRaises(ValueError):
            self.command(runtime, source="camera")
        self.assertEqual(runtime._locomotion.moves, [])

    def test_voice_requires_fresh_exact_server_transcript(self):
        runtime = self.make()
        text = "G1、前へ20センチ"
        with self.assertRaises(ValueError):
            self.command(runtime, text, "voice", "voice")
        runtime._speech.transcribe = lambda pcm: {"text": text, "confidence": .95, "local_only": True}
        runtime.transcribe({"session_id": runtime.snapshot()["session_id"], "utterance_id": "voice",
            "sample_rate": 16000, "pcm_base64": base64.b64encode(b"\0\1" * 3200).decode("ascii")})
        with self.assertRaises(ValueError):
            self.command(runtime, "G1、後ろへ20センチ", "voice", "voice")
        runtime._voice_transcripts["voice"]["at"] -= 31
        with self.assertRaises(ValueError):
            self.command(runtime, text, "voice", "voice")
        runtime._voice_transcripts["voice"]["at"] = time.monotonic()
        state = self.command(runtime, text, "voice", "voice")
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_started")
        self.assertEqual(runtime._locomotion.moves[0]["source"], "voice")
        # Dispatch invalidates all pre-move speech results, including this one.
        with self.assertRaises(ValueError):
            self.command(runtime, text, "voice", "voice")
        self.assertEqual(len(runtime._locomotion.moves), 1)

    def test_language_stop_and_plain_stop_during_move_request_only_locomotion_stop(self):
        for phrase in ("G1、停止", "停止"):
            with self.subTest(phrase=phrase):
                runtime = self.make()
                self.command(runtime)
                state = self.command(runtime, phrase, "stop")
                self.assertEqual(state["desk"]["command"]["state"], "locomotion_stopping")
                self.assertEqual(runtime._locomotion.stops[0]["reason"], "language_stop")
                self.assertEqual(runtime._bridge.requests, [])
                self.assertFalse(state["desk"]["command"]["robot_emergency_stop_executed"])
                self.command(runtime, phrase, "stop")
                self.assertEqual(len(runtime._locomotion.stops), 1)
                runtime.close()

    def test_application_stop_cancel_and_source_end_stop_active_locomotion(self):
        for action, reason in (("stop", "application_stop"), ("cancel", "operator_cancel"),
                               ("camera_stop", "source_changed")):
            with self.subTest(action=action):
                runtime = self.make()
                self.command(runtime)
                self.action(runtime, action)
                self.assertEqual(runtime._locomotion.stops[0]["reason"], reason)
                self.assertEqual(len(runtime._locomotion.moves), 1)
                runtime.close()

    def test_view_timeout_stops_before_progressing_and_blocks_late_input(self):
        runtime = self.make()
        runtime.view_heartbeat()
        self.command(runtime)
        ticks = runtime._locomotion.tick_count
        runtime._view_at = time.monotonic() - runtime.view_timeout - 1
        runtime._step()
        self.assertEqual(runtime._locomotion.tick_count, ticks)
        self.assertEqual(runtime._locomotion.stops[0]["reason"], "ui_disconnected")
        self.assertFalse(runtime.snapshot()["desk"]["viewer_connected"])
        state = self.command(runtime, "G1、右へ10センチ", "late")
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_blocked")
        self.assertEqual(len(runtime._locomotion.moves), 1)

    def test_close_closes_transport_once_and_leaves_no_runtime_thread(self):
        runtime = self.make()
        self.command(runtime)
        client = runtime._locomotion
        runtime.close()
        runtime.close()
        self.assertTrue(client.closed)
        self.assertEqual(client.close_count, 1)
        self.assertFalse(runtime._thread.is_alive())
        self.assertTrue(runtime._bridge.closed)
        with self.assertRaises(RuntimeError):
            self.command(runtime, identity="after-close")

    def test_stop_cancel_disconnect_and_error_invalidate_old_voice_even_after_transport_finishes(self):
        for reason in ("language_stop", "stop", "cancel", "disconnect", "error"):
            with self.subTest(reason=reason):
                runtime = self.make()
                self.command(runtime)
                text = "G1、右へ10センチ"
                runtime._speech.transcribe = lambda pcm: {"text": text, "confidence": .95}
                runtime.transcribe({"session_id": runtime.snapshot()["session_id"], "utterance_id": "old-voice",
                    "sample_rate": 16000, "pcm_base64": base64.b64encode(b"\0\1" * 3200).decode("ascii")})
                if reason == "language_stop":
                    self.command(runtime, "G1、停止", "stop")
                elif reason == "disconnect":
                    runtime._view_at = time.monotonic() - runtime.view_timeout - 1
                    runtime._step()
                elif reason == "error":
                    runtime._handle_failure(RuntimeError("fixture application error"))
                else:
                    self.action(runtime, reason)
                runtime._locomotion.finish("stopped_unverified")
                with self.assertRaises(ValueError):
                    self.command(runtime, text, "old-voice", "voice")
                self.assertEqual(len(runtime._locomotion.moves), 1)
                runtime.close()

    def test_ui_schema_translates_pending_failure_terminal_and_never_claims_physical_completion(self):
        runtime = self.make()
        status = runtime.snapshot()["desk"]["locomotion"]
        self.assertEqual(status["format"], "g1_locomotion_status/v1")
        self.assertEqual(status["phase"], "idle")
        self.assertTrue(status["enabled"])
        self.assertTrue(status["nominal_only"])
        self.assertFalse(status["camera_control_enabled"])
        self.assertEqual(status["limits"], {"translation_m": .3, "rotation_deg": 30,
                                          "linear_m_s": .1, "angular_rad_s": .15})
        self.command(runtime)
        client = runtime._locomotion
        client.phase, client.pending = "idle", True
        self.assertEqual(runtime.snapshot()["desk"]["locomotion"]["phase"], "starting")
        client._stop_latched = True
        self.assertEqual(runtime.snapshot()["desk"]["locomotion"]["phase"], "stopping")
        client.finish()
        final = runtime.snapshot()
        self.assertEqual(final["desk"]["locomotion"]["phase"], "finished_unverified")
        self.assertFalse(final["desk"]["command"]["physical_motion_completed"])
        self.assertFalse(final["desk"]["locomotion"]["transport"]["physical_motion_completed"])
        client.error = "fixture transport lost"
        client.requires_operator_check = True
        failed = runtime.snapshot()["desk"]["locomotion"]
        self.assertEqual(failed["phase"], "failed")
        self.assertTrue(failed["busy"])
        self.assertEqual(failed["error"], client.error)
        state = self.command(runtime, "G1、右へ10センチ", "after-failure")
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_blocked")

    def test_unexpected_callback_error_is_cached_and_not_claimed_as_no_dispatch(self):
        runtime = self.make()
        def fail():
            raise OSError("fixture transport interruption")
        runtime._locomotion.on_move = fail
        state = self.command(runtime)
        self.assertEqual(state["desk"]["command"]["state"], "locomotion_failed")
        runtime._locomotion.on_move = None
        duplicate = self.command(runtime)
        self.assertEqual(duplicate["desk"]["command"]["command_id"], state["desk"]["command"]["command_id"])
        self.assertEqual(runtime._locomotion.moves, [])


if __name__ == "__main__":
    unittest.main()
