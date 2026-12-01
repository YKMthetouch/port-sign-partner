"""Desk orchestration tests using in-memory bridges and cameras only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from session import Session
from desk_runtime import DeskRuntime


class FakeBridge:
    instances = []

    def __init__(self, executable, *, mode, **kwargs):
        self.mode = mode
        self.source = "mock_sdk" if mode == "mock" else "live_sdk"
        self.ready = self.busy = self.closed = False
        self.requests, self.responses = [], []
        self.autorespond = True
        self.options = kwargs
        FakeBridge.instances.append(self)

    def start(self, timeout=None):
        self.ready = True
        return {"mode": self.mode, "source": self.source}

    def snapshot(self):
        return {"ready": self.ready, "mode": self.mode, "source": self.source,
                "busy": self.busy, "alive": not self.closed}

    def submit(self, request):
        if self.busy or not self.ready:
            raise RuntimeError("bridge unavailable")
        self.requests.append(deepcopy(request))
        self.busy = True
        if self.autorespond:
            self.respond()

    def respond(self):
        request = self.requests[-1]
        response = {k: request[k] for k in ("version", "session_id", "proposal_id", "request_id", "operation")}
        response.update(status="ok", code=0, source=self.source,
                        api_called=self.mode == "live", physical_motion_completed=False,
                        audio_duration_seconds=0)
        self.responses.append(response)

    def poll(self):
        responses, self.responses = self.responses, []
        if responses:
            self.busy = False
        return responses

    def close(self):
        self.closed = True
        self.ready = self.busy = False


class FakeCamera:
    def __init__(self):
        self.value = {"running": False, "state": "stopped", "error": None,
            "label": "UNKNOWN", "confidence": 0, "at": None,
            "sequence": 0, "thread_alive": False, "people": 0, "inference_ms": 1}
        self.options = None
        self.stopped = False
        self.stuck = False

    def start(self, **kwargs):
        self.options = kwargs
        self.value.update(running=True, state="starting", thread_alive=True)

    def push(self, label="CALL", confidence=1, *, age=0):
        self.value.update(running=True, state="running", label=label, confidence=confidence,
                          at=time.monotonic() - age, sequence=self.value["sequence"] + 1, people=1)

    def snapshot(self):
        return deepcopy(self.value)

    def frame(self):
        return b"mock-jpeg" if self.value["running"] else None

    def stop(self, timeout=2):
        self.stopped = True
        self.value.update(running=False, state="error" if self.stuck else "stopped", at=None,
                          label="UNKNOWN", confidence=0, thread_alive=self.stuck)


class FakeAnnouncements:
    """Audio-only test boundary; even live-mode warmup starts no SDK worker."""
    instances = []

    def __init__(self, executable, *, mode, **kwargs):
        self.mode = mode
        self.options = kwargs
        self.calls, self.pending = [], []
        self.seen = set()
        self.stopped = False
        self.warmup_calls = self.stop_calls = 0
        FakeAnnouncements.instances.append(self)

    def warmup(self):
        if not self.stopped:
            self.warmup_calls += 1

    def submit(self, clip, event_id):
        if self.stopped or event_id in self.seen:
            return False
        self.seen.add(event_id)
        self.calls.append((clip, event_id))
        self.pending[:] = [(clip, event_id)]
        return True

    def snapshot(self):
        return {"state": "stopped" if self.stopped else "pending" if self.pending else "idle",
                "source": "g1" if self.mode == "live" else "sdk_mock",
                "thread_alive": False, "pending_count": len(self.pending), "busy": bool(self.pending),
                "motion_commands_sent": False, "audio_playback_completed": False,
                "last_response": None, "error": None}

    def stop(self, timeout=2):
        self.stop_calls += 1
        self.stopped = True
        self.pending.clear()
        return self.snapshot()


def fast_session(bridge, **kwargs):
    return Session(bridge, stable_seconds=0, speech_pause_seconds=0,
                   hold_seconds=.05, **kwargs)


class DeskRuntimeTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances = []
        FakeAnnouncements.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch("desk_runtime.BridgeClient", FakeBridge).start()
        patch("desk_runtime.AnnouncementPlayer", FakeAnnouncements).start()
        # Protect this offline suite if a future path bypasses the injected
        # player. The real constructor must never create a transport worker.
        real_announcements = patch("announcement_player.AnnouncementPlayer.__init__",
            side_effect=AssertionError("Real announcement transport used in an offline test")).start()
        self.addCleanup(real_announcements.assert_not_called)
        patch("desk_runtime.Session", fast_session).start()
        self.cameras = []

    def make(self, **kwargs):
        def camera_factory():
            camera = FakeCamera()
            self.cameras.append(camera)
            return camera
        runtime = DeskRuntime(run_dir=self.temp.name, camera_factory=camera_factory, **kwargs)
        self.addCleanup(runtime.close)
        return runtime

    def act(self, runtime, action, **fields):
        return runtime.action({"action": action, "session_id": runtime.snapshot()["session_id"], **fields})

    def wait(self, runtime, predicate, timeout=2):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = runtime.snapshot()
            if predicate(state):
                return state
            time.sleep(.01)
        self.fail("state did not arrive: " + json.dumps(runtime.snapshot(), ensure_ascii=False))

    def test_idle_start_opens_no_camera_and_close_releases_worker(self):
        runtime = self.make()
        state = runtime.snapshot()
        self.assertEqual(state["desk"]["input_source"], "idle")
        self.assertEqual(self.cameras, [])
        self.assertEqual(FakeBridge.instances[0].requests, [])
        runtime.close()
        self.assertTrue(FakeBridge.instances[0].closed)
        self.assertFalse(runtime._thread.is_alive())
        self.assertTrue(runtime.snapshot()["desk"]["closed"])

    def test_demo_full_workflow_logs_and_emits_correlated_audio(self):
        runtime = self.make()
        self.act(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        cue = state["desk"]["audio_cue"]
        self.assertEqual(cue["clip"], "pose_standard_call_echo_metan_normal")
        self.assertEqual(cue["session_id"], state["session_id"])
        self.assertEqual(cue["proposal_id"], state["proposal_id"])
        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
        final = self.wait(runtime, lambda s: s["phase"] == "completed")
        self.assertFalse(final["physical_motion_completed"])
        self.assertEqual([r["operation"] for r in FakeBridge.instances[0].requests],
                         ["play_audio", "play_audio", "gesture", "release"])
        self.assertEqual(final["desk"]["result_review"]["status"], "pending")
        self.assertTrue(final["requires_result_review"])
        rows = [json.loads(line) for line in Path(final["desk"]["log_file"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(r["kind"] == "human_confirmation" for r in rows), 1)
        self.assertNotIn("mock-jpeg", json.dumps(rows))

    def completed(self, runtime, label="CALL"):
        self.act(runtime, "demo", label=label)
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
        return self.wait(runtime, lambda s: s["phase"] == "completed")

    def test_result_review_blocks_next_motion_and_restart_until_human_decision(self):
        runtime = self.make()
        state = self.completed(runtime)
        for action, fields in (("demo", {"label": "DONE"}), ("restart", {}), ("camera_start", {}), ("cancel", {})):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.act(runtime, action, **fields)
        for fields in ({"proposal_id": "old", "accepted": True},
                       {"proposal_id": state["proposal_id"], "accepted": "yes"}):
            with self.assertRaises(ValueError):
                self.act(runtime, "result_review", **fields)
        self.assertEqual(len(FakeBridge.instances[0].requests), 4)
        reviewed = self.act(runtime, "result_review", proposal_id=state["proposal_id"], accepted=True)
        self.assertFalse(reviewed["requires_result_review"])
        self.assertEqual(reviewed["desk"]["result_review"]["status"], "accepted")
        self.assertFalse(reviewed["desk"]["result_review"]["human_reported_motion_completed"])
        with self.assertRaises(ValueError):
            self.act(runtime, "result_review", proposal_id=state["proposal_id"], accepted=True)
        time.sleep(.12)
        self.assertEqual(len(FakeBridge.instances[0].requests), 4, "review cannot replay a held input")
        self.act(runtime, "demo", label="UNKNOWN")
        time.sleep(.08)
        self.act(runtime, "demo", label="CALL")
        next_state = self.wait(runtime, lambda s: s["can_confirm"])
        self.assertNotEqual(next_state["proposal_id"], state["proposal_id"])
        self.assertIsNone(next_state["desk"]["result_review"])
        rows = [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]
        reviews = [row for row in rows if row["kind"] == "human_result_review"]
        self.assertEqual(len(reviews), 1)
        self.assertTrue(reviews[0]["simulated"])
        self.assertFalse(reviews[0]["physical_motion_completed"])

    def test_negative_result_stops_next_motion_and_mock_can_restart_with_persona(self):
        runtime = self.make()
        state = self.completed(runtime, "DONE")
        reviewed = self.act(runtime, "result_review", proposal_id=state["proposal_id"], accepted=False)
        self.assertTrue(reviewed["requires_operator_check"])
        self.assertTrue(reviewed["restart_required"])
        self.assertEqual(reviewed["desk"]["input_source"], "idle")
        self.assertEqual(reviewed["desk"]["result_review"]["status"], "rejected")
        with self.assertRaises(ValueError):
            self.act(runtime, "demo", label="CALL")
        fresh = self.act(runtime, "restart", persona="kansai")
        self.assertEqual(fresh["persona"], "kansai")
        self.assertEqual(fresh["desk"]["persona"], "kansai")
        self.assertIsNone(fresh["desk"]["result_review"])

    def test_stopped_completed_workflow_still_requires_and_accepts_result_review(self):
        runtime = self.make()
        state = self.completed(runtime)
        self.act(runtime, "stop")
        with self.assertRaises(ValueError):
            self.act(runtime, "restart")
        reviewed = self.act(runtime, "result_review", proposal_id=state["proposal_id"], accepted=True)
        self.assertTrue(reviewed["stopped"])
        self.assertEqual(reviewed["desk"]["result_review"]["status"], "accepted")
        self.act(runtime, "restart")

    def test_persona_validation_and_ipv4_options_propagate_without_network(self):
        with self.assertRaises(ValueError):
            self.make(persona="not-a-persona")
        runtime = self.make(mode="live", interface_address="192.168.123.99", persona="gentle")
        bridge = FakeBridge.instances[0]
        self.assertEqual(bridge.options["interface_address"], "192.168.123.99")
        self.assertEqual(Path(bridge.options["dds_trace_path"]), Path(self.temp.name) / "dds.log")
        self.assertEqual(runtime.snapshot()["persona"], "gentle")
        with self.assertRaises(ValueError):
            self.act(runtime, "restart", persona="unknown")
        self.assertFalse(bridge.closed)

    def test_live_negative_result_cannot_be_cleared_by_session_restart(self):
        runtime = self.make(mode="live", interface_address="192.168.123.99")
        self.act(runtime, "camera_start")
        self.cameras[0].push("CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
        state = self.wait(runtime, lambda s: s["phase"] == "completed")
        state = self.act(runtime, "result_review", proposal_id=state["proposal_id"], accepted=False)
        self.assertFalse(state["desk"]["result_review"]["simulated"])
        self.assertTrue(state["requires_operator_check"])
        with self.assertRaises(ValueError):
            self.act(runtime, "restart")
        self.assertEqual(len(FakeBridge.instances), 1)

    def test_stale_session_and_proposal_are_rejected(self):
        runtime = self.make()
        with self.assertRaises(ValueError):
            runtime.action({"action": "stop", "session_id": "old"})
        self.act(runtime, "demo", label="CALL")
        self.wait(runtime, lambda s: s["can_confirm"])
        with self.assertRaises(ValueError):
            self.act(runtime, "confirm", proposal_id="old")
        self.assertEqual(len(FakeBridge.instances[0].requests), 1)

    def test_cancel_and_source_switch_do_not_resume_delayed_echo(self):
        runtime = self.make()
        bridge = FakeBridge.instances[0]
        bridge.autorespond = False
        self.act(runtime, "demo", label="CALL")
        self.wait(runtime, lambda s: s["phase"] == "echo_pending")
        self.act(runtime, "demo", label="UNKNOWN")
        bridge.respond()
        self.wait(runtime, lambda s: s["inflight"] is None)
        self.assertEqual(len(bridge.requests), 1)
        self.assertFalse(runtime.snapshot()["can_confirm"])
        self.assertIsNone(runtime.snapshot()["desk"]["audio_cue"])

    def test_stop_restart_changes_session_and_keeps_input_idle(self):
        runtime = self.make()
        self.act(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.act(runtime, "stop")
        self.assertIsNone(runtime.snapshot()["desk"]["audio_cue"])
        self.assertTrue(FakeBridge.instances[0].closed)
        with self.assertRaises(ValueError):
            self.act(runtime, "demo", label="DONE")
        fresh = self.act(runtime, "restart")
        self.assertNotEqual(fresh["session_id"], state["session_id"])
        self.assertEqual(fresh["desk"]["input_source"], "idle")
        with self.assertRaises(ValueError):
            runtime.action({"action": "confirm", "session_id": state["session_id"], "proposal_id": state["proposal_id"]})

    def test_camera_freshness_uses_capture_timestamp_and_only_new_samples(self):
        runtime = self.make()
        self.act(runtime, "camera_start", index=1, variant="full", mirror=False)
        camera = self.cameras[0]
        camera.push()
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.assertEqual(camera.options, {"index": 1, "variant": "full", "mirror": False})
        self.assertEqual(runtime.frame(), b"mock-jpeg")
        old_observation = state["last_observation_at"]
        time.sleep(.1)
        self.assertEqual(runtime.snapshot()["last_observation_at"], old_observation)
        camera.value["at"] = time.monotonic() - .6
        failed = self.wait(runtime, lambda s: s["desk"]["input_source"] == "idle")
        self.assertTrue(camera.stopped)
        self.assertFalse(failed["can_confirm"])
        self.assertIsNone(runtime.frame())
        self.assertIsNone(failed["desk"]["audio_cue"])

    def test_camera_error_cancels_and_stops_source(self):
        runtime = self.make()
        self.act(runtime, "camera_start")
        camera = self.cameras[0]
        camera.push()
        self.wait(runtime, lambda s: s["can_confirm"])
        camera.value["error"] = "capture read failed"
        state = self.wait(runtime, lambda s: s["desk"]["input_source"] == "idle")
        self.assertEqual(state["desk"]["last_error"], "capture read failed")
        self.assertTrue(camera.stopped)
        self.assertIsNone(state["gate"]["pending"])

    def test_camera_cleanup_must_finish_before_new_source(self):
        runtime = self.make()
        self.act(runtime, "camera_start")
        self.cameras[0].stuck = True
        with self.assertRaises(RuntimeError):
            self.act(runtime, "demo", label="CALL")
        self.assertEqual(runtime.snapshot()["desk"]["input_source"], "idle")
        self.assertEqual(FakeBridge.instances[0].requests, [])
        self.cameras[0].stuck = False

    def test_invalid_camera_options_have_no_side_effect(self):
        runtime = self.make()
        for options in ({"index": True}, {"index": -1}, {"variant": "other"}, {"mirror": "true"}):
            with self.assertRaises(ValueError):
                self.act(runtime, "camera_start", **options)
        self.assertEqual(self.cameras, [])
        self.assertFalse(runtime.snapshot()["stopped"])

    def test_live_mode_cannot_use_demo_or_erase_unknown_motion_state(self):
        runtime = self.make(mode="live", interface="test-interface-never-opened")
        self.assertEqual(FakeAnnouncements.instances[-1].warmup_calls, 1)
        with self.assertRaises(ValueError):
            self.act(runtime, "demo", label="CALL")
        self.act(runtime, "camera_start")
        camera = self.cameras[0]
        camera.push()
        state = self.wait(runtime, lambda s: s["can_confirm"])
        bridge = FakeBridge.instances[0]
        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
        # Make only the gesture reply uncertain, after the reply audio ACK.
        bridge.autorespond = False
        state = self.wait(runtime, lambda s: s["phase"] == "gesture_pending")
        with self.assertRaises(ValueError):
            self.act(runtime, "restart")
        self.assertEqual(len(FakeBridge.instances), 1)
        self.act(runtime, "stop")
        self.assertTrue(runtime.snapshot()["requires_operator_check"])
        with self.assertRaises(ValueError):
            self.act(runtime, "restart")
        self.assertEqual(len(FakeBridge.instances), 1)

    def test_worker_exception_stops_transport_instead_of_repeating(self):
        runtime = self.make()
        self.act(runtime, "camera_start")
        self.cameras[0].push(label="invalid-label")
        state = self.wait(runtime, lambda s: s["stopped"])
        self.assertTrue(FakeBridge.instances[0].closed)
        self.assertIn("Unknown observation", state["desk"]["last_error"])
        self.assertIsNone(runtime.frame())

    def test_view_loss_cancels_before_late_reply_can_start_motion(self):
        runtime = self.make(view_timeout=.15)
        runtime.view_heartbeat()
        self.act(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        bridge = FakeBridge.instances[0]
        bridge.autorespond = False
        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
        state = self.wait(runtime, lambda s: s["desk"]["viewer_connected"] is False)
        self.assertEqual(state["desk"]["input_source"], "idle")
        self.assertIsNone(state["desk"]["audio_cue"])
        bridge.respond()
        self.wait(runtime, lambda s: s["inflight"] is None)
        self.assertFalse(any(r["operation"] == "gesture" for r in bridge.requests))
        events = [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(e["kind"] == "workflow_cancelled" and e.get("reason") == "ui_disconnected" for e in events), 1)
        runtime.view_heartbeat()
        self.assertEqual(runtime.snapshot()["desk"]["input_source"], "idle")

    def test_snapshot_alone_does_not_refresh_view_heartbeat(self):
        runtime = self.make(view_timeout=.08)
        runtime.view_heartbeat()
        self.wait(runtime, lambda s: s["desk"]["viewer_connected"] is False)
        self.assertFalse(runtime.snapshot()["desk"]["viewer_connected"])

    def test_view_loss_preserves_idle_completed_cancelled_and_stopped_results(self):
        for expected in ("idle", "completed", "cancelled", "stopped"):
            with self.subTest(phase=expected):
                runtime = self.make(view_timeout=.08)
                if expected in ("completed", "cancelled"):
                    self.act(runtime, "demo", label="CALL")
                    state = self.wait(runtime, lambda s: s["can_confirm"])
                    if expected == "completed":
                        self.act(runtime, "confirm", proposal_id=state["proposal_id"])
                        self.wait(runtime, lambda s: s["phase"] == "completed")
                    else:
                        self.act(runtime, "cancel")
                elif expected == "stopped":
                    self.act(runtime, "stop")
                runtime.view_heartbeat()
                final = self.wait(runtime, lambda s: s["desk"]["viewer_connected"] is False)
                self.assertEqual(final["phase"], expected)
                self.assertEqual(final["desk"]["input_source"], "idle")
                self.assertIsNone(final["desk"]["audio_cue"])
                events = [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]
                self.assertFalse(any(e["kind"] == "workflow_cancelled" and e.get("reason") == "ui_disconnected" for e in events))
                runtime.close()


if __name__ == "__main__":
    unittest.main()
