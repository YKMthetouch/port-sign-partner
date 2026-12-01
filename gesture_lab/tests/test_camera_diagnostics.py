"""Scalar camera diagnostics only; no camera, SDK, network or images."""
from copy import deepcopy
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime


def observation(at=10.0, **changes):
    value = {"running": True, "state": "running", "at": at, "sequence": 42,
             "people": 1, "inference_ms": 17.2,
             "crane_result": {"status": "dropped", "reasons": ["invalid_or_occluded_pose"],
                              "armed": False, "candidate": None, "event_sequence": 0}}
    value.update(changes)
    return value


class CameraDiagnosticTests(unittest.TestCase):
    def make(self):
        runtime = DeskRuntime.__new__(DeskRuntime)
        runtime._reset_camera_diagnostics()
        runtime._session = SimpleNamespace(session_id="diagnostic-fixture")
        runtime._closed = False
        runtime._input_source = "camera"
        self.records = []
        runtime._record = lambda value: self.records.append(deepcopy(value))
        return runtime

    def test_latest_summary_updates_while_disk_events_are_limited_to_one_per_second(self):
        runtime = self.make()
        for i in range(20):
            value = observation(10+i/10, sequence=i)
            runtime._observe_camera_diagnostic(value, 10+i/10)
        self.assertEqual(len(self.records), 2)
        self.assertEqual([r["at"] for r in self.records], [10, 11])
        self.assertEqual(runtime._camera_diagnostic["sequence"], 19)
        self.assertEqual(runtime._camera_diagnostic["sampled_at"], 11.9)

    def test_only_bounded_codes_and_scalars_are_retained(self):
        runtime = self.make()
        value = observation()
        value.update(jpeg="private-image", landmarks=[{"x": .3}], name="private-name")
        value["crane_result"].update(landmarks=[{"x": .5}], candidate={"secret": "private-candidate"},
            reasons=["invalid_or_occluded_pose", "private-name / arbitrary text", "x"*200, {"x": .3}])
        before = deepcopy(value)
        runtime._observe_camera_diagnostic(value, 10)
        self.assertEqual(value, before, "Diagnostics must not alter the recognition event")
        text = json.dumps(self.records)
        for secret in ("private-image", "private-name", "private-candidate", '"x"'):
            self.assertNotIn(secret, text)
        self.assertEqual(runtime._camera_diagnostic["reasons"], ["invalid_or_occluded_pose"])
        self.assertIsNone(runtime._camera_diagnostic["candidate"])
        self.assertFalse(self.records[0]["images_recorded"])
        self.assertFalse(self.records[0]["landmarks_recorded"])

    def test_stopping_or_clearing_camera_keeps_last_observation_as_non_live(self):
        runtime = self.make()
        value = observation()
        runtime._observe_camera_diagnostic(value, 10)
        self.assertFalse(runtime._camera_diagnostics_snapshot(value, 10.1)["last_not_live"])
        stopped = {"running": False, "state": "stopped", "at": None, "crane_result": None}
        runtime._observe_camera_diagnostic(stopped, 10.2)
        result = runtime._camera_diagnostics_snapshot(stopped, 10.2)
        self.assertTrue(result["last_not_live"])
        self.assertEqual(result["last_observation"]["reasons"], ["invalid_or_occluded_pose"])
        result["last_observation"]["reasons"].clear()
        self.assertEqual(runtime._camera_diagnostic["reasons"], ["invalid_or_occluded_pose"])

    def test_old_future_and_closed_observations_never_look_live(self):
        runtime = self.make()
        value = observation()
        runtime._observe_camera_diagnostic(value, 10)
        for now in (9.9, 10.6):
            self.assertTrue(runtime._camera_diagnostics_snapshot(value, now)["last_not_live"])
        runtime._closed = True
        self.assertTrue(runtime._camera_diagnostics_snapshot(value, 10.1)["last_not_live"])

    def test_new_session_reset_discards_old_diagnostics_and_log_clock(self):
        runtime = self.make()
        runtime._observe_camera_diagnostic(observation(), 10)
        runtime._reset_camera_diagnostics()
        self.assertIsNone(runtime._camera_diagnostics_snapshot({}, 11)["last_observation"])
        self.assertIsNone(runtime._camera_diagnostic_logged_at)
        runtime._observe_camera_diagnostic(observation(10.1), 10.1)
        self.assertEqual(len(self.records), 2)

    def test_logging_failures_reach_existing_runtime_failure_handler(self):
        runtime = self.make()
        def fail(_):
            raise OSError("fixture disk failure")
        runtime._record = fail
        with self.assertRaisesRegex(OSError, "fixture disk failure"):
            runtime._observe_camera_diagnostic(observation(), 10)
        self.assertIsNone(runtime._camera_diagnostic_logged_at)

    def test_runtime_stop_preserves_last_summary_and_restart_clears_it(self):
        from tests.test_desk_runtime import FakeBridge, FakeCamera, fast_session
        camera = FakeCamera()
        with tempfile.TemporaryDirectory() as folder, \
                patch("desk_runtime.BridgeClient", FakeBridge), \
                patch("desk_runtime.Session", fast_session), \
                patch("desk_runtime.LocalSpeechInput", lambda: SimpleNamespace(status=lambda: {})):
            runtime = DeskRuntime(run_dir=folder, camera_factory=lambda: camera)
            try:
                session = runtime.snapshot()["session_id"]
                runtime.action({"action": "camera_start", "session_id": session, "recognition_scheme": "crane"})
                with runtime._lock:
                    camera.push("UNKNOWN")
                    camera.value["recognition_scheme"] = "crane"
                    camera.value["crane_result"] = observation()["crane_result"]
                    runtime._step()
                live = runtime.snapshot()["desk"]["camera_diagnostics"]
                self.assertFalse(live["last_not_live"])
                runtime.action({"action": "camera_stop", "session_id": session})
                stopped = runtime.snapshot()["desk"]["camera_diagnostics"]
                self.assertTrue(stopped["last_not_live"])
                self.assertEqual(stopped["last_observation"]["reasons"], ["invalid_or_occluded_pose"])
                runtime.action({"action": "restart", "session_id": session})
                self.assertIsNone(runtime.snapshot()["desk"]["camera_diagnostics"]["last_observation"])
                with open(runtime.log_file, encoding="utf-8") as stream:
                    events = [json.loads(line) for line in stream]
                self.assertEqual(sum(row["kind"] == "camera_diagnostic" for row in events), 1)
                self.assertEqual(FakeBridge.instances[-1].requests, [])
            finally:
                runtime.close()


if __name__ == "__main__":
    unittest.main()
