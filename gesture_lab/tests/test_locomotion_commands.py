"""Language coordinator integration; callbacks are spies, with no robot/network."""
from copy import deepcopy
import unittest

from command_runtime import MotionCommandCoordinator


def request(text, identity="utterance-1", source="text"):
    return {"text": text, "source": source, "utterance_id": identity}


class LocomotionCommandTests(unittest.TestCase):
    def coordinator(self, *, active=False, signal_stop_motions=True, event_sink=None):
        self.walk_calls, self.crane_calls, self.stop_calls = [], [], []

        def walk(record):
            self.walk_calls.append(deepcopy(record))
            return {"state": "locomotion_started", "reason": None,
                    "locomotion_started": True, "workflow_id": "mock-walk"}

        def crane(record):
            self.crane_calls.append(deepcopy(record))
            return {"state": "custom_workflow_started", "reason": None,
                    "custom_workflow_started": True, "workflow_id": "mock-crane"}

        return MotionCommandCoordinator(
            stop_callback=self.stop_calls.append, event_sink=event_sink,
            motion_callback=crane, signal_stop_motions=signal_stop_motions,
            locomotion_callback=walk, locomotion_active=lambda: active,
        )

    def assert_no_physical_claim(self, result):
        for field in ("motion_dispatched", "physical_motion_completed", "robot_emergency_stop_executed",
                      "work_completed", "queued_for_later_execution"):
            self.assertIs(result[field], False, field)

    def test_explicit_robot_move_and_turn_text_voice_use_only_locomotion(self):
        for source in ("text", "voice"):
            with self.subTest(source=source):
                coordinator = self.coordinator()
                move = coordinator.submit(request("G1、前へ20センチ", "move", source))
                turn = coordinator.submit(request("ジーワン、右へ30度旋回", "turn", source))
                self.assertEqual(move["domain"], "locomotion")
                self.assertEqual(move["intent"], "LOCOMOTION_MOVE")
                self.assertEqual(move["candidate_intents"], ["LOCOMOTION_MOVE"])
                self.assertEqual(move["command"]["distance_m"], .2)
                self.assertEqual(turn["intent"], "LOCOMOTION_TURN")
                self.assertEqual(turn["command"]["angle_deg"], 30)
                self.assertEqual([x["source"] for x in self.walk_calls], [source, source])
                self.assertEqual(self.crane_calls, [])
                self.assertEqual(self.stop_calls, [])
                self.assert_no_physical_claim(move)
                self.assert_no_physical_claim(turn)

    def test_bare_crane_move_and_explicit_crane_wording_stay_crane(self):
        coordinator = self.coordinator(active=True)
        for index, text in enumerate(("右へ移動", "左へ移動", "G1、クレーンを右へ移動", "G1、右への移動の合図")):
            result = coordinator.submit(request(text, str(index)))
            self.assertEqual(result["intent"], "MOVE_LEFT" if text == "左へ移動" else "MOVE_RIGHT")
            self.assertNotIn("domain", result)
            self.assertEqual(result["state"], "custom_workflow_started")
        self.assertEqual(len(self.crane_calls), 4)
        self.assertEqual(self.walk_calls, [])
        self.assertEqual(self.stop_calls, [])

    def test_plain_stop_during_walking_routes_only_to_locomotion(self):
        for text in ("停止", "非常停止", "急停止", "止まって", "中止"):
            for signal_stops in (False, True):
                with self.subTest(text=text, signal_stops=signal_stops):
                    coordinator = self.coordinator(active=True, signal_stop_motions=signal_stops)
                    result = coordinator.submit(request(text, source="voice"))
                    self.assertEqual(result["intent"], "LOCOMOTION_STOP")
                    self.assertEqual(result["command"], {"type": "stop"})
                    self.assertEqual(len(self.walk_calls), 1)
                    self.assertEqual(self.crane_calls, [])
                    self.assertEqual(self.stop_calls, [])
                    self.assert_no_physical_claim(result)

    def test_inactive_plain_stop_preserves_existing_signal_or_app_route(self):
        coordinator = self.coordinator(active=False, signal_stop_motions=True)
        result = coordinator.submit(request("停止"))
        self.assertEqual(result["intent"], "STOP")
        self.assertEqual(len(self.crane_calls), 1)
        self.assertEqual(self.walk_calls, [])
        coordinator = self.coordinator(active=False, signal_stop_motions=False)
        result = coordinator.submit(request("非常停止"))
        self.assertEqual(result["state"], "app_stop_requested")
        self.assertEqual(self.stop_calls, ["EMERGENCY_STOP"])
        self.assertEqual(self.crane_calls, [])
        self.assertEqual(self.walk_calls, [])

    def test_explicit_robot_stop_uses_locomotion_even_when_inactive(self):
        coordinator = self.coordinator(active=False)
        result = coordinator.submit(request("G1、停止してください"))
        self.assertEqual(result["intent"], "LOCOMOTION_STOP")
        self.assertEqual(len(self.walk_calls), 1)
        self.assertEqual(self.crane_calls, [])

    def test_negation_question_condition_unknown_and_multiple_send_nothing(self):
        coordinator = self.coordinator(active=True)
        phrases = ("停止しないで", "非常停止できますか", "G1、停止しないで", "G1、前進できますか？",
                   "G1、安全なら前へ20cm", "G1、前へ20cmそして後ろへ10cm", "G1、飛んで",
                   "G1、作業完了", "G1、前へ31cm", "G1、右へ移動したら停止", "G1、右")
        for index, text in enumerate(phrases):
            with self.subTest(text=text):
                result = coordinator.submit(request(text, str(index)))
                self.assertEqual(result["state"], "rejected")
                self.assertFalse(result["recognized"])
                self.assert_no_physical_claim(result)
        self.assertEqual(self.walk_calls, [])
        self.assertEqual(self.crane_calls, [])
        self.assertEqual(self.stop_calls, [])

    def test_camera_and_other_non_language_sources_fail_before_callbacks_or_audit(self):
        events = []
        coordinator = self.coordinator(event_sink=events.append)
        for source in ("camera", "gesture", "api", "hand_sign", ""):
            with self.subTest(source=source), self.assertRaises(ValueError):
                coordinator.submit(request("G1、前へ20cm", source, source))
        self.assertEqual(events, [])
        self.assertEqual(self.walk_calls, [])
        self.assertEqual(self.crane_calls, [])
        self.assertEqual(coordinator.snapshot()["history"], [])

    def test_duplicate_locomotion_request_calls_once(self):
        for source in ("text", "voice"):
            coordinator = self.coordinator()
            payload = request("G1、右に回って", source=source)
            first = coordinator.submit(payload)
            second = coordinator.submit(payload)
            self.assertEqual(first["command_id"], second["command_id"])
            self.assertTrue(second["duplicate"])
            self.assertEqual(len(self.walk_calls), 1)
            self.assertEqual(len(coordinator.snapshot()["history"]), 1)
            self.assertEqual(len(coordinator.snapshot()["events"]), 2)

    def test_duplicate_cannot_be_reinterpreted_after_active_state_changes(self):
        active, calls = [False], []
        coordinator = MotionCommandCoordinator(
            stop_callback=lambda intent: calls.append(("app", intent)),
            locomotion_callback=lambda record: calls.append(("walk", record)) or {"state": "stopped", "reason": None},
            locomotion_active=lambda: active[0],
        )
        payload = request("停止")
        first = coordinator.submit(payload)
        active[0] = True
        second = coordinator.submit(payload)
        self.assertEqual(first["intent"], "STOP")
        self.assertEqual(second["intent"], "STOP")
        self.assertTrue(second["duplicate"])
        self.assertEqual(calls, [("app", "STOP")])

    def test_conflicting_identity_is_rejected_without_second_callback(self):
        coordinator = self.coordinator()
        coordinator.submit(request("G1、前へ20cm"))
        for payload in (request("G1、後ろへ20cm"), request("G1、前へ20cm", source="voice"), request("右へ移動")):
            with self.assertRaises(ValueError):
                coordinator.submit(payload)
        self.assertEqual(len(self.walk_calls), 1)
        self.assertEqual(self.crane_calls, [])

    def test_audit_precedes_callback_and_resolution(self):
        order = []
        coordinator = MotionCommandCoordinator(
            event_sink=lambda event: order.append(event["kind"]),
            locomotion_callback=lambda record: order.append("callback") or {"state": "started", "reason": None},
        )
        coordinator.submit(request("G1、前進"))
        self.assertEqual(order, ["command_recognized", "callback", "command_resolved"])

    def test_initial_audit_failure_has_no_effect_and_duplicate_is_not_retried(self):
        def broken_sink(event):
            raise OSError("fixture audit unavailable")
        coordinator = self.coordinator(event_sink=broken_sink)
        payload = request("G1、前へ20cm")
        result = coordinator.submit(payload)
        self.assertEqual((result["state"], result["reason"]), ("rejected", "audit_unavailable"))
        coordinator.event_sink = None
        duplicate = coordinator.submit(payload)
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(self.walk_calls, [])
        self.assertEqual(self.crane_calls, [])
        self.assert_no_physical_claim(result)

    def test_resolution_audit_failure_does_not_retry_effect(self):
        def sink(event):
            if event["kind"] == "command_resolved":
                raise OSError("fixture resolution audit unavailable")
        coordinator = self.coordinator(event_sink=sink)
        payload = request("G1、前進")
        result = coordinator.submit(payload)
        self.assertEqual(result["audit_error"], "resolution_log_failed")
        self.assertTrue(coordinator.submit(payload)["duplicate"])
        self.assertEqual(len(self.walk_calls), 1)

    def test_disabled_locomotion_has_no_crane_fallback(self):
        calls = []
        coordinator = MotionCommandCoordinator(motion_callback=lambda record: calls.append(record))
        result = coordinator.submit(request("G1、右へ10cm"))
        self.assertEqual((result["state"], result["reason"]), ("locomotion_disabled", "locomotion_not_enabled"))
        self.assertEqual(calls, [])
        self.assert_no_physical_claim(result)

    def test_callback_failure_is_cached_even_if_effect_may_have_started(self):
        calls = []
        def failing_callback(record):
            calls.append(record)
            raise RuntimeError("fixture failure after an unknown external boundary")
        coordinator = MotionCommandCoordinator(locomotion_callback=failing_callback)
        payload = request("G1、前進")
        result = coordinator.submit(payload)
        self.assertEqual((result["state"], result["reason"]), ("locomotion_failed", "locomotion_callback_failed"))
        self.assertTrue(coordinator.submit(payload)["duplicate"])
        self.assertEqual(len(calls), 1)
        self.assert_no_physical_claim(result)

    def test_invalid_callback_return_is_cached_without_retry(self):
        for invalid in (None, True, "started"):
            with self.subTest(invalid=invalid):
                calls = []
                coordinator = MotionCommandCoordinator(locomotion_callback=lambda record: calls.append(record) or invalid)
                payload = request("G1、前進")
                result = coordinator.submit(payload)
                self.assertEqual(result["state"], "locomotion_failed")
                coordinator.submit(payload)
                self.assertEqual(len(calls), 1)

    def test_callback_cannot_forge_completion_or_mutate_cached_command(self):
        def callback(record):
            record["command"]["distance_m"] = 999
            return {"state": "started", "reason": None, "locomotion_started": True,
                    "physical_motion_completed": True, "motion_dispatched": True,
                    "robot_emergency_stop_executed": True, "work_completed": True,
                    "queued_for_later_execution": True, "command": {"type": "unsafe"}}
        coordinator = MotionCommandCoordinator(locomotion_callback=callback)
        payload = request("G1、前へ20cm")
        result = coordinator.submit(payload)
        self.assertEqual(result["command"]["distance_m"], .2)
        self.assert_no_physical_claim(result)
        result["command"]["distance_m"] = 999
        snapshot = coordinator.snapshot()
        snapshot["last_command"]["command"]["distance_m"] = 888
        self.assertEqual(coordinator.submit(payload)["command"]["distance_m"], .2)
        self.assertEqual(coordinator.snapshot()["command_queue_length"], 0)


if __name__ == "__main__":
    unittest.main()
