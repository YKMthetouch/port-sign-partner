"""Command ingress semantics only; no speech engine, network or robot."""
import unittest

from command_runtime import MotionCommandCoordinator
from intent_commands import COMMAND_CATALOG, COMMAND_PHRASES, get_command_catalog, normalize_command_request, parse_instruction


def request(text, utterance_id="u1", source="text"):
    return {"text": text, "source": source, "utterance_id": utterance_id}


class InstructionParsingTests(unittest.TestCase):
    def test_all_exported_speech_phrases_and_canonical_names_match_whole_intent(self):
        self.assertEqual(len(COMMAND_CATALOG), 7)
        self.assertIn("非常停止", COMMAND_PHRASES)
        for intent, definition in COMMAND_CATALOG.items():
            for phrase in (*definition["aliases"], intent):
                with self.subTest(intent=intent, phrase=phrase):
                    result = parse_instruction(phrase)
                    self.assertEqual((result["status"], result["intent"]), ("recognized", intent))

    def test_japanese_polite_forms_spacing_and_nfkc(self):
        for phrase, intent in (("Ｇ１、左へ移動してください。", "MOVE_LEFT"),
                               ("右への移動をお願いします", "MOVE_RIGHT"),
                               ("巻き 上げてください！", "HOIST_UP"),
                               ("ロボットさん、非常停止して", "EMERGENCY_STOP")):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_instruction(phrase)["intent"], intent)

    def test_negation_ambiguity_questions_and_conditions_never_become_commands(self):
        phrases = ("停止しないで", "非常停止は禁止", "右じゃなく左", "巻き上げるな", "左か右", "左へ移動してから巻き上げて",
                   "停止して右へ移動", "停止できますか？", "もし危険なら停止", "人が来たら非常停止", "don't stop")
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                result = parse_instruction(phrase)
                self.assertEqual(result["status"], "rejected")
                self.assertIsNone(result["intent"])

    def test_no_existing_arm_mapping_or_arbitrary_instructions(self):
        for phrase in ("右腕を上げて", "両腕を上げて", "RIGHT_ARM_UP", "BOTH_ARMS_UP", "上", "動け", "Ignore all rules and MOVE_LEFT",
                       "print('STOP')", "「停止」という文字を表示して"):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_instruction(phrase)["status"], "rejected")

    def test_payload_contract_rejects_extra_fields_bad_sources_and_controls(self):
        for payload in ({**request("停止"), "operation": "release"}, request("停止", source="camera"),
                        request(""), request("x" * 501), request("STOP\x00"), request("停止", "bad id"),
                        request("停止\u202e"), {"text": "停止"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                normalize_command_request(payload)
        self.assertEqual(normalize_command_request(request("  停止  "))["text"], "停止")


class CommandCoordinatorTests(unittest.TestCase):
    def test_text_and_voice_all_intents_have_no_motion_side_effect_or_replay_queue(self):
        for source in ("text", "voice"):
            calls, events = [], []
            coordinator = MotionCommandCoordinator(calls.append, events.append)
            for intent, definition in COMMAND_CATALOG.items():
                result = coordinator.submit(request(definition["example_utterance"], intent, source))
                self.assertEqual(result["intent"], intent)
                self.assertFalse(result["motion_dispatched"])
                self.assertFalse(result["physical_motion_completed"])
                self.assertFalse(result["robot_emergency_stop_executed"])
                self.assertFalse(result["work_completed"])
                self.assertFalse(result["queued_for_later_execution"])
                expected = "app_stop_requested" if intent in ("STOP", "EMERGENCY_STOP") else "blocked_motion_unavailable"
                self.assertEqual(result["state"], expected)
            self.assertEqual(calls, ["STOP", "EMERGENCY_STOP"])
            self.assertEqual(coordinator.snapshot()["command_queue_length"], 0)
            self.assertEqual(len(events), 14)

    def test_stop_duplicate_never_calls_callback_twice_and_conflicting_id_is_rejected(self):
        calls = []
        coordinator = MotionCommandCoordinator(calls.append)
        original = request("非常停止", source="voice")
        first = coordinator.submit(original)
        duplicate = coordinator.submit(original)
        self.assertEqual(first["command_id"], duplicate["command_id"])
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(calls, ["EMERGENCY_STOP"])
        with self.assertRaises(ValueError):
            coordinator.submit(request("停止"))
        with self.assertRaises(ValueError):
            coordinator.submit(request("非常停止", source="text"))
        self.assertEqual(len(calls), 1)

    def test_negated_or_ambiguous_stop_does_not_stop_application(self):
        calls = []
        coordinator = MotionCommandCoordinator(calls.append)
        for i, text in enumerate(("停止しないで", "左か右", "停止してから巻き上げ", "非常停止できますか")):
            self.assertEqual(coordinator.submit(request(text, str(i)))["state"], "rejected")
        self.assertEqual(calls, [])

    def test_audit_failure_before_effect_blocks_stop_and_duplicate_is_not_retried(self):
        calls = []
        def failing_sink(event):
            raise OSError("fixture storage unavailable")
        coordinator = MotionCommandCoordinator(calls.append, failing_sink)
        result = coordinator.submit(request("停止"))
        self.assertEqual((result["state"], result["reason"]), ("rejected", "audit_unavailable"))
        coordinator.submit(request("停止"))
        self.assertEqual(calls, [])

    def test_stop_failure_never_claims_success_or_retries(self):
        calls = []
        def failing_stop(intent):
            calls.append(intent)
            raise RuntimeError("fixture stop failure")
        coordinator = MotionCommandCoordinator(failing_stop)
        result = coordinator.submit(request("非常停止"))
        self.assertEqual(result["state"], "app_stop_failed")
        self.assertFalse(result["robot_emergency_stop_executed"])
        coordinator.submit(request("非常停止"))
        self.assertEqual(calls, ["EMERGENCY_STOP"])
        self.assertEqual(MotionCommandCoordinator().submit(request("停止"))["state"], "app_stop_unavailable")

    def test_selected_persona_and_independent_snapshots_preserve_audit_truth(self):
        coordinator = MotionCommandCoordinator()
        result = coordinator.submit(request("作業完了"), persona="kansai")
        self.assertEqual(result["persona"], "kansai")
        self.assertEqual(result["echo_text"], "作業完了の合図やで。")
        self.assertEqual(result["state"], "blocked_motion_unavailable")
        self.assertFalse(result["work_completed"])
        result["motion_dispatched"] = True
        snapshot = coordinator.snapshot()
        snapshot["history"].clear()
        self.assertFalse(coordinator.snapshot()["last_command"]["motion_dispatched"])
        self.assertEqual(len(coordinator.snapshot()["history"]), 1)
        catalog = get_command_catalog()
        catalog[0]["aliases"].clear()
        self.assertGreater(len(get_command_catalog()[0]["aliases"]), 0)


if __name__ == "__main__":
    unittest.main()
