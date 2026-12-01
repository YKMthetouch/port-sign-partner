"""Direct-mode state-machine checks; fake bridge only, no hardware or network."""
import unittest

from gesture_core import GestureGate
from session import Session
from test_session import FakeBridge


class HandsignSessionTests(unittest.TestCase):
    def make(self, **options):
        bridge = FakeBridge()
        self.events = []
        session = Session(bridge, event_sink=self.events.append, confirmation_mode="handsign",
                          speech_pause_seconds=0, **options)
        return session, bridge

    def propose(self, session, signal="CALL"):
        session.observe("UNKNOWN", .9, 0)
        for now in (.1, .4, .71):
            state = session.observe(signal, .9, now)
        self.assertEqual(state["phase"], "echo_pending")
        return state["proposal_id"]

    def start_reply(self, session, bridge, signal="CALL"):
        token = self.propose(session, signal)
        bridge.respond()
        self.assertEqual(session.observe(signal, .9, .8)["phase"], "reply_pending")
        return token

    def complete(self, session, bridge, signal="CALL"):
        token = self.start_reply(session, bridge, signal)
        bridge.respond()
        session.observe(signal, .9, .9)
        bridge.respond()
        self.assertEqual(session.tick(1)["phase"], "holding")
        session.tick(3)
        bridge.respond()
        self.assertEqual(session.tick(3.1)["phase"], "completed")
        return token

    def test_two_registered_poses_run_with_audio_and_release_without_fictitious_human_review(self):
        for signal, action in (("CALL", "right hand up"), ("DONE", "hands up")):
            with self.subTest(signal=signal):
                session, bridge = self.make()
                self.complete(session, bridge, signal)
                state = session.snapshot()
                self.assertEqual([r["operation"] for r in bridge.requests],
                                 ["play_audio", "play_audio", "gesture", "release"])
                self.assertEqual(bridge.requests[2]["payload"], {"name": action})
                self.assertEqual(bridge.requests[3]["payload"], {})
                self.assertEqual(state["confirmation_mode"], "handsign")
                self.assertFalse(state["can_confirm"])
                self.assertFalse(state["proposal"]["human_confirmed"])
                self.assertEqual(state["proposal"]["execution_authority"], "observed_handsign")
                self.assertFalse(state["requires_result_review"])
                self.assertIsNone(state["result_review"])
                self.assertTrue(state["needs_neutral"])
                self.assertFalse(state["physical_motion_completed"])
                self.assertFalse(any(e["kind"] in ("human_confirmation", "human_result_review") for e in self.events))
                completed = next(e for e in self.events if e["kind"] == "workflow_completed")
                self.assertFalse(completed["result_review_required"])

    def test_new_session_requires_new_valid_neutral_before_first_proposal(self):
        session, bridge = self.make()
        for now, label, confidence in ((0, "CALL", .9), (.3, "CALL", .9), (.6, "CALL", .9),
                                       (.7, "UNKNOWN", 0), (.8, "HOLD", .9)):
            self.assertTrue(session.observe(label, confidence, now)["needs_neutral"])
        self.assertEqual(bridge.requests, [])
        self.assertFalse(session.observe("UNKNOWN", .9, .9)["needs_neutral"])
        for now in (1, 1.3, 1.61):
            session.observe("CALL", .9, now)
        self.assertEqual(len(bridge.requests), 1)

    def test_completed_sequence_requires_new_neutral_even_for_different_pose(self):
        session, bridge = self.make()
        self.complete(session, bridge)
        for now, label, confidence in ((3.2, "CALL", .9), (3.5, "CALL", .9), (3.8, "DONE", .9),
                                       (4.1, "DONE", .9), (4.4, "UNKNOWN", 0), (4.5, "HOLD", .9)):
            self.assertTrue(session.observe(label, confidence, now)["needs_neutral"])
        self.assertEqual(len(bridge.requests), 4)
        session.observe("UNKNOWN", .9, 4.6)
        for now in (4.7, 5, 5.31):
            state = session.observe("DONE", .9, now)
        self.assertEqual(state["phase"], "echo_pending")
        self.assertEqual(len(bridge.requests), 5)

    def test_full_echo_and_start_audio_durations_are_respected(self):
        session, bridge = self.make()
        self.propose(session)
        bridge.respond(audio_duration_seconds=1)
        session.observe("CALL", .9, .8)
        for now in (1.1, 1.4, 1.7):
            self.assertFalse(session.observe("CALL", .9, now)["can_confirm"])
        self.assertEqual(len(bridge.requests), 1)
        session.observe("CALL", .9, 1.81)
        self.assertEqual(len(bridge.requests), 2)
        bridge.respond(audio_duration_seconds=.6)
        for now in (1.9, 2.2, 2.49):
            session.observe("CALL", .9, now)
        self.assertEqual(len(bridge.requests), 2)
        session.observe("CALL", .9, 2.51)
        self.assertEqual(bridge.requests[-1]["operation"], "gesture")

    def test_tracking_loss_or_pose_change_before_arm_dispatch_cancels(self):
        for stage in ("echo", "reply"):
            for label, confidence in (("UNKNOWN", .9), ("DONE", .9), ("HOLD", .9)):
                with self.subTest(stage=stage, label=label):
                    session, bridge = self.make()
                    if stage == "echo":
                        self.propose(session)
                    else:
                        self.start_reply(session, bridge)
                    bridge.respond()
                    state = session.observe(label, confidence, .9)
                    self.assertEqual(state["phase"], "cancelled")
                    self.assertFalse(any(r["operation"] == "gesture" for r in bridge.requests))

    def test_brief_dropout_keeps_raw_invalid_pose_and_waits_for_same_valid_recovery(self):
        for stage in ("echo", "reply"):
            with self.subTest(stage=stage):
                session, bridge = self.make()
                if stage == "echo":
                    self.propose(session)
                else:
                    self.start_reply(session, bridge)
                before = len(bridge.requests)
                bridge.respond()
                state = session.observe("UNKNOWN", 0, .9)
                self.assertTrue(state["tracking_grace_active"])
                self.assertEqual(state["observation"], {"label": "UNKNOWN", "confidence": 0})
                session.tick(1.05)
                self.assertEqual(len(bridge.requests), before)
                state = session.observe("CALL", .9, 1.1)
                self.assertFalse(state["tracking_grace_active"])
                self.assertEqual(len(bridge.requests), before + 1)
                self.assertEqual(bridge.requests[-1]["operation"], "play_audio" if stage == "echo" else "gesture")

    def test_continuous_dropout_does_not_refresh_grace_and_late_recovery_cannot_dispatch(self):
        session, bridge = self.make()
        self.start_reply(session, bridge)
        bridge.respond()
        session.observe("UNKNOWN", 0, .9)
        state = session.observe("UNKNOWN", 0, 1.1)
        self.assertEqual(state["tracking_dropout_since"], .9)
        state = session.observe("CALL", .9, 1.26)
        self.assertEqual(state["phase"], "cancelled")
        self.assertEqual(len(bridge.requests), 2)

    def test_valid_different_pose_or_stop_during_grace_cancels_immediately(self):
        for label in ("UNKNOWN", "DONE", "HOLD", "STOP"):
            with self.subTest(label=label):
                session, bridge = self.make()
                self.start_reply(session, bridge)
                bridge.respond()
                session.observe("UNKNOWN", 0, .9)
                state = session.stop(1) if label == "STOP" else session.observe(label, .9, 1)
                self.assertIn(state["phase"], ("cancelled", "stopped"))
                self.assertEqual(len(bridge.requests), 2)

    def test_observation_gap_cancels_even_when_audio_ack_is_ready(self):
        session, bridge = self.make()
        self.start_reply(session, bridge)
        bridge.respond()
        self.assertEqual(session.tick(1.31)["phase"], "cancelled")
        self.assertEqual(len(bridge.requests), 2)

    def test_original_proposal_deadline_still_applies_after_start_audio(self):
        session, bridge = self.make(confirm_timeout=1)
        self.start_reply(session, bridge)
        self.assertEqual(bridge.requests[-1]["expires_at"], 1.71)
        bridge.respond(audio_duration_seconds=1)
        for now in (.9, 1.2, 1.5, 1.71, 1.9):
            session.observe("CALL", .9, now)
        self.assertEqual(session.snapshot()["phase"], "cancelled")
        self.assertEqual(len(bridge.requests), 2)

    def test_audio_error_stop_or_manual_click_cannot_start_an_arm(self):
        for outcome in ("error", "stop", "click"):
            with self.subTest(outcome=outcome):
                session, bridge = self.make()
                token = self.propose(session)
                if outcome == "error":
                    bridge.respond(status="error", code=3104)
                    session.tick(.8)
                    self.assertTrue(session.snapshot()["restart_required"])
                elif outcome == "stop":
                    bridge.respond()
                    session.stop(.8)
                    session.tick(.9)
                    self.assertTrue(bridge.closed)
                else:
                    session.respond(True, token, .8)
                    self.assertFalse(session.snapshot()["proposal"]["human_confirmed"])
                self.assertEqual(len(bridge.requests), 1)

    def test_default_manual_mode_and_invalid_modes(self):
        self.assertEqual(Session(FakeBridge()).snapshot()["confirmation_mode"], "manual")
        for invalid in (None, True, [], "automatic"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Session(FakeBridge(), confirmation_mode=invalid)

    def test_gate_direct_resolution_is_one_shot_and_expiry_wins(self):
        gate = GestureGate(confirm_timeout=1)
        gate.update("CALL", .9, 0)
        gate.update("CALL", .9, .6)
        self.assertEqual(gate.consume_handsign(.7)[0]["kind"], "handsign_ready")
        self.assertEqual(gate.consume_handsign(.8), [])
        self.assertEqual(gate.respond(True, .9), [])
        self.assertEqual(gate.update("CALL", .9, 2), [])
        gate.update("UNKNOWN", .9, 2.1)
        gate.update("CALL", .9, 2.2)
        gate.update("CALL", .9, 2.81)
        self.assertEqual(gate.consume_handsign(3.81)[0]["kind"], "timeout")


if __name__ == "__main__":
    unittest.main()
