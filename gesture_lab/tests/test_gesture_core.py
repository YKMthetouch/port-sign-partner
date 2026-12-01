"""No cameras, external packages, SDKs or robot connections are used here."""

import math
import unittest

from gesture_core import GestureGate


class GestureGateTests(unittest.TestCase):
    def test_application_cancel_blocks_replay_until_neutral_and_keeps_reason(self):
        gate = GestureGate()
        self.propose(gate)
        self.assertEqual(gate.cancel(0.8, reason="feedback_failed"),
                         [{"kind": "cancelled", "signal": "CALL", "at": 0.8, "reason": "feedback_failed"}])
        self.assertEqual(gate.respond(True, 0.9), [])
        self.assertEqual(gate.update("CALL", .9, 1.0), [])
        self.assertEqual(gate.update("CALL", .9, 1.8), [])
        gate.update("UNKNOWN", .9, 2.0)
        self.assertEqual(self.propose(gate, start=2.1)[0]["kind"], "proposal")

    def test_application_cancel_at_deadline_reports_timeout(self):
        gate = GestureGate()
        self.propose(gate)
        self.assertEqual(gate.cancel(5.6, reason="app_closed"),
                         [{"kind": "timeout", "signal": "CALL", "at": 5.6}])

    def propose(self, gate, label="CALL", start=0.0):
        gate.update(label, 0.9, start)
        return gate.update(label, 0.9, start + gate.stable_seconds)

    def test_stability_boundary_and_repeated_frames(self):
        gate = GestureGate()
        self.assertEqual(gate.update("CALL", 0.6, 0.0), [])
        self.assertEqual(gate.update("CALL", 1.0, 0.599), [])
        events = gate.update("CALL", 0.6, 0.6)
        self.assertEqual(events, [{"kind": "proposal", "signal": "CALL",
                                   "at": 0.6, "deadline": 5.6}])
        self.assertEqual(gate.snapshot()["state"], "awaiting_confirmation")
        self.assertEqual(gate.update("CALL", 0.9, 0.6), [])
        self.assertEqual(gate.update("CALL", 0.9, 1.0), [])

    def test_candidate_must_be_consecutive_and_confident(self):
        for interruption, confidence in [("HOLD", 0.9), ("UNKNOWN", 0.9),
                                         ("CALL", 0.59), ("CALL", math.nan)]:
            with self.subTest(interruption=interruption, confidence=confidence):
                gate = GestureGate()
                gate.update("CALL", 0.9, 0.0)
                gate.update(interruption, confidence, 0.5)
                self.assertEqual(gate.update("CALL", 0.9, 0.6), [])
                self.assertEqual(gate.update("CALL", 0.9, 1.19), [])
                self.assertEqual(gate.update("CALL", 0.9, 1.2)[0]["kind"],
                                 "proposal")

    def test_confirmation_rejection_and_timeout_require_neutral_to_repeat(self):
        for outcome in ("confirmed", "rejected", "timeout"):
            with self.subTest(outcome=outcome):
                gate = GestureGate()
                self.propose(gate)
                if outcome == "timeout":
                    events = gate.update("CALL", 0.9, 5.6)
                    now = 5.6
                else:
                    events = gate.respond(outcome == "confirmed", 1.0)
                    now = 1.0
                self.assertEqual(events[0]["kind"], outcome)
                self.assertEqual(gate.snapshot()["state"], "waiting_for_neutral")
                self.assertEqual(gate.respond(True, now), [])
                self.assertEqual(gate.update("CALL", 0.9, now + 2), [])
                self.assertEqual(gate.update("CALL", 0.9, now + 3), [])
                gate.update("UNKNOWN", 0.9, now + 4)
                self.assertEqual(gate.snapshot()["state"], "idle")
                gate.update("CALL", 0.9, now + 5)
                self.assertEqual(gate.update("CALL", 0.9, now + 6)[0]["kind"],
                                 "proposal")

    def test_pending_change_and_tracking_loss_cancel_stale_response(self):
        for label, confidence, reason in [
            ("HOLD", 0.9, "signal_changed"),
            ("UNKNOWN", 0.9, "neutral"),
            ("UNKNOWN", 0.0, "tracking_lost"),
            ("CALL", math.nan, "tracking_lost"),
            ("CALL", math.inf, "tracking_lost"),
            ("CALL", -0.1, "tracking_lost"),
            ("CALL", 1.01, "tracking_lost"),
        ]:
            with self.subTest(label=label, confidence=confidence):
                gate = GestureGate()
                self.propose(gate)
                events = gate.update(label, confidence, 1.0)
                self.assertEqual(events, [{"kind": "cancelled", "signal": "CALL",
                                           "at": 1.0, "reason": reason}])
                self.assertIsNone(gate.snapshot()["pending"])
                self.assertIsNone(gate.snapshot()["candidate"])
                self.assertEqual(gate.respond(True, 1.0), [])

    def test_tracking_loss_is_not_neutral_and_cancelled_signal_is_suppressed(self):
        gate = GestureGate()
        self.propose(gate)
        gate.update("UNKNOWN", 0.0, 1.0)
        self.assertEqual(gate.update("CALL", 0.9, 2.0), [])
        self.assertEqual(gate.update("CALL", 0.9, 3.0), [])
        gate.update("UNKNOWN", math.nan, 4.0)
        self.assertIn("CALL", gate.snapshot()["blocked_signals"])
        gate.update("UNKNOWN", 0.6, 5.0)
        self.assertEqual(gate.snapshot()["blocked_signals"], [])

    def test_timeout_wins_at_exact_deadline(self):
        for use_update in (True, False):
            with self.subTest(use_update=use_update):
                gate = GestureGate()
                self.propose(gate)
                events = (gate.update("HOLD", 0.9, 5.6) if use_update
                          else gate.respond(True, 5.6))
                self.assertEqual(events, [{"kind": "timeout", "signal": "CALL",
                                           "at": 5.6}])
                self.assertEqual(gate.respond(True, 5.6), [])
        gate = GestureGate()
        self.propose(gate)
        self.assertEqual(gate.respond(True, 5.599)[0]["kind"], "confirmed")

    def test_neutral_at_timeout_clears_suppression(self):
        gate = GestureGate()
        self.propose(gate)
        self.assertEqual(gate.update("UNKNOWN", 0.9, 5.6)[0]["kind"], "timeout")
        self.assertEqual(gate.snapshot()["state"], "idle")

    def test_different_signals_allowed_without_forgetting_prior_suppression(self):
        gate = GestureGate(stable_seconds=0.0)
        for label in ("CALL", "HOLD", "DONE"):
            self.assertEqual(gate.update(label, 0.9, 0.0)[0]["kind"], "proposal")
            self.assertEqual(gate.respond(True, 0.0)[0]["kind"], "confirmed")
        self.assertEqual(gate.update("CALL", 0.9, 0.0), [])
        self.assertEqual(gate.snapshot()["blocked_signals"], ["CALL", "DONE", "HOLD"])

    def test_cancel_does_not_propose_replacement_in_same_call(self):
        gate = GestureGate(stable_seconds=0)
        gate.update("CALL", 0.9, 0.0)
        self.assertEqual([event["kind"] for event in gate.update("HOLD", 0.9, 1.0)],
                         ["cancelled"])
        self.assertEqual(gate.respond(True, 1.0), [])

    def test_bad_times_and_arguments_leave_state_unchanged(self):
        gate = GestureGate()
        self.propose(gate, start=1.0)
        before = gate.snapshot()
        for now in (1.59, math.nan, math.inf, -math.inf):
            for use_update in (True, False):
                with self.subTest(now=now, use_update=use_update):
                    with self.assertRaises(ValueError):
                        if use_update:
                            gate.update("CALL", 0.9, now)
                        else:
                            gate.respond(True, now)
                    self.assertEqual(gate.snapshot(), before)
        with self.assertRaises(ValueError):
            gate.update("INVALID", 0.9, 100.0)
        with self.assertRaises(ValueError):
            gate.respond("Y", 100.0)
        self.assertEqual(gate.snapshot(), before)

    def test_snapshot_does_not_expose_mutable_internal_state(self):
        gate = GestureGate()
        self.propose(gate)
        gate.respond(True, 1.0)
        snapshot = gate.snapshot()
        snapshot["blocked_signals"].clear()
        snapshot["state"] = "idle"
        self.assertEqual(gate.snapshot()["blocked_signals"], ["CALL"])
        self.assertEqual(gate.snapshot()["state"], "waiting_for_neutral")

    def test_invalid_configuration(self):
        for kwargs in ({"stable_seconds": -1}, {"stable_seconds": math.nan},
                       {"confirm_timeout": 0}, {"confirm_timeout": math.inf},
                       {"min_confidence": -0.1}, {"min_confidence": 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GestureGate(**kwargs)


if __name__ == "__main__":
    unittest.main()
