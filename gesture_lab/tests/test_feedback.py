"""Meaningful event and failure checks; no cameras, SDKs, or robot transport."""
import json
import math
import unittest

from feedback import PREVIEW_ACTIONS, SimFeedbackAdapter, dispatch_gate_event
from gesture_core import GestureGate


class SimFeedbackTests(unittest.TestCase):
    def proposal(self, adapter, signal="CALL", at=1.0, deadline=6.0, **kwargs):
        return adapter.handle({"kind": "proposal", "signal": signal,
                               "at": at, "deadline": deadline}, **kwargs)

    def test_candidate_echo_precedes_distinct_confirmation_response(self):
        for signal, gesture in PREVIEW_ACTIONS.items():
            with self.subTest(signal=signal):
                adapter = SimFeedbackAdapter()
                echo = self.proposal(adapter, signal)[0]
                self.assertEqual(echo["kind"], "candidate_echo")
                self.assertEqual(echo["candidate_gesture"], gesture)
                self.assertIsNone(echo["gesture_request"])
                self.assertEqual(adapter.snapshot()["state"], "awaiting_confirmation")
                ack = adapter.handle({"kind": "confirmed", "signal": signal, "at": 2.0})[0]
                self.assertEqual(ack["kind"], "confirmation_response")
                self.assertEqual(ack["proposal_id"], echo["proposal_id"])
                self.assertEqual(ack["gesture_request"], gesture)
                self.assertEqual(adapter.snapshot()["state"], "confirmed")
                self.assertIsNone(adapter.snapshot()["pending"])
                for record in (echo, ack, adapter.snapshot()):
                    self.assertEqual(record["source"], "simulated")
                    self.assertFalse(record["robot_connected"])
                    self.assertFalse(record["api_called"])
                    self.assertFalse(record["physical_motion_completed"])
                    json.dumps(record, allow_nan=False)

    def test_rejection_and_cancellation_do_not_request_a_gesture(self):
        for event_kind, state in (("rejected", "rejected"), ("cancelled", "cancelled")):
            with self.subTest(event_kind=event_kind):
                adapter = SimFeedbackAdapter()
                self.proposal(adapter)
                records = adapter.handle({"kind": event_kind, "signal": "CALL",
                                          "at": 2.0, "reason": "tracking_lost"})
                self.assertEqual(records[0]["state"], state)
                self.assertIsNone(records[0]["gesture_request"])
                self.assertIsNone(adapter.snapshot()["pending"])
                self.assertIsNone(adapter.snapshot()["gesture_request"])
                self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 3.0}), [])

    def test_tracking_loss_from_real_gate_closes_the_same_proposal(self):
        gate, adapter = GestureGate(), SimFeedbackAdapter()
        gate.update("DONE", 0.9, 0.0)
        for event in gate.update("DONE", 0.9, 0.6):
            adapter.handle(event)
        cancellation = gate.update("UNKNOWN", 0.0, 0.7)
        self.assertEqual(cancellation[0]["reason"], "tracking_lost")
        response = adapter.handle(cancellation[0])[0]
        self.assertEqual(response["state"], "cancelled")
        self.assertEqual(response["reason"], "tracking_lost")
        self.assertEqual(gate.respond(True, 0.8), [])
        self.assertEqual(adapter.snapshot()["command_queue_length"], 0)

    def test_expiry_boundary_wins_over_confirmation(self):
        adapter = SimFeedbackAdapter()
        self.proposal(adapter)
        records = adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 6.0})
        self.assertEqual([record["kind"] for record in records], ["timeout"])
        self.assertIsNone(adapter.snapshot()["gesture_request"])
        self.assertEqual(adapter.tick(6.0), [])
        self.assertEqual(adapter.handle({"kind": "timeout", "signal": "CALL", "at": 6.0}), [])

    def test_tick_expires_without_new_observations(self):
        adapter = SimFeedbackAdapter()
        self.proposal(adapter)
        self.assertEqual(adapter.tick(5.999), [])
        self.assertEqual(adapter.tick(6.0)[0]["kind"], "timeout")
        self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 7.0}), [])

    def test_duplicate_events_never_echo_or_acknowledge_twice(self):
        adapter = SimFeedbackAdapter()
        event = {"kind": "proposal", "signal": "CALL", "at": 1.0, "deadline": 6.0}
        self.assertEqual(len(adapter.handle(event)), 1)
        self.assertEqual(adapter.handle(dict(event)), [])
        confirmation = {"kind": "confirmed", "signal": "CALL", "at": 2.0}
        self.assertEqual(len(adapter.handle(confirmation)), 1)
        self.assertEqual(adapter.handle(dict(confirmation)), [])
        self.assertEqual(adapter.handle(event), [])
        self.assertEqual(adapter.snapshot()["state"], "confirmed")

    def test_stale_timestamp_cannot_replace_a_current_proposal(self):
        adapter = SimFeedbackAdapter()
        live = self.proposal(adapter, at=10.0, deadline=15.0)[0]
        before = adapter.snapshot()
        self.assertEqual(self.proposal(adapter, "DONE", at=1.0, deadline=6.0), [])
        self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 9.0}), [])
        self.assertEqual(adapter.tick(8.0), [])
        self.assertEqual(adapter.snapshot(), before)
        self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 11.0})[0]["proposal_id"], live["proposal_id"])

    def test_async_response_must_match_proposal_id_even_for_same_signal(self):
        adapter = SimFeedbackAdapter()
        old = self.proposal(adapter)[0]
        adapter.handle({"kind": "rejected", "signal": "CALL", "at": 2.0})
        new = self.proposal(adapter, at=3.0, deadline=8.0)[0]
        self.assertNotEqual(old["proposal_id"], new["proposal_id"])
        before = adapter.snapshot()
        self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 20.0,
                                         "proposal_id": old["proposal_id"]}), [])
        self.assertEqual(adapter.snapshot(), before)
        ack = adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 4.0,
                              "proposal_id": new["proposal_id"]})[0]
        self.assertEqual(ack["proposal_id"], new["proposal_id"])

    def test_wrong_signal_is_ignored_without_closing_current_proposal(self):
        adapter = SimFeedbackAdapter()
        self.proposal(adapter)
        before = adapter.snapshot()
        self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "DONE", "at": 9.0}), [])
        self.assertEqual(adapter.snapshot(), before)

    def test_failed_echo_cannot_be_confirmed_later(self):
        for fault in ("timeout", "error"):
            with self.subTest(fault=fault):
                adapter = SimFeedbackAdapter()
                failure = self.proposal(adapter, fault=fault)[0]
                self.assertEqual(failure["kind"], "feedback_failed")
                self.assertEqual(failure["phase"], "candidate_echo")
                self.assertEqual(failure["failure"], fault)
                self.assertIsNone(adapter.snapshot()["pending"])
                self.assertIsNone(adapter.snapshot()["gesture_request"])
                self.assertEqual(adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 2.0}), [])

    def test_confirmation_failure_does_not_leave_a_request(self):
        for fault in ("timeout", "error"):
            with self.subTest(fault=fault):
                adapter = SimFeedbackAdapter()
                self.proposal(adapter)
                failure = adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 2.0}, fault=fault)[0]
                self.assertEqual(failure["kind"], "feedback_failed")
                self.assertEqual(failure["phase"], "confirmation_response")
                self.assertIsNone(failure["gesture_request"])
                self.assertIsNone(adapter.snapshot()["gesture_request"])
                self.assertEqual(adapter.snapshot()["command_queue_length"], 0)

    def test_dispatch_cancels_gate_after_failed_echo_and_late_y_is_ignored(self):
        for fault in ("error", "timeout"):
            with self.subTest(fault=fault):
                gate, adapter = GestureGate(), SimFeedbackAdapter()
                gate.update("CALL", 0.9, 0.0)
                proposal = gate.update("CALL", 0.9, 0.6)[0]
                result = dispatch_gate_event(gate, adapter, proposal, fault=fault)
                self.assertEqual(result["feedback_events"][0]["phase"], "candidate_echo")
                self.assertEqual(result["feedback_snapshot"]["state"], "feedback_failed")
                self.assertEqual([event["kind"] for event in result["gate_followup_events"]], ["cancelled"])
                self.assertEqual(result["gate_followup_events"][0]["reason"], "feedback_failed")
                self.assertIsNone(gate.snapshot()["pending"])
                self.assertIsNone(adapter.snapshot()["pending"])
                self.assertEqual(gate.respond(True, 0.9), [])
                self.assertEqual(adapter.snapshot()["state"], "feedback_failed")
                self.assertIsNone(adapter.snapshot()["gesture_request"])

    def test_dispatch_reply_failure_preserves_human_confirmation(self):
        gate, adapter = GestureGate(), SimFeedbackAdapter()
        gate.update("CALL", 0.9, 0.0)
        proposal = gate.update("CALL", 0.9, 0.6)[0]
        echo = dispatch_gate_event(gate, adapter, proposal)
        self.assertEqual(echo["gate_followup_events"], [])
        decision = gate.respond(True, 0.9)[0]
        self.assertEqual(decision["kind"], "confirmed")
        gate_after_decision = gate.snapshot()
        result = dispatch_gate_event(gate, adapter, decision, fault="error")
        self.assertEqual(result["gate_followup_events"], [])
        self.assertEqual(gate.snapshot(), gate_after_decision)
        self.assertEqual(result["feedback_events"][0]["phase"], "confirmation_response")
        self.assertEqual(result["feedback_snapshot"]["state"], "feedback_failed")
        self.assertIsNone(result["feedback_snapshot"]["gesture_request"])

    def test_dispatch_success_keeps_gate_pending_until_human_decision(self):
        gate, adapter = GestureGate(), SimFeedbackAdapter()
        gate.update("HOLD", 0.9, 0.0)
        proposal = gate.update("HOLD", 0.9, 0.6)[0]
        echo = dispatch_gate_event(gate, adapter, proposal)
        self.assertEqual(echo["gate_followup_events"], [])
        self.assertEqual(gate.snapshot()["pending"], "HOLD")
        decision = gate.respond(True, 0.9)[0]
        result = dispatch_gate_event(gate, adapter, decision)
        self.assertEqual(result["gate_followup_events"], [])
        self.assertEqual(result["feedback_events"][0]["gesture_request"], "reject")
        self.assertEqual(result["feedback_snapshot"]["state"], "confirmed")

    def test_new_proposal_clears_previous_simulated_gesture_intent(self):
        adapter = SimFeedbackAdapter()
        self.proposal(adapter)
        adapter.handle({"kind": "confirmed", "signal": "CALL", "at": 2.0})
        self.assertEqual(adapter.snapshot()["gesture_request"], "high wave")
        self.proposal(adapter, "HOLD", at=3.0, deadline=8.0)
        self.assertIsNone(adapter.snapshot()["gesture_request"])
        adapter.handle({"kind": "cancelled", "signal": "HOLD", "at": 4.0, "reason": "signal_changed"})
        self.assertIsNone(adapter.snapshot()["gesture_request"])

    def test_malformed_events_fail_before_mutation(self):
        adapter = SimFeedbackAdapter()
        self.proposal(adapter)
        before = adapter.snapshot()
        bad_events = [
            {"kind": "confirmed", "signal": "CALL", "at": math.nan},
            {"kind": "confirmed", "signal": "CALL", "at": True},
            {"kind": "confirmed", "signal": "BAD", "at": 2.0},
            {"kind": "proposal", "signal": "DONE", "at": 2.0, "deadline": 1.0},
            {"kind": "confirmed", "signal": "CALL", "at": 2.0, "proposal_id": 1},
        ]
        for event in bad_events:
            with self.subTest(event=event), self.assertRaises(ValueError):
                adapter.handle(event)
            self.assertEqual(adapter.snapshot(), before)

    def test_output_and_snapshot_cannot_mutate_adapter_state(self):
        adapter = SimFeedbackAdapter()
        echo = self.proposal(adapter)[0]
        echo["message"] = "changed"
        snapshot = adapter.snapshot()
        snapshot["last_response"]["message"] = "changed again"
        self.assertNotEqual(adapter.snapshot()["last_response"]["message"], "changed")
        self.assertNotEqual(adapter.snapshot()["last_response"]["message"], "changed again")


if __name__ == "__main__":
    unittest.main()
