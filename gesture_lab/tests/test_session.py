"""Deterministic workflow race checks; no SDK, process, camera or network."""
from copy import deepcopy
import json
import unittest

from session import Session
from signal_catalog import PERSONAS, audio_clip_name, speech_text


class FakeBridge:
    def __init__(self):
        self.requests = []
        self.responses = []
        self.ready = True
        self.closed = False
        self.busy = False

    def snapshot(self):
        return {"ready": self.ready, "mode": "mock", "source": "mock_sdk",
                "alive": not self.closed, "busy": self.busy}

    def submit(self, request):
        if self.busy or not self.ready:
            raise RuntimeError("not ready")
        self.requests.append(deepcopy(request))
        self.busy = True

    def respond(self, *, request=None, status="ok", code=0, **fields):
        request = request or self.requests[-1]
        response = {key: request[key] for key in ("version", "session_id", "proposal_id", "request_id", "operation")}
        response.update(status=status, code=code, source="mock_sdk", api_called=False,
                        physical_motion_completed=False)
        response.update(fields)
        self.responses.append(response)

    def poll(self):
        responses, self.responses = self.responses, []
        if responses:
            self.busy = False
        return responses

    def close(self):
        self.closed = True
        self.ready = False


class SessionTests(unittest.TestCase):
    def make(self, **options):
        bridge = FakeBridge()
        self.events = []
        session = Session(bridge, event_sink=self.events.append,
                          speech_pause_seconds=options.pop("speech_pause_seconds", 0), **options)
        return session, bridge

    def propose(self, session, signal="CALL", start=0):
        for offset in (0, .3, .6):
            state = session.observe(signal, .9, start + offset)
        self.assertEqual(state["phase"], "echo_pending")
        self.assertFalse(state["can_confirm"])
        return state["proposal_id"]

    def echo(self, session, bridge, at=.7):
        bridge.respond()
        return session.tick(at)

    def confirm(self, session, bridge, signal="CALL"):
        token = self.propose(session, signal)
        self.echo(session, bridge)
        state = session.respond(True, token, .8)
        self.assertEqual(state["phase"], "reply_pending")
        return token

    def complete(self, session, bridge, signal="CALL"):
        token = self.confirm(session, bridge, signal)
        bridge.respond()
        session.observe(signal, .9, .9)
        bridge.respond()
        session.tick(1)
        session.tick(3)
        bridge.respond()
        state = session.tick(3.1)
        self.assertEqual(state["phase"], "completed")
        return token

    def test_normal_call_has_two_speech_requests_then_matching_pose_and_release(self):
        session, bridge = self.make()
        self.complete(session, bridge)
        state = session.snapshot()
        self.assertEqual(state["phase"], "completed")
        self.assertTrue(state["requires_result_review"])
        self.assertEqual([r["operation"] for r in bridge.requests], ["play_audio", "play_audio", "gesture", "release"])
        self.assertEqual([r["payload"] for r in bridge.requests],
                         [{"clip": "pose_standard_call_echo"}, {"clip": "pose_standard_call_confirmed"},
                          {"name": "right hand up"}, {}])
        self.assertEqual(sum(e["kind"] == "human_confirmation" for e in self.events), 1)
        self.assertFalse(state["physical_motion_completed"])
        self.assertFalse(state["speech_completion_observed"])
        self.assertEqual(sum(e["kind"] == "request_sent" for e in self.events), 4)
        self.assertEqual(sum(e["kind"] == "response_received" for e in self.events), 4)
        json.dumps(state, allow_nan=False)

    def test_both_arms_release_once_after_dwell_and_need_no_tracking_for_cleanup(self):
        session, bridge = self.make(hold_seconds=2)
        self.confirm(session, bridge, "DONE")
        bridge.respond()
        session.observe("DONE", .9, .9)
        self.assertEqual(bridge.requests[-1]["payload"], {"name": "hands up"})
        bridge.respond()
        self.assertEqual(session.tick(1)["phase"], "holding")
        session.tick(2.99)
        self.assertEqual(len(bridge.requests), 3)
        self.assertEqual(session.tick(3)["phase"], "release_pending")
        self.assertEqual(bridge.requests[-1]["operation"], "release")
        bridge.respond()
        self.assertEqual(session.tick(3.1)["phase"], "completed")
        session.tick(4)
        self.assertEqual(len(bridge.requests), 4)

    def test_confirmation_before_echo_ack_is_not_accepted_even_if_reply_is_waiting(self):
        session, bridge = self.make()
        token = self.propose(session)
        bridge.respond()
        state = session.respond(True, token, .7)
        self.assertFalse(state["proposal"]["human_confirmed"])
        self.assertEqual(len(bridge.requests), 1)
        self.assertTrue(session.tick(.7)["can_confirm"])

    def test_stale_token_and_duplicate_confirmation_do_not_duplicate_rpc(self):
        session, bridge = self.make()
        token = self.propose(session)
        self.echo(session, bridge)
        session.respond(True, "old-proposal", .75)
        self.assertEqual(len(bridge.requests), 1)
        session.respond(True, token, .8)
        session.respond(True, token, .81)
        self.assertEqual(len(bridge.requests), 2)

    def test_tracking_loss_after_human_confirmation_abandons_reply_and_no_gesture(self):
        session, bridge = self.make()
        self.confirm(session, bridge)
        bridge.respond()
        state = session.observe("UNKNOWN", 0, .9)
        self.assertEqual(state["phase"], "cancelled")
        self.assertEqual(len(bridge.requests), 2)
        self.assertIsNone(state["inflight"])

    def test_observation_gap_wins_over_late_confirmation_reply(self):
        session, bridge = self.make()
        self.confirm(session, bridge)
        bridge.respond()
        state = session.tick(1.10001)
        self.assertEqual(state["phase"], "cancelled")
        self.assertEqual(len(bridge.requests), 2)

    def test_echo_failure_cancels_gate_and_prevents_confirmation(self):
        session, bridge = self.make()
        token = self.propose(session)
        bridge.respond(status="error", code=3104)
        state = session.tick(.7)
        self.assertEqual(state["phase"], "failed")
        self.assertIsNone(state["gate"]["pending"])
        session.respond(True, token, .8)
        self.assertEqual(len(bridge.requests), 1)

    def test_reply_error_never_sends_gesture(self):
        session, bridge = self.make()
        self.confirm(session, bridge)
        bridge.respond(status="error", code=3102)
        self.assertEqual(session.tick(.9)["phase"], "failed")
        self.assertEqual(len(bridge.requests), 2)

    def test_motion_timeout_marks_uncertain_and_never_retries(self):
        session, bridge = self.make(rpc_timeout=.2)
        self.confirm(session, bridge)
        bridge.respond()
        session.observe("CALL", .9, .9)
        state = session.tick(1.1)
        self.assertEqual(state["phase"], "failed")
        self.assertTrue(state["requires_operator_check"])
        bridge.respond()
        session.tick(1.2)
        session.observe("DONE", .9, 1.3)
        self.assertEqual(len(bridge.requests), 3)

    def test_wrong_response_identity_cannot_advance_current_workflow(self):
        session, bridge = self.make()
        self.propose(session)
        bridge.respond(session_id="other-session")
        state = session.tick(.7)
        self.assertEqual(state["phase"], "echo_pending")
        self.assertIsNotNone(state["inflight"])
        self.assertFalse(state["can_confirm"])

    def test_malformed_matched_success_fails_closed(self):
        for fields in ({"code": None}, {"physical_motion_completed": True},
                       {"source": "live_sdk"}, {"api_called": True},
                       {"audio_duration_seconds": float("nan")}):
            with self.subTest(fields=fields):
                session, bridge = self.make()
                self.propose(session)
                bridge.respond(**fields)
                self.assertEqual(session.tick(.7)["phase"], "failed")
                self.assertEqual(len(bridge.requests), 1)

    def test_stop_during_unacknowledged_motion_cannot_schedule_release_or_more_motion(self):
        session, bridge = self.make()
        self.confirm(session, bridge, "DONE")
        bridge.respond()
        session.observe("DONE", .9, .9)
        state = session.stop(1)
        self.assertEqual(state["phase"], "stopped")
        self.assertTrue(state["requires_operator_check"])
        self.assertTrue(bridge.closed)
        bridge.respond()
        session.tick(4)
        self.assertEqual(len(bridge.requests), 3)

    def test_cancel_while_holding_releases_once_and_records_cancellation(self):
        session, bridge = self.make()
        self.confirm(session, bridge, "DONE")
        bridge.respond()
        session.observe("DONE", .9, .9)
        bridge.respond()
        session.tick(1)
        state = session.cancel(now=1.1)
        self.assertEqual(state["phase"], "release_pending")
        self.assertEqual(bridge.requests[-1]["operation"], "release")
        self.assertEqual(sum(e["kind"] == "workflow_cancelled" for e in self.events), 1)

    def test_audio_duration_paces_confirmation_and_gesture(self):
        session, bridge = self.make()
        token = self.propose(session)
        bridge.respond(audio_duration_seconds=1.0)
        self.assertEqual(session.tick(.7)["phase"], "echo_settling")
        for now in (.9, 1.2, 1.5):
            self.assertFalse(session.observe("CALL", .9, now)["can_confirm"])
        self.assertTrue(session.observe("CALL", .9, 1.7)["can_confirm"])
        session.respond(True, token, 1.8)
        bridge.respond(audio_duration_seconds=.6)
        session.observe("CALL", .9, 1.9)
        session.observe("CALL", .9, 2.2)
        self.assertEqual(len(bridge.requests), 2)
        session.observe("CALL", .9, 2.5)
        self.assertEqual(len(bridge.requests), 3)

    def test_audio_longer_than_deadline_never_enables_confirmation(self):
        session, bridge = self.make(confirm_timeout=1)
        token = self.propose(session)
        bridge.respond(audio_duration_seconds=2)
        session.tick(.7)
        for now in (.9, 1.2, 1.5, 1.6, 1.9, 2.2, 2.5, 2.8):
            self.assertFalse(session.observe("CALL", .9, now)["can_confirm"])
        session.respond(True, token, 2.9)
        self.assertEqual(len(bridge.requests), 1)

    def test_neutral_required_before_repeating_same_signal(self):
        session, bridge = self.make()
        token = self.propose(session)
        self.echo(session, bridge)
        session.respond(False, token, .8)
        for now in (.9, 1.2, 1.5, 1.8):
            session.observe("CALL", .9, now)
        self.assertEqual(len(bridge.requests), 1)
        session.observe("UNKNOWN", .9, 1.9)
        self.propose(session, start=2)
        self.assertEqual(len(bridge.requests), 2)

    def test_backend_loss_cancels_pending_and_requires_restart(self):
        session, bridge = self.make()
        self.propose(session)
        bridge.ready = False
        state = session.tick(.7)
        self.assertEqual(state["phase"], "failed")
        self.assertTrue(state["restart_required"])
        self.assertIsNone(state["gate"]["pending"])

    def test_log_failure_before_submit_sends_nothing(self):
        bridge = FakeBridge()
        def fail_on_request(event):
            if event["kind"] == "rpc_requested":
                raise OSError("disk full")
        session = Session(bridge, event_sink=fail_on_request)
        session.observe("CALL", .9, 0)
        session.observe("CALL", .9, .3)
        with self.assertRaisesRegex(OSError, "disk full"):
            session.observe("CALL", .9, .6)
        self.assertEqual(bridge.requests, [])
        self.assertTrue(session.snapshot()["restart_required"])
        self.assertIsNone(session.snapshot()["gate"]["pending"])

    def test_clock_and_json_validation_preserve_state(self):
        session, bridge = self.make()
        session.observe("CALL", .9, 1)
        with self.assertRaises(ValueError):
            session.tick(.9)
        with self.assertRaises(ValueError):
            session.observe("not-signal", .9, 2)
        state = session.observe("CALL", float("nan"), 1.1)
        self.assertEqual(state["observation"]["confidence"], 0)
        json.dumps(state, allow_nan=False)

    def test_explicit_english_tts_fallback_uses_known_english_text(self):
        session, bridge = self.make(voice_mode="tts_en")
        self.confirm(session, bridge)
        self.assertEqual([r["operation"] for r in bridge.requests], ["speak", "speak"])
        self.assertTrue(all(r["payload"]["text"].isascii() for r in bridge.requests))

    def test_t_pose_is_display_only_and_cannot_be_confirmed(self):
        session, bridge = self.make()
        for now in (0, .3, .6, .9, 1.2):
            state = session.observe("HOLD", .95, now)
        self.assertEqual(state["observation"]["label"], "HOLD")
        self.assertEqual(state["phase"], "idle")
        self.assertIsNone(state["proposal"])
        self.assertFalse(state["can_confirm"])
        self.assertEqual(bridge.requests, [])
        self.assertFalse(next(item for item in state["signal_catalog"] if item["signal"] == "HOLD")["enabled"])

    def test_t_pose_cancels_an_executable_proposal(self):
        for after_confirmation in (False, True):
            with self.subTest(after_confirmation=after_confirmation):
                session, bridge = self.make()
                token = self.propose(session)
                self.echo(session, bridge)
                if after_confirmation:
                    session.respond(True, token, .8)
                    bridge.respond()
                state = session.observe("HOLD", .95, .9)
                self.assertEqual(state["phase"], "cancelled")
                self.assertFalse(state["can_confirm"])
                session.respond(True, token, 1)
                self.assertFalse(any(r["operation"] == "gesture" for r in bridge.requests))

    def test_persona_clips_and_display_text_share_catalog(self):
        for persona in PERSONAS:
            with self.subTest(persona=persona):
                session, bridge = self.make(persona=persona)
                self.confirm(session, bridge)
                state = session.snapshot()
                self.assertEqual(state["persona"], persona)
                self.assertEqual(state["persona_info"]["id"], persona)
                self.assertEqual([r["payload"]["clip"] for r in bridge.requests],
                                 [audio_clip_name("CALL", phase, persona) for phase in ("echo", "confirmed")])
                self.assertEqual(state["speech"], {phase: speech_text("CALL", phase, persona)
                                                  for phase in ("echo", "confirmed")})
        for persona in ("unknown", None, [], True):
            with self.subTest(persona=persona), self.assertRaises(ValueError):
                self.make(persona=persona)

    def test_result_review_blocks_new_proposals_until_human_review(self):
        session, bridge = self.make()
        token = self.complete(session, bridge)
        for now, label in ((3.2, "UNKNOWN"), (3.5, "DONE"), (3.8, "DONE"), (4.1, "DONE")):
            state = session.observe(label, .9, now)
        self.assertEqual(len(bridge.requests), 4)
        self.assertEqual(state["proposal_id"], token)
        self.assertTrue(state["requires_result_review"])
        state = session.record_result_review(True, token, now=4.2, simulated=True)
        self.assertFalse(state["requires_result_review"])
        self.assertFalse(state["result_review"]["human_reported_motion_completed"])
        self.assertFalse(state["physical_motion_completed"])
        self.assertEqual(len(bridge.requests), 4)
        self.assertTrue(state["needs_neutral_after_review"])
        for now in (4.3, 4.6, 4.9):
            session.observe("DONE", .9, now)
        self.assertEqual(len(bridge.requests), 4)
        session.observe("UNKNOWN", 0, 5.0)
        self.assertTrue(session.snapshot()["needs_neutral_after_review"])
        session.observe("UNKNOWN", .9, 5.1)
        self.assertFalse(session.snapshot()["needs_neutral_after_review"])
        self.propose(session, "DONE", start=5.2)

    def test_review_does_not_rearm_same_pose_without_neutral(self):
        session, bridge = self.make()
        token = self.complete(session, bridge)
        session.record_result_review(True, token, now=3.2, simulated=True)
        for now in (3.3, 3.6, 3.9, 4.2):
            session.observe("CALL", .9, now)
        self.assertEqual(len(bridge.requests), 4)
        session.observe("HOLD", .9, 4.3)
        for now in (4.4, 4.7, 5):
            session.observe("CALL", .9, now)
        self.assertEqual(len(bridge.requests), 4)
        session.observe("UNKNOWN", .9, 5.1)
        self.propose(session, "CALL", start=5.2)
        self.assertEqual(len(bridge.requests), 5)

    def test_negative_review_halts_without_sending_or_retrying(self):
        session, bridge = self.make()
        token = self.complete(session, bridge)
        state = session.record_result_review(False, token, now=3.2, simulated=True)
        self.assertTrue(state["requires_operator_check"])
        self.assertTrue(state["restart_required"])
        self.assertEqual(state["phase"], "failed")
        for now in (3.3, 3.6, 3.9):
            session.observe("DONE", .9, now)
        self.assertEqual(len(bridge.requests), 4)

    def test_review_is_a_human_report_and_remains_possible_after_stop(self):
        session, bridge = self.make()
        token = self.complete(session, bridge)
        session.stop(3.2)
        state = session.record_result_review(True, token, now=3.3)
        self.assertEqual(state["phase"], "stopped")
        self.assertTrue(state["stopped"])
        self.assertTrue(state["restart_required"])
        self.assertTrue(state["result_review"]["human_reported_motion_completed"])
        self.assertFalse(state["physical_motion_completed"])
        review = self.events[-1]
        self.assertEqual(review["kind"], "human_result_review")
        self.assertTrue(review["human_reported_motion_completed"])
        self.assertFalse(review["physical_motion_completed"])
        self.assertEqual(review["event_id"], f"{session.session_id}:{len(self.events)}")
        self.assertEqual(len(bridge.requests), 4)

    def test_stale_duplicate_and_pre_motion_result_reviews_are_rejected(self):
        session, bridge = self.make()
        with self.assertRaises(ValueError):
            session.record_result_review(True, "no-proposal", now=0)
        token = self.complete(session, bridge)
        before = session.snapshot()
        for args in ((True, "wrong"), (1, token), (True, token, 3.2, "false")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                session.record_result_review(*args)
            self.assertEqual(session.snapshot(), before)
        session.record_result_review(True, token, now=3.3, simulated=True)
        with self.assertRaises(ValueError):
            session.record_result_review(False, token, now=3.4, simulated=True)
        self.assertEqual(sum(e["kind"] == "human_result_review" for e in self.events), 1)


if __name__ == "__main__":
    unittest.main()
