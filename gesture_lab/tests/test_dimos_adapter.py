"""Agent capabilities cannot stand in for a human or dispatch arm commands."""
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from session import Session
from test_desk_runtime import FakeBridge


def fast_session(bridge, **kwargs):
    return Session(bridge, stable_seconds=0, speech_pause_seconds=0,
                   hold_seconds=1.0, **kwargs)


class DimosAdapterTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch("desk_runtime.BridgeClient", FakeBridge).start()
        patch("desk_runtime.Session", fast_session).start()

    def make(self, **kwargs):
        runtime = DeskRuntime(run_dir=self.temp.name, **kwargs)
        self.addCleanup(runtime.close)
        return runtime, DimosAdapter(runtime)

    def action(self, runtime, action, **fields):
        return runtime.action({"action": action, "session_id": runtime.snapshot()["session_id"], **fields})

    def wait(self, runtime, condition, timeout=2):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state = runtime.snapshot()
            if condition(state):
                return state
            time.sleep(.01)
        self.fail("Expected workflow state did not arrive: " + runtime.snapshot()["phase"])

    def test_only_four_tools_and_reads_have_no_side_effects(self):
        runtime, adapter = self.make()
        names = {tool["name"] for tool in adapter.tools()}
        self.assertEqual(names, {"get_handsign_state", "get_handsign_events", "cancel_pending_handsign", "propose_port_task"})
        for _ in range(3):
            state = adapter.call_tool("get_handsign_state", {})
            events = adapter.call_tool("get_handsign_events", {})
        self.assertFalse(state["agent_can_confirm"])
        self.assertFalse(state["agent_can_review_result"])
        self.assertFalse(state["agent_can_submit_observation"])
        self.assertFalse(state["agent_can_send_motion"])
        self.assertEqual(events["events"], [])
        self.assertEqual(FakeBridge.instances[0].requests, [])
        self.assertIsNone(runtime._view_at)

    def test_disallowed_tools_and_extra_arguments_cannot_confirm_or_inject(self):
        runtime, adapter = self.make()
        for name in ("confirm", "respond", "observe", "demo", "camera_start", "restart", "gesture", "release", "stop",
                     "result_review", "record_result_review", "persona", "set_persona", "signal_definitions"):
            with self.subTest(tool=name), self.assertRaises(ValueError):
                adapter.call_tool(name, {"accepted": True})
        for name, args in (("get_handsign_state", {"confirm": True}),
                           ("get_handsign_state", {"result_review": {"accepted": True}}),
                           ("get_handsign_state", {"persona": "kansai"}),
                           ("get_handsign_state", {"signal_definitions": [{"signal": "HOLD", "enabled": True}]}),
                           ("get_handsign_events", {"path": "events.jsonl"}),
                           ("cancel_pending_handsign", {"session_id": "x", "proposal_id": "y", "reason": "arbitrary"})):
            with self.subTest(tool=name), self.assertRaises(ValueError):
                adapter.call_tool(name, args)
        with self.assertRaises(ValueError):
            adapter.call_tool("get_handsign_state", [])
        self.assertEqual(FakeBridge.instances[0].requests, [])

    def test_persona_and_signal_definitions_are_read_only_metadata(self):
        runtime, adapter = self.make(persona="kansai")
        state = adapter.call_tool("get_handsign_state", {})
        self.assertEqual(state["persona"], "kansai")
        definitions = {item["signal"]: item for item in state["signal_definitions"]}
        self.assertEqual(definitions["CALL"]["registered_arm_response"], "right hand up")
        self.assertEqual(definitions["DONE"]["registered_arm_response"], "hands up")
        self.assertTrue(definitions["CALL"]["enabled"])
        self.assertTrue(definitions["DONE"]["enabled"])
        self.assertFalse(definitions["HOLD"]["enabled"])
        self.assertIsNone(definitions["HOLD"]["registered_arm_response"])
        for item in definitions.values():
            self.assertEqual(set(item), {"signal", "name_ja", "enabled", "registered_arm_response"})
        # Mutating a tool result must not edit either the reviewed catalog or
        # the human-selected personality.
        state["persona"] = "gentle"
        definitions["HOLD"].update(enabled=True, registered_arm_response="hands up")
        fresh = adapter.call_tool("get_handsign_state", {})
        self.assertEqual(fresh["persona"], "kansai")
        self.assertFalse(next(item for item in fresh["signal_definitions"] if item["signal"] == "HOLD")["enabled"])
        self.assertEqual(FakeBridge.instances[0].requests, [])
        self.assertIsNone(runtime._view_at)

    def test_disabled_hold_remains_visible_without_proposal_or_dispatch(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="HOLD")
        self.wait(runtime, lambda state: state["observation"]["label"] == "HOLD")
        state = adapter.call_tool("get_handsign_state", {})
        self.assertEqual(state["observation"]["label"], "HOLD")
        self.assertIsNone(state["proposal"])
        self.assertFalse(state["can_human_confirm"])
        self.assertFalse(state["can_cancel_pending"])
        self.assertEqual(FakeBridge.instances[0].requests, [])

    def test_tool_output_omits_raw_diagnostics_paths_and_payloads(self):
        runtime, adapter = self.make()
        secret = "private-token-C:/private/trace.log"
        with runtime._lock:
            runtime._session._emit("bridge_error", time.monotonic(), error=secret)
            runtime._session._last_response = {"message": secret, "data": secret,
                                               "code": 0, "status": "ok", "operation": "play_audio"}
            runtime._session._emit("request_sent", time.monotonic(), request={
                "request_id": "valid-id", "operation": "speak", "payload": {"text": secret}},
                workflow_phase="echo_pending")
            runtime._session._emit("human_result_review", time.monotonic(), accepted=True,
                simulated=False, human_reported_motion_completed=True,
                physical_motion_completed=True, result_review={"notes": secret}, persona=secret)
        output = json.dumps([adapter.call_tool("get_handsign_state", {}), adapter.call_tool("get_handsign_events", {})])
        self.assertNotIn(secret, output)
        self.assertNotIn("log_file", output)
        self.assertNotIn("payload", output)
        self.assertNotIn("backend", output)
        review = next(event for event in adapter.call_tool("get_handsign_events", {})["events"]
                      if event["kind"] == "human_result_review")
        self.assertTrue(review["accepted"])
        self.assertFalse(review["simulated"])
        self.assertFalse(review["physical_motion_completed"])
        self.assertNotIn("human_reported_motion_completed", review)
        self.assertNotIn("result_review", review)

    def test_result_review_remains_human_owned_after_done(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="DONE")
        state = self.wait(runtime, lambda state: state["can_confirm"])
        self.action(runtime, "confirm", proposal_id=state["proposal_id"])
        self.wait(runtime, lambda state: state["requires_result_review"])
        bridge = FakeBridge.instances[0]
        self.assertEqual([request["operation"] for request in bridge.requests],
                         ["play_audio", "play_audio", "gesture", "release"])
        self.assertEqual(bridge.requests[2]["payload"], {"name": "hands up"})
        count = len(bridge.requests)
        for _ in range(3):
            observed = adapter.call_tool("get_handsign_state", {})
            adapter.call_tool("get_handsign_events", {})
            self.assertTrue(observed["requires_result_review"])
            self.assertFalse(observed["agent_can_review_result"])
            self.assertFalse(observed["physical_motion_completed"])
        for name in ("result_review", "record_result_review"):
            with self.subTest(tool=name), self.assertRaises(ValueError):
                adapter.call_tool(name, {"session_id": state["session_id"],
                                        "proposal_id": state["proposal_id"], "accepted": True})
        self.assertTrue(runtime.snapshot()["requires_result_review"])
        self.assertEqual(len(bridge.requests), count)
        # Only the local human action changes the review state. It sends no RPC
        # and the agent still receives no assertion of measured completion.
        self.action(runtime, "result_review", proposal_id=state["proposal_id"], accepted=True)
        reviewed = adapter.call_tool("get_handsign_state", {})
        self.assertFalse(reviewed["requires_result_review"])
        self.assertFalse(reviewed["physical_motion_completed"])
        self.assertEqual(len(bridge.requests), count)
        events = adapter.call_tool("get_handsign_events", {"limit": 100})["events"]
        event = next(event for event in events if event["kind"] == "human_result_review")
        self.assertTrue(event["accepted"])
        self.assertTrue(event["simulated"])
        self.assertFalse(event["physical_motion_completed"])

    def test_cancel_echo_is_correlated_and_late_response_cannot_move(self):
        runtime, adapter = self.make()
        bridge = FakeBridge.instances[0]
        bridge.autorespond = False
        self.action(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["phase"] == "echo_pending")
        args = {key: state[key] for key in ("session_id", "proposal_id")}
        cancelled = adapter.call_tool("cancel_pending_handsign", args)
        self.assertTrue(cancelled["cancelled"])
        self.assertEqual(cancelled["state"]["phase"], "cancelled")
        with self.assertRaises(ValueError):
            adapter.call_tool("cancel_pending_handsign", args)
        bridge.respond()
        self.wait(runtime, lambda s: s["inflight"] is None)
        self.assertEqual([request["operation"] for request in bridge.requests], ["play_audio"])
        self.assertFalse(runtime.snapshot()["can_confirm"])

    def test_stale_identifiers_do_not_cancel_current_or_new_session(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        for args in ({"session_id": "old", "proposal_id": state["proposal_id"]},
                     {"session_id": state["session_id"], "proposal_id": "old"}):
            with self.assertRaises(ValueError):
                adapter.call_tool("cancel_pending_handsign", args)
        self.assertTrue(runtime.snapshot()["can_confirm"])
        self.action(runtime, "restart")
        self.action(runtime, "demo", label="DONE")
        fresh = self.wait(runtime, lambda s: s["can_confirm"])
        with self.assertRaises(ValueError):
            adapter.call_tool("cancel_pending_handsign", {key: state[key] for key in ("session_id", "proposal_id")})
        self.assertEqual(runtime.snapshot()["proposal_id"], fresh["proposal_id"])
        self.assertTrue(runtime.snapshot()["can_confirm"])

    def test_cancel_after_human_confirmation_before_arm_dispatch(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="DONE")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        bridge = FakeBridge.instances[0]
        bridge.autorespond = False
        self.action(runtime, "confirm", proposal_id=state["proposal_id"])
        self.assertEqual(runtime.snapshot()["phase"], "reply_pending")
        adapter.call_tool("cancel_pending_handsign", {key: state[key] for key in ("session_id", "proposal_id")})
        bridge.respond()
        self.wait(runtime, lambda s: s["inflight"] is None)
        self.assertEqual([request["operation"] for request in bridge.requests], ["play_audio", "play_audio"])

    def test_cancel_cannot_release_a_held_arm(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="DONE")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.action(runtime, "confirm", proposal_id=state["proposal_id"])
        self.wait(runtime, lambda s: s["phase"] == "holding")
        before = len(FakeBridge.instances[0].requests)
        self.assertFalse(adapter.call_tool("get_handsign_state", {})["can_cancel_pending"])
        with self.assertRaises(ValueError):
            adapter.call_tool("cancel_pending_handsign", {key: state[key] for key in ("session_id", "proposal_id")})
        self.assertEqual(len(FakeBridge.instances[0].requests), before)
        self.assertEqual(runtime.snapshot()["phase"], "holding")

    def test_cancel_cannot_interrupt_inflight_arm_request(self):
        runtime, adapter = self.make()
        self.action(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        self.action(runtime, "confirm", proposal_id=state["proposal_id"])
        FakeBridge.instances[0].autorespond = False
        self.wait(runtime, lambda s: s["phase"] == "gesture_pending")
        with self.assertRaises(ValueError):
            adapter.call_tool("cancel_pending_handsign", {key: state[key] for key in ("session_id", "proposal_id")})
        self.assertEqual([r["operation"] for r in FakeBridge.instances[0].requests], ["play_audio", "play_audio", "gesture"])

    def test_agent_polling_does_not_keep_human_lease_or_late_ack_alive(self):
        runtime, adapter = self.make(view_timeout=.18)
        runtime.view_heartbeat()
        self.action(runtime, "demo", label="CALL")
        state = self.wait(runtime, lambda s: s["can_confirm"])
        FakeBridge.instances[0].autorespond = False
        self.action(runtime, "confirm", proposal_id=state["proposal_id"])
        original_heartbeat = runtime._view_at
        end = time.monotonic() + .3
        while time.monotonic() < end:
            adapter.call_tool("get_handsign_state", {})
            adapter.call_tool("get_handsign_events", {})
            time.sleep(.005)
        self.assertEqual(runtime._view_at, original_heartbeat)
        self.assertFalse(adapter.call_tool("get_handsign_state", {})["human_viewer_connected"])
        FakeBridge.instances[0].respond()
        self.wait(runtime, lambda s: s["inflight"] is None)
        self.assertFalse(any(r["operation"] in ("gesture", "release") for r in FakeBridge.instances[0].requests))

    def test_event_pagination_and_history_gap_are_explicit(self):
        runtime, adapter = self.make()
        with runtime._lock:
            for _ in range(105):
                runtime._session._emit("confirmation_ignored", time.monotonic(), reason="stale_or_inactive_proposal")
        first = adapter.call_tool("get_handsign_events", {"limit": 7})
        self.assertEqual(len(first["events"]), 7)
        self.assertTrue(first["gap"])
        self.assertEqual(first["cursor_status"], "history_gap")
        self.assertTrue(first["has_more"])
        second = adapter.call_tool("get_handsign_events", {"after_event_id": first["next_cursor"], "limit": 100})
        self.assertEqual(len(second["events"]), 93)
        self.assertFalse(second["gap"])
        self.assertFalse(second["has_more"])
        self.assertTrue(set(e["event_id"] for e in first["events"]).isdisjoint(e["event_id"] for e in second["events"]))
        end = adapter.call_tool("get_handsign_events", {"after_event_id": second["next_cursor"]})
        self.assertEqual(end["events"], [])
        self.assertEqual(end["next_cursor"], second["next_cursor"])

    def test_old_session_and_invalid_event_cursors(self):
        runtime, adapter = self.make()
        with runtime._lock:
            runtime._session._emit("confirmation_ignored", time.monotonic(), reason="stale_or_inactive_proposal")
        old = adapter.call_tool("get_handsign_events", {})["next_cursor"]
        self.action(runtime, "restart")
        result = adapter.call_tool("get_handsign_events", {"after_event_id": old})
        self.assertTrue(result["gap"])
        self.assertEqual(result["cursor_status"], "different_session")
        self.assertIsNone(result["next_cursor"])
        for args in ({"limit": True}, {"limit": 0}, {"limit": 101}, {"after_event_id": "not-a-cursor"},
                     {"after_event_id": runtime.snapshot()["session_id"] + ":100"}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                adapter.call_tool("get_handsign_events", args)


if __name__ == "__main__":
    unittest.main()
