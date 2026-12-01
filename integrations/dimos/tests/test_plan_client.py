"""Conversation-to-desk proposal boundary, using loopback HTTP only."""
import io
from http.client import InvalidURL
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "gesture_lab"))
from plan_client import PlanClient
from g1_dimos_observer.connection import EXPECTED_TOOLS, REFERENCE_COMMIT
from dimos_gateway import DimosGateway


class ProposalAdapter:
    def __init__(self):
        self.calls = []
        self.names = sorted(EXPECTED_TOOLS)

    def tools(self):
        return [{"name": name, "description": name, "inputSchema": {"type": "object"}}
                for name in self.names]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "get_handsign_state":
            return {"session_id": "current-session", "phase": "idle", "persona": "kansai",
                    "voice": "metan", "speech_rate": "fast", "task_settings": {"signals": ["CALL"]}}
        if name == "propose_port_task":
            return {"plan": {**arguments, "status": "pending"}, "robot_commands_sent": False}
        raise ValueError("Unsupported test operation")


class PlanClientTests(unittest.TestCase):
    def setUp(self):
        self.adapter = ProposalAdapter()
        self.server = DimosGateway(self.adapter, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        self.thread.start()
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "connection.json"
        path.write_text(json.dumps({"mcp_server_url": self.server.url,
            "tool_names": sorted(EXPECTED_TOOLS), "dimos_reference_commit": REFERENCE_COMMIT}), encoding="utf-8")
        self.client = PlanClient(path)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.tmp.cleanup()

    def test_proposal_uses_current_session_and_preserves_voice_without_accepting(self):
        self.client.connect()
        result = self.client.propose({"instruction": "Use a gentle voice for hand signs",
            "persona": "gentle", "voice": "zundamon", "speech_rate": "slow", "signals": ["DONE"]})
        self.assertEqual([name for name, _ in self.adapter.calls],
                         ["get_handsign_state", "propose_port_task"])
        plan = result["plan"]
        self.assertEqual(plan["session_id"], "current-session")
        self.assertEqual((plan["voice"], plan["speech_rate"], plan["signals"]), ("zundamon", "slow", ["DONE"]))
        self.assertEqual(plan["status"], "pending")
        self.assertFalse(result["robot_commands_sent"])

    def test_no_human_acceptance_motion_camera_or_cancellation_capability(self):
        for name in ("confirm", "task_accept", "result_review", "gesture", "camera_start", "cancel_pending_handsign"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.client.tool(name, {})
        self.assertEqual(self.adapter.calls, [])

    def test_additional_command_fields_or_unsupported_task_never_reach_proposal(self):
        self.client.connect()
        for plan in ({"instruction": "start", "gesture": 23},
                     {"instruction": "start", "session_id": "stale"},
                     {"instruction": "start", "task": "operate_crane"},
                     {"instruction": "start", "voice": "uninstalled"}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                self.client.propose(plan)
        self.assertFalse(any(name == "propose_port_task" for name, _ in self.adapter.calls))

    def test_handshake_rejects_changed_or_duplicated_tool_contract(self):
        for names in ([*EXPECTED_TOOLS, "gesture"], [*EXPECTED_TOOLS, "propose_port_task"], ["get_handsign_state"]):
            self.adapter.names = names
            with self.assertRaises(RuntimeError):
                self.client.connect()
        self.assertEqual(self.adapter.calls, [])

    def test_transport_error_and_oversized_response_do_not_echo_capability(self):
        for error in (ValueError(self.server.url), OSError(self.server.url), InvalidURL(self.server.url)):
            with patch.object(self.client._http, "open", side_effect=error):
                with self.assertRaises(RuntimeError) as caught:
                    self.client.connect()
            self.assertNotIn(self.server.capability, str(caught.exception))
        with patch.object(self.client._http, "open", return_value=io.BytesIO(b" " * 512001)):
            with self.assertRaises(RuntimeError) as caught:
                self.client.connect()
        self.assertNotIn(self.server.capability, str(caught.exception))

    def test_tool_requires_successful_current_handshake(self):
        with self.assertRaises(RuntimeError):
            self.client.tool("get_handsign_state")
        self.assertEqual(self.adapter.calls, [])
        self.client.connect()
        self.adapter.names = ["get_handsign_state"]
        with self.assertRaises(RuntimeError):
            self.client.connect()
        with self.assertRaises(RuntimeError):
            self.client.propose({"instruction": "continue"})
        self.assertEqual(self.adapter.calls, [])

    def test_unspecified_persona_voice_rate_and_signal_subset_are_preserved(self):
        self.client.connect()
        plan = self.client.propose({"instruction": "continue hand-sign support"})["plan"]
        self.assertEqual((plan["persona"], plan["voice"], plan["speech_rate"], plan["signals"]),
                         ("kansai", "metan", "fast", ["CALL"]))


if __name__ == "__main__":
    unittest.main()
