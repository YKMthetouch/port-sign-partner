"""Direct-mode desk cancellation ordering with in-memory camera and bridge."""
import tempfile
import time
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from test_desk_runtime import FakeBridge, FakeCamera, fast_session


class HandsignRuntimeGuardTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for target, value in (("desk_runtime.BridgeClient", FakeBridge),
                              ("desk_runtime.Session", fast_session)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.runtime = DeskRuntime(run_dir=self.temp.name, confirmation_mode="handsign",
                                   camera_factory=FakeCamera, view_timeout=.5)
        self.addCleanup(self.runtime.close)
        # Drive the actual desk step synchronously, without wall-clock races.
        self.runtime._quit.set()
        self.runtime._thread.join(timeout=1)
        self.assertFalse(self.runtime._thread.is_alive())
        self.adapter = DimosAdapter(self.runtime)

    def act(self, action, **fields):
        return self.runtime.action({"action": action, "session_id": self.runtime.snapshot()["session_id"], **fields})

    def ready_start_ack(self):
        self.runtime.view_heartbeat()
        self.act("camera_start")
        camera = self.runtime._camera
        camera.push("UNKNOWN")
        self.runtime._step()
        camera.push("CALL")
        self.runtime._step()
        self.assertEqual(self.runtime.snapshot()["phase"], "reply_pending")
        bridge = FakeBridge.instances[-1]
        self.assertEqual([r["operation"] for r in bridge.requests], ["play_audio", "play_audio"])
        self.assertEqual(len(bridge.responses), 1)  # Start ACK is already waiting.
        return camera, bridge

    def test_expired_viewer_cancels_before_ready_start_ack_and_agent_read_cannot_keep_alive(self):
        camera, bridge = self.ready_start_ack()
        self.runtime._view_at = time.monotonic() - 2
        old_heartbeat = self.runtime._view_at
        public = self.adapter.call_tool("get_handsign_state", {})
        self.assertEqual(public["confirmation_authority"], "observed_handsign")
        self.assertEqual(self.runtime._view_at, old_heartbeat)
        self.runtime._step()
        self.runtime._step()
        state = self.runtime.snapshot()
        self.assertEqual(state["phase"], "cancelled")
        self.assertEqual(state["desk"]["input_source"], "idle")
        self.assertFalse(state["desk"]["viewer_connected"])
        self.assertTrue(camera.stopped)
        self.assertEqual(len(bridge.requests), 2)
        self.assertFalse(any(r["operation"] == "gesture" for r in bridge.requests))
        events = self.adapter.call_tool("get_handsign_events", {"limit": 100})["events"]
        self.assertTrue(any(e["kind"] == "workflow_cancelled" and e.get("reason") == "ui_disconnected"
                            for e in events))

    def test_stale_camera_cancels_before_ready_start_ack(self):
        camera, bridge = self.ready_start_ack()
        camera.push("CALL", age=1)
        self.runtime._step()
        self.runtime._step()
        self.assertEqual(self.runtime.snapshot()["phase"], "cancelled")
        self.assertTrue(camera.stopped)
        self.assertEqual(len(bridge.requests), 2)
        self.assertFalse(any(r["operation"] == "gesture" for r in bridge.requests))

    def test_task_accept_is_idle_and_fresh_neutral_required_while_old_session_cannot_act(self):
        old = self.runtime.snapshot()["session_id"]
        plan = self.runtime.propose_port_task(session_id=old, signals=["CALL"], instruction="mirror one pose")
        with self.assertRaises(ValueError):
            self.act("camera_start")
        state = self.act("task_accept", plan_id=plan["plan_id"])
        self.assertNotEqual(state["session_id"], old)
        self.assertEqual(state["confirmation_mode"], "handsign")
        self.assertEqual(state["desk"]["input_source"], "idle")
        self.assertTrue(state["needs_neutral"])
        self.assertIsNone(self.runtime._camera)
        with self.assertRaises(ValueError):
            self.runtime.action({"action": "demo", "session_id": old, "label": "CALL"})
        with self.assertRaises(ValueError):
            self.act("task_accept", plan_id=plan["plan_id"])
        self.assertTrue(all(not bridge.requests for bridge in FakeBridge.instances))


if __name__ == "__main__":
    unittest.main()
