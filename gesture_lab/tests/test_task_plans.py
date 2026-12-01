"""Task proposals cannot create observations or replace human confirmation."""
import tempfile
import time
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from task_plans import TaskPlans, validate_plan
from test_desk_runtime import FakeBridge, FakeCamera, fast_session


def definition(**extra):
    return {"session_id": "session-1", "task": "handsign_support", "persona": "kansai",
            "signals": ["CALL"], "instruction": "港湾の合図支援を関西弁で始めて", **extra}


class TaskSchemaTests(unittest.TestCase):
    def test_only_closed_workflow_and_pose_subset_are_valid(self):
        self.assertEqual(validate_plan(**definition())["signals"], ["CALL"])
        for key, values in (("task", ("transport", "hazard_prediction", "low_level", "motion_file", [])),
                            ("signals", ([], ["HOLD"], ["CALL", "CALL"], "CALL", [23])),
                            ("persona", ("admin", [], None)),
                            ("voice", ("unlisted", [], None)),
                            ("speech_rate", (1.2, "unbounded", None)),
                            ("instruction", ("", "x" * 1001, "x\x00", None))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_plan(**definition(**{key: value}))
        with self.assertRaises(TypeError):
            validate_plan(**definition(command="release"))

    def test_retry_does_not_renew_deadline_and_reads_do_not_mutate(self):
        book = TaskPlans()
        first, created = book.propose(now=10, **definition())
        self.assertTrue(created)
        retry, created = book.propose(now=20, **definition())
        self.assertFalse(created)
        self.assertEqual(first, retry)
        expired = book.snapshot(130)
        self.assertEqual(expired["status"], "expired")
        self.assertEqual(book.current["status"], "pending")
        self.assertEqual(book.propose(now=131, **definition())[0]["status"], "expired")
        with self.assertRaises(ValueError):
            book.decide(True, first["plan_id"], "session-1", now=131, applied_session_id="new")

    def test_pending_plan_cannot_be_silently_replaced_and_results_are_copies(self):
        book = TaskPlans()
        first, _ = book.propose(now=1, **definition())
        first["signals"].append("HOLD")
        self.assertEqual(book.snapshot(2)["signals"], ["CALL"])
        with self.assertRaises(ValueError):
            book.propose(now=2, **definition(persona="gentle"))
        book.decide(False, first["plan_id"], "session-1", now=3)
        self.assertEqual(book.propose(now=4, **definition())[0]["status"], "rejected")


class TaskRuntimeTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch("desk_runtime.BridgeClient", FakeBridge).start()
        patch("desk_runtime.Session", fast_session).start()
        self.cameras = []
        def factory():
            camera = FakeCamera()
            self.cameras.append(camera)
            return camera
        self.runtime = DeskRuntime(run_dir=self.temp.name, camera_factory=factory)
        self.addCleanup(self.runtime.close)
        self.adapter = DimosAdapter(self.runtime)

    def args(self, **kwargs):
        return definition(session_id=self.runtime.snapshot()["session_id"], **kwargs)

    def act(self, action, **fields):
        return self.runtime.action({"action": action, "session_id": self.runtime.snapshot()["session_id"], **fields})

    def wait(self, check, timeout=2):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state = self.runtime.snapshot()
            if check(state):
                return state
            time.sleep(.01)
        self.fail("Unexpected state: " + self.runtime.snapshot()["phase"])

    def test_agent_proposal_is_visible_but_cannot_start_or_accept(self):
        args = self.args()
        first = self.adapter.call_tool("propose_port_task", args)
        plan = first["task_plan"]
        self.assertEqual(plan["source"], "agent")
        self.assertTrue(first["requires_human_approval"])
        self.assertFalse(first["robot_commands_sent"])
        self.assertEqual(self.adapter.call_tool("propose_port_task", args), first)
        state = self.adapter.call_tool("get_handsign_state", {})
        self.assertEqual(state["task_plan"]["plan_id"], plan["plan_id"])
        self.assertFalse(state["agent_can_accept_task"])
        self.assertIsNone(self.runtime._view_at)
        self.assertEqual(len(FakeBridge.instances), 1)
        self.assertEqual(FakeBridge.instances[0].requests, [])
        self.assertEqual(self.cameras, [])
        for name in ("task_accept", "task_reject", "camera_start", "confirm", "result_review"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.adapter.call_tool(name, {"plan_id": plan["plan_id"]})
        for action, fields in (("demo", {"label": "CALL"}), ("camera_start", {}), ("restart", {})):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.act(action, **fields)

    def test_human_accept_applies_personality_and_pose_filter_without_starting_input(self):
        old = self.runtime.snapshot()["session_id"]
        plan = self.adapter.call_tool("propose_port_task", self.args())["task_plan"]
        accepted = self.act("task_accept", plan_id=plan["plan_id"])
        self.assertNotEqual(accepted["session_id"], old)
        self.assertEqual(accepted["persona"], "kansai")
        self.assertEqual(accepted["task_settings"]["signals"], ["CALL"])
        self.assertEqual(accepted["task_plan"]["status"], "accepted")
        self.assertEqual(accepted["desk"]["input_source"], "idle")
        self.assertTrue(FakeBridge.instances[0].closed)
        self.assertEqual(FakeBridge.instances[1].requests, [])
        self.assertEqual(self.cameras, [])
        with self.assertRaises(ValueError):
            self.act("task_accept", plan_id=plan["plan_id"])
        self.act("demo", label="DONE")
        time.sleep(.12)
        self.assertEqual(FakeBridge.instances[1].requests, [])
        self.assertEqual(self.runtime.snapshot()["desk"]["filtered_signal"], "DONE")
        self.act("demo", label="CALL")
        pending = self.wait(lambda state: state["can_confirm"])
        self.assertFalse(pending["proposal"]["human_confirmed"])
        self.assertEqual([r["operation"] for r in FakeBridge.instances[1].requests], ["play_audio"])

    def test_manual_proposal_reject_and_retry_do_not_rebuild_worker(self):
        result = self.act("task_propose_manual", persona="gentle", signals=["DONE"])
        plan = result["task_plan"]
        self.assertEqual(plan["source"], "manual")
        self.assertEqual(self.runtime.persona, "standard")
        with self.assertRaises(ValueError):
            self.act("task_propose_manual", persona="standard", signals=["CALL"])
        self.assertFalse(self.runtime.snapshot()["stopped"])
        rejected = self.act("task_reject", plan_id=plan["plan_id"])
        self.assertEqual(rejected["task_plan"]["status"], "rejected")
        self.assertEqual(len(FakeBridge.instances), 1)
        self.assertEqual(FakeBridge.instances[0].requests, [])

    def test_voice_and_speed_are_independent_of_personality_and_persist_on_accept(self):
        result = self.adapter.call_tool("propose_port_task", self.args(
            persona="gentle", voice="metan", speech_rate="slow"))
        plan = result["task_plan"]
        self.assertEqual((plan["persona"], plan["voice"], plan["speech_rate"]), ("gentle", "metan", "slow"))
        accepted = self.act("task_accept", plan_id=plan["plan_id"])
        self.assertEqual((accepted["persona"], accepted["voice"], accepted["speech_rate"]), ("gentle", "metan", "slow"))
        self.act("demo", label="CALL")
        self.wait(lambda state: state["can_confirm"])
        self.assertEqual(FakeBridge.instances[1].requests[0]["payload"]["clip"], "pose_gentle_call_echo_metan_slow")

    def test_restart_preserves_voice_unless_human_changes_it(self):
        changed = self.act("restart", persona="kansai", voice="zundamon", speech_rate="fast")
        self.assertEqual((changed["persona"], changed["voice"], changed["speech_rate"]), ("kansai", "zundamon", "fast"))
        unchanged = self.act("restart", persona="standard")
        self.assertEqual((unchanged["voice"], unchanged["speech_rate"]), ("zundamon", "fast"))

    def test_old_session_expired_plan_and_extra_execution_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            self.adapter.call_tool("propose_port_task", self.args() | {"session_id": "stale"})
        with self.assertRaises(ValueError):
            self.adapter.call_tool("propose_port_task", self.args() | {"execute": True})
        plan = self.runtime.propose_port_task(**self.args())
        self.runtime._task_plans.current["expires_at"] = time.monotonic() - 1
        self.assertEqual(self.runtime.snapshot()["task_plan"]["status"], "expired")
        with self.assertRaises(ValueError):
            self.act("task_accept", plan_id=plan["plan_id"])
        self.assertFalse(self.runtime.snapshot()["stopped"])
        self.assertEqual(len(FakeBridge.instances), 1)

    def test_active_observation_and_unreviewed_result_cannot_be_reconfigured(self):
        self.act("demo", label="CALL")
        pending = self.wait(lambda state: state["can_confirm"])
        with self.assertRaises(ValueError):
            self.runtime.propose_port_task(**self.args())
        self.act("confirm", proposal_id=pending["proposal_id"])
        self.wait(lambda state: state["requires_result_review"])
        self.act("camera_stop")
        self.assertEqual(self.runtime.snapshot()["desk"]["input_source"], "idle")
        with self.assertRaises(ValueError):
            self.runtime.propose_port_task(**self.args())


if __name__ == "__main__":
    unittest.main()
