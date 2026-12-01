"""Pinned official RPC contract tests; injected transport only, no DDS."""
import hashlib
import json
from pathlib import Path
import unittest

from custom_arm_action import (CustomArmActionClient, parse_action_inventory,
                               parse_action_state)

ROOT = Path(__file__).resolve().parents[2]


class CustomArmContractTests(unittest.TestCase):
    def test_exact_named_action_and_stop_parameters(self):
        calls = []
        client = CustomArmActionClient(lambda api, parameter: (calls.append((api, parameter)) or (0, "")),
                                      allowed_names=["trained_巻上げ"])
        self.assertEqual(client.ExecuteCustomAction("trained_巻上げ"), 0)
        self.assertEqual(calls, [(7108, '{"action_name":"trained_巻上げ"}')])
        self.assertEqual(client.StopCustomAction(), 0)
        self.assertEqual(calls[-1], (7113, ""))

    def test_default_denies_without_transport_and_exact_names_required(self):
        calls = []
        client = CustomArmActionClient(lambda *args: calls.append(args))
        for name in ("Left_to_right", "", "a\n", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                client.ExecuteCustomAction(name)
        self.assertEqual(calls, [])
        with self.assertRaises(TypeError):
            CustomArmActionClient(lambda *a: None, allowed_names="one-name")

    def test_inventory_does_not_authorize_and_failures_preserved(self):
        calls = []
        def rpc(api, parameter):
            calls.append((api, parameter))
            return 0, '[[],[{"name":"trained","time":3.4}]]'
        client = CustomArmActionClient(rpc)
        code, inventory = client.GetActionList()
        self.assertEqual(code, 0)
        self.assertEqual(calls, [(7107, "")])
        self.assertEqual(inventory.custom_by_name["trained"].duration_seconds, 3.4)
        with self.assertRaises(ValueError):
            client.ExecuteCustomAction("trained")
        failed = CustomArmActionClient(lambda *a: (3104, None), allowed_names=["trained"])
        self.assertEqual(failed.GetActionList(), (3104, None))
        self.assertEqual(failed.ExecuteCustomAction("trained"), 3104)
        self.assertEqual(failed.StopCustomAction(), 3104)

    def test_adapter_registers_local_ids_only(self):
        class Existing:
            def __init__(self):
                self.registrations, self.calls = [], []
            def _RegistApi(self, api, priority):
                self.registrations.append((api, priority))
            def _Call(self, api, parameter):
                self.calls.append((api, parameter))
                return 0, ""
            def Init(self):
                raise AssertionError("must not initialize DDS")
        existing = Existing()
        CustomArmActionClient.from_sdk(existing)
        self.assertEqual(existing.registrations, [(7107, 0), (7108, 0), (7113, 0)])
        self.assertEqual(existing.calls, [])

    def test_real_saved_inventory_parses_without_semantic_inference(self):
        path = ROOT / "notes/g1_connection/read_only_address/result.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        arm = next(s for s in data["services"] if s["service"] == "arm")
        inventory = parse_action_inventory(arm["GetActionList"][1])
        self.assertEqual(len(inventory.custom_actions), 12)
        self.assertEqual(inventory.custom_by_name["Left_to_right"].duration_seconds, 14.8)
        self.assertFalse(data["motion_commands_sent"])

    def test_bad_inventory_and_state_rejected(self):
        for bad in ([[]], [[], [{"name": "a", "time": float("nan")}]],
                    [[], [{"name": "a", "time": True}]],
                    [[], [{"name": "a", "time": 1}, {"name": "a", "time": 2}]],
                    '[[ ],[{"name":"a","time":Infinity}]]'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_action_inventory(bad)
        state = parse_action_state('{"id":100,"name":"trained","holding":false}')
        self.assertTrue(state.is_custom("trained"))
        self.assertFalse(state.is_custom("other"))
        self.assertFalse(hasattr(state, "physical_completed"))
        for bad in ({"id": True, "name": "a", "holding": False},
                    {"id": 100, "name": "a", "holding": 0}):
            with self.assertRaises(ValueError):
                parse_action_state(bad)

    def test_transport_contract_errors_are_not_success(self):
        client = CustomArmActionClient(lambda *a: (True, ""))
        with self.assertRaises(ValueError):
            client.StopCustomAction()
        def broken(*a):
            raise TimeoutError("stub timeout")
        with self.assertRaises(TimeoutError):
            CustomArmActionClient(broken).StopCustomAction()

    def test_pinned_official_sources_match_hashes(self):
        directory = ROOT / "notes/custom_arm_api/reference"
        manifest = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
        for row in manifest["files"]:
            with self.subTest(file=row["file"]):
                blob = (directory / row["file"]).read_bytes()
                self.assertEqual(len(blob), row["bytes"])
                self.assertEqual(hashlib.sha256(blob).hexdigest(), row["sha256"])
                self.assertIn("unitreerobotics/", row["url"])


if __name__ == "__main__":
    unittest.main()
