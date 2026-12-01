"""Custom RPC bridge with the installed SDK and a blocked-network memory stub."""
from pathlib import Path
import time
import unittest

from bridge_client import BridgeClient
from robot_bridge import validate_request

ROOT = Path(__file__).resolve().parents[2]
SDK_PYTHON = ROOT / "humanoid_hackathon_env/.pixi/envs/default/python.exe"


def request(number, operation, payload=None, **changes):
    value = dict(version=1, session_id="custom-test", proposal_id="proposal-test",
                 request_id=f"custom-{number}", operation=operation, payload=payload or {},
                 expires_at=time.monotonic() + 5)
    value.update(changes)
    return value


class CustomBridgeSchemaTests(unittest.TestCase):
    def test_only_named_rpc_payloads(self):
        for operation, payload in (("custom_execute", {"name": "a", "q": [0]}),
                                   ("custom_execute", {"name": "a\n"}),
                                   ("custom_stop", {"name": "a"}),
                                   ("custom_list", {"api_id": 7108}),
                                   ("rt/arm_sdk", {})):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                validate_request(request(1, operation, payload))


@unittest.skipUnless(SDK_PYTHON.is_file(), "SDK environment unavailable")
class CustomBridgeWorkerTests(unittest.TestCase):
    def setUp(self):
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()

    def client(self, fault="none"):
        client = BridgeClient(SDK_PYTHON, mock_fault=fault)
        self.clients.append(client)
        ready = client.start()
        self.assertEqual(ready["source"], "mock_sdk")
        self.assertFalse(ready["robot_connected"])
        return client

    def send(self, client, message):
        client.submit(message)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            results = client.poll()
            if results:
                self.assertEqual(len(results), 1)
                result = results[0]
                self.assertFalse(result["api_called"])
                self.assertFalse(result["physical_motion_completed"])
                self.assertEqual(result["blocked_network_or_dds_attempts"], [])
                return result
            time.sleep(.005)
        self.fail("mock worker response timeout")

    def test_audio_only_process_rejects_every_arm_route(self):
        client = BridgeClient(SDK_PYTHON, audio_only=True)
        self.clients.append(client)
        ready = client.start()
        self.assertTrue(ready['audio_only'])
        self.assertFalse(ready['arm_operations_enabled'])
        for number,(operation,payload) in enumerate((
                ('gesture',{'name':'right hand up'}),('release',{}),('custom_list',{}),
                ('custom_execute',{'name':'fixture_move_left'}),('custom_stop',{}))):
            result = self.send(client,request(number,operation,payload))
            self.assertEqual(result['status'],'error')
            self.assertFalse(result['sdk_method_called'])
            self.assertIn('audio-only',result['message'])
        result = self.send(client,request(10,'play_audio',{'clip':'pose_standard_call_echo'}))
        self.assertEqual(result['status'],'ok')

    def test_inventory_required_exact_execute_and_stop_contract(self):
        client = self.client()
        missing = self.send(client, request(1, "custom_execute", {"name": "fixture_move_left"}))
        self.assertEqual(missing["status"], "error")
        self.assertFalse(missing["sdk_method_called"])
        inventory = self.send(client, request(2, "custom_list"))
        self.assertEqual(inventory["status"], "ok")
        self.assertEqual(inventory["inventory_source"], "explicit_fixture")
        self.assertFalse(inventory["motion_content_verified"])
        self.assertEqual(len(inventory["custom_actions"]), 7)
        self.assertEqual(inventory["request_details"]["api_id"], 7107)
        self.assertEqual(inventory["request_details"]["parameter_raw"], "")
        command = request(3, "custom_execute", {"name": "fixture_move_left"})
        execute = self.send(client, command)
        self.assertEqual(execute["status"], "ok")
        self.assertEqual(execute["request_details"]["api_id"], 7108)
        self.assertEqual(execute["request_details"]["parameter"], {"action_name": "fixture_move_left"})
        self.assertFalse(execute["motion_content_verified"])
        duplicate = self.send(client, command)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["reexecuted"])
        self.assertEqual(duplicate["request_details"], execute["request_details"])
        unknown = self.send(client, request(4, "custom_execute", {"name": "not_registered"}))
        self.assertFalse(unknown["sdk_method_called"])
        stop = self.send(client, request(5, "custom_stop"))
        self.assertEqual(stop["request_details"]["api_id"], 7113)
        self.assertEqual(stop["request_details"]["parameter_raw"], "")
        self.assertFalse(stop["emergency_stop_verified"])
        expired = self.send(client, request(6, "custom_execute", {"name": "fixture_move_left"},
                                            expires_at=time.monotonic() - 1))
        self.assertEqual(expired["status"], "expired")
        self.assertFalse(expired["sdk_method_called"])

    def test_error_codes_preserved_and_failed_list_does_not_authorize(self):
        for fault, code in (("timeout", 3104), ("send_error", 3102), ("arm_error", 3204)):
            with self.subTest(fault=fault):
                client = self.client(fault)
                listing = self.send(client, request(1, "custom_list"))
                self.assertEqual(listing["code"], code)
                self.assertEqual(listing["custom_actions"], [])
                execute = self.send(client, request(2, "custom_execute", {"name": "fixture_move_left"}))
                self.assertFalse(execute["sdk_method_called"])
                stopped = self.send(client, request(3, "custom_stop"))
                self.assertEqual(stopped["code"], code)


if __name__ == "__main__":
    unittest.main()
