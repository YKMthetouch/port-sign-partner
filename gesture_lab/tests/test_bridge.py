"""Real local worker/SDK mock tests. No live mode, camera, or DDS entities."""
import json
import hashlib
from pathlib import Path
import subprocess
import time
import unittest
import wave

from bridge_client import BridgeClient
from robot_bridge import validate_request


ROOT = Path(__file__).resolve().parents[2]
SDK_PYTHON = ROOT / "humanoid_hackathon_env/.pixi/envs/default/python.exe"
WORKER = ROOT / "gesture_lab/robot_bridge.py"


def request(n=1, operation="gesture", payload=None, **changes):
    value = {"version": 1, "session_id": "session-test", "proposal_id": "proposal-test",
             "request_id": f"request-{n}", "operation": operation,
             "payload": payload if payload is not None else {"name": "high wave"},
             "expires_at": time.monotonic() + 5}
    value.update(changes)
    return value


class BridgeSchemaTests(unittest.TestCase):
    def test_rejects_unreviewed_actions_and_invalid_payloads(self):
        for bad in (request(operation="walk"), request(payload={"name": "dance"}),
                    request(operation="play_audio", payload={"clip": "../test"}),
                    request(expires_at=float("nan")), request(version=True),
                    request(operation="release", payload={"surprise": 1})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad)

    def test_live_requires_explicit_interface_without_starting(self):
        with self.assertRaises(ValueError):
            BridgeClient(SDK_PYTHON, mode="live")


@unittest.skipUnless(SDK_PYTHON.is_file(), "local SDK Python environment unavailable")
class BridgeWorkerTests(unittest.TestCase):
    def setUp(self):
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()

    def client(self, fault="none"):
        client = BridgeClient(SDK_PYTHON, mock_fault=fault)
        self.clients.append(client)
        ready = client.start()
        self.assertEqual(ready["mode"], "mock")
        self.assertFalse(ready["robot_connected"])
        self.assertFalse(ready["service_verified"])
        self.assertEqual(ready["blocked_network_or_dds_attempts"], [])
        return client

    def send(self, client, value):
        before = time.monotonic()
        client.submit(value)
        self.assertLess(time.monotonic() - before, .2)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            results = client.poll()
            if results:
                self.assertEqual(len(results), 1)
                result = results[0]
                self.assertEqual(result["request_id"], value["request_id"])
                self.assertFalse(result["api_called"])
                self.assertFalse(result["physical_motion_completed"])
                self.assertEqual(result.get("blocked_network_or_dds_attempts", []), [])
                return result
            time.sleep(.005)
        self.fail("mock worker response timed out")

    def test_real_sdk_arm_tts_release_and_unique_tts_indices(self):
        client = self.client()
        for n, name, action in ((1, "high wave", 26), (2, "reject", 22), (3, "clap", 17)):
            result = self.send(client, request(n, payload={"name": name}))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["request_details"]["api_id"], 7106)
            self.assertEqual(result["request_details"]["parameter"], {"data": action})
        result = self.send(client, request(4, "release", {}))
        self.assertEqual(result["request_details"]["parameter"], {"data": 99})
        indices = []
        for n in (5, 6):
            result = self.send(client, request(n, "speak", {"text": "合図を確認します。"}))
            self.assertEqual(result["request_details"]["parameter"]["text"], "合図を確認します。")
            self.assertEqual(result["request_details"]["parameter"]["speaker_id"], 1)
            self.assertEqual(result["ack_scope"], "api_response")
            indices.append(result["tts_index"])
        self.assertEqual(indices, [2, 4])

    def test_pose_mvp_actions_use_reviewed_sdk_ids_and_release(self):
        client = self.client()
        for n, name, action in ((1, "right hand up", 23), (3, "hands up", 15)):
            result = self.send(client, request(n, payload={"name": name}))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["request_details"]["api_id"], 7106)
            self.assertEqual(result["request_details"]["parameter"], {"data": action})
            release = self.send(client, request(n + 1, "release", {}))
            self.assertEqual(release["request_details"]["parameter"], {"data": 99})

    def test_expiry_duplicate_and_session_correlation(self):
        client = self.client()
        expired = self.send(client, request(1, expires_at=time.monotonic() - 1))
        self.assertEqual(expired["status"], "expired")
        self.assertFalse(expired["sdk_method_called"])
        original = request(2)
        first = self.send(client, original)
        duplicate = self.send(client, original)
        self.assertEqual(first["request_details"], duplicate["request_details"])
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["reexecuted"])
        conflict = self.send(client, {**original, "payload": {"name": "reject"}})
        self.assertEqual(conflict["status"], "error")
        self.assertFalse(conflict["sdk_method_called"])
        other_session = self.send(client, request(3, session_id="other-session"))
        self.assertEqual(other_session["status"], "error")
        self.assertFalse(other_session["sdk_method_called"])

    def test_faults_preserve_sdk_error_codes(self):
        for fault, code in (("timeout", 3104), ("send_error", 3102), ("arm_error", 3204)):
            with self.subTest(fault=fault):
                result = self.send(self.client(fault), request())
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["code"], code)
        result = self.send(self.client("speech_error"), request(operation="speak", payload={"text": "Hello"}))
        self.assertEqual(result["code"], 3204)

    def test_japanese_wav_uses_pcm_and_acknowledges_api_only(self):
        manifest = ROOT / "gesture_lab/assets/audio/manifest.json"
        if not manifest.exists():
            self.skipTest("generated audio assets unavailable")
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        client = self.client()
        for n, clip in enumerate(sorted(data["clips"]), 1):
            result = self.send(client, request(n, "play_audio", {"clip": clip}))
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["request_details"]["api_id"], 1003)
            self.assertTrue(result["request_details"]["parameter"]["stream_id"].isdigit())
            self.assertNotEqual(result["request_details"]["parameter"]["stream_id"], f"request-{n}")
            self.assertGreater(result["request_details"]["binary_bytes"], 0)
            self.assertNotIn("binary", result["request_details"])
            with wave.open(str(manifest.parent / (clip + ".wav")), "rb") as stream:
                pcm = stream.readframes(stream.getnframes())
            self.assertEqual(result["audio_pcm_bytes"], len(pcm))
            self.assertEqual(result["audio_pcm_sha256"], hashlib.sha256(pcm).hexdigest())
            self.assertEqual(result["audio_chunk_count"], (len(pcm) + 95999) // 96000)
            self.assertEqual(len(result["audio_chunks"]), result["audio_chunk_count"])
            for i, chunk in enumerate(result["audio_chunks"]):
                expected = pcm[i * 96000:(i + 1) * 96000]
                self.assertEqual(chunk["offset_bytes"], i * 96000)
                self.assertEqual(chunk["pcm_bytes"], len(expected))
                self.assertEqual(chunk["pcm_sha256"], hashlib.sha256(expected).hexdigest())
                self.assertEqual(chunk["request_details"]["binary_sha256"], chunk["pcm_sha256"])
                self.assertEqual(chunk["request_details"]["binary_bytes"], len(expected))
                self.assertEqual(chunk["request_details"]["parameter"],
                                 {"app_name": result['audio_app_name'], "stream_id": result["audio_stream_id"]})
                self.assertEqual(chunk["code"], 0)
            self.assertTrue(result['audio_app_name'].startswith('gesture_lab_'))
            self.assertEqual(result['audio_session_reset']['code'],0)
            self.assertEqual(result['audio_session_reset']['request_details']['api_id'],1004)
            self.assertEqual(result['audio_session_reset']['request_details']['parameter'],{'app_name':result['audio_app_name']})
            self.assertAlmostEqual(result["audio_duration_seconds"], len(pcm) / 32000)
            self.assertFalse(result["audio_playback_completed"])
            self.assertEqual(result["ack_scope"], "api_response")

    def test_audio_app_names_are_unique_per_worker_and_stable_within_worker(self):
        first=self.client();second=self.client()
        a=self.send(first,request(1,'play_audio',{'clip':'call_confirmed'}))
        b=self.send(first,request(2,'play_audio',{'clip':'call_confirmed'}))
        c=self.send(second,request(1,'play_audio',{'clip':'call_confirmed'}))
        self.assertEqual(a['audio_app_name'],b['audio_app_name'])
        self.assertNotEqual(a['audio_app_name'],c['audio_app_name'])
        for response in (a,b,c):
            self.assertEqual(response['status'],'ok')
            self.assertRegex(response['audio_app_name'],r'^gesture_lab_[0-9a-f]{12}$')

    def test_close_is_bounded_and_threads_exit(self):
        client = self.client()
        client.submit(request())
        before = time.monotonic()
        client.close()
        self.assertLess(time.monotonic() - before, 3)
        self.assertFalse(client.snapshot()["ready"])
        self.assertFalse(client.snapshot()["alive"])
        self.assertTrue(all(not thread.is_alive() for thread in client._threads))
        with self.assertRaises(RuntimeError):
            client.submit(request(2))

    def test_worker_rejects_oversized_input_before_execution(self):
        oversized = b" " * 65537 + b"\n"
        process = subprocess.run([str(SDK_PYTHON), "-u", str(WORKER)], input=oversized,
                                 capture_output=True, timeout=8)
        packets = [json.loads(line) for line in process.stdout.decode("utf-8").splitlines()]
        self.assertEqual(packets[0]["type"], "ready")
        self.assertEqual(process.returncode, 2)
        self.assertEqual(packets[-1]["status"], "error")
        self.assertFalse(packets[-1]["sdk_method_called"])


if __name__ == "__main__":
    unittest.main()
