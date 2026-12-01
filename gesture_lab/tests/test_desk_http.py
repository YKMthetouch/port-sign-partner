"""Loopback HTTP boundary tests; no SDK, camera or robot is created."""
from http.client import HTTPConnection
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import desk


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def snapshot(self):
        return {"session_id": "current", "phase": "idle", "physical_motion_completed": False}

    def action(self, payload):
        if payload.get("session_id") != "current":
            raise ValueError("stale session")
        self.calls.append(payload)
        return self.snapshot()

    def frame(self):
        return None


class DeskHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "web").mkdir()
        (root / "web/index.html").write_text('<meta name="desk-token" content="__DESK_TOKEN__">', encoding="utf-8")
        self.patch = patch.object(desk, "ROOT", root)
        self.patch.start()
        self.runtime = FakeRuntime()
        self.server = desk.DeskServer(self.runtime, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())
        self.patch.stop()
        self.temp.cleanup()

    def request(self, method="GET", path="/api/state", body=None, headers=None):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            client.request(method, path, body=body, headers=headers or {})
            response = client.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            client.close()

    def auth(self, **extra):
        return {"X-Desk-Token": self.server.token, "Content-Type": "application/json", **extra}

    def test_page_injects_token_and_blocks_embedding_and_caching(self):
        status, headers, body = self.request(path="/")
        self.assertEqual(status, 200)
        self.assertIn(self.server.token.encode(), body)
        self.assertNotIn(b"__DESK_TOKEN__", body)
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_action_requires_local_token_and_origin(self):
        body = json.dumps({"action": "confirm", "session_id": "current"})
        self.assertEqual(self.request("POST", "/api/action", body, {"Content-Type": "application/json"})[0], 403)
        self.assertEqual(self.request("POST", "/api/action", body, self.auth(Origin="https://example.invalid"))[0], 403)
        self.assertEqual(self.request("POST", "/api/action", body, self.auth(Host="attacker.invalid"))[0], 403)
        self.assertEqual(self.runtime.calls, [])
        self.assertEqual(self.request("POST", "/api/action", body, self.auth())[0], 200)
        self.assertEqual(len(self.runtime.calls), 1)

    def test_stale_session_is_rejected_without_action(self):
        body = json.dumps({"action": "confirm", "session_id": "old"})
        self.assertEqual(self.request("POST", "/api/action", body, self.auth())[0], 409)
        self.assertEqual(self.runtime.calls, [])

    def test_malformed_oversize_or_non_json_requests_do_not_reach_runtime(self):
        for body in ("[]", "{broken", '{"session_id":"current","value":NaN}'):
            self.assertEqual(self.request("POST", "/api/action", body, self.auth())[0], 409)
        self.assertEqual(self.request("POST", "/api/action", "x" * (desk.MAX_BODY + 1), self.auth())[0], 413)
        headers = self.auth()
        headers["Content-Type"] = "text/plain"
        self.assertEqual(self.request("POST", "/api/action", "{}", headers)[0], 415)
        self.assertEqual(self.runtime.calls, [])

    def test_only_fixed_assets_are_exposed(self):
        for path in ("/../session.py", "/audio/../../session.py", "/audio/not_allowed.wav", "/api/unknown"):
            self.assertEqual(self.request(path=path)[0], 404)
        self.assertEqual(self.request(path="/api/frame.jpg")[0], 204)
        status, _, data = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["session_id"], "current")

    def test_camera_guidance_is_an_allowlisted_local_asset_without_runtime_actions(self):
        folder = Path(self.temp.name) / "assets/camera_guidance"
        folder.mkdir(parents=True)
        for clip in desk.CAMERA_GUIDANCE_CLIPS:
            (folder / (clip + ".wav")).write_bytes(b"RIFF-local-pc-guidance")
            status, headers, body = self.request(path="/camera-guidance/" + clip + ".wav")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "audio/wav")
            self.assertEqual(body, b"RIFF-local-pc-guidance")
        for path in ("/camera-guidance/unknown.wav", "/camera-guidance/../camera_ready.wav",
                     "/camera-guidance/../../session.py", "/command-audio/camera_ready.wav"):
            self.assertEqual(self.request(path=path)[0], 404)
        self.assertEqual(self.runtime.calls, [])

    def test_cross_site_state_request_is_rejected(self):
        status, _, _ = self.request(headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()
