"""Response disconnect regressions using fake streams; no socket or SDK."""
from email.message import Message
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from desk import DeskHandler


class FakeOutput:
    def __init__(self, failure=None, fail_at=None):
        self.failure = failure
        self.fail_at = fail_at
        self.writes = []

    def write(self, data):
        self.writes.append(data)
        if len(self.writes) == self.fail_at:
            raise self.failure
        return len(data)


class DeskDisconnectTests(unittest.TestCase):
    def handler(self, method="GET", *, failure=None, fail_at=None):
        # Bypass BaseHTTPRequestHandler.__init__, which would read a real socket.
        handler = DeskHandler.__new__(DeskHandler)
        handler.command = method
        handler.path = "/api/action" if method == "POST" else "/api/state"
        handler.request_version = "HTTP/1.1"
        handler.requestline = f"{method} {handler.path} HTTP/1.1"
        handler.close_connection = False
        handler.client_address = ("127.0.0.1", 12345)
        handler.headers = Message()
        handler.headers["Host"] = "127.0.0.1:8765"
        handler.connection = SimpleNamespace(settimeout=Mock())
        handler.wfile = FakeOutput(failure, fail_at)
        runtime = SimpleNamespace(snapshot=Mock(return_value={"session_id": "current"}),
                                  action=Mock(return_value={"session_id": "new"}),
                                  view_heartbeat=Mock())
        handler.server = SimpleNamespace(runtime=runtime, token="test-token",
                                        allowed_hosts={"127.0.0.1:8765"})
        return handler

    def test_get_disconnect_during_headers_or_body_never_sends_a_second_response(self):
        for error_type in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            for fail_at in (1, 2):
                with self.subTest(error=error_type.__name__, write=fail_at):
                    handler = self.handler(failure=error_type(10053, "client disconnected"), fail_at=fail_at)
                    with patch.object(handler, "send_response", wraps=handler.send_response) as response:
                        handler.do_GET()
                    response.assert_called_once_with(200)
                    self.assertEqual(len(handler.wfile.writes), fail_at)
                    self.assertTrue(handler.close_connection)
                    handler.server.runtime.snapshot.assert_called_once_with()
                    handler.server.runtime.view_heartbeat.assert_called_once_with()

    def test_post_disconnect_finishes_after_one_action_and_one_response(self):
        payload = {"action": "task_accept", "session_id": "current", "plan_id": "plan"}
        body = json.dumps(payload).encode()
        for fail_at in (1, 2):
            with self.subTest(write=fail_at):
                handler = self.handler("POST", failure=ConnectionAbortedError(10053, "client disconnected"), fail_at=fail_at)
                handler.headers["X-Desk-Token"] = "test-token"
                handler.headers["Content-Type"] = "application/json"
                handler.headers["Content-Length"] = str(len(body))
                handler.rfile = io.BytesIO(body)
                with patch.object(handler, "send_response", wraps=handler.send_response) as response:
                    handler.do_POST()
                response.assert_called_once_with(200)
                handler.server.runtime.action.assert_called_once_with(payload)
                handler.connection.settimeout.assert_called_once_with(3)
                self.assertEqual(len(handler.wfile.writes), fail_at)
                self.assertTrue(handler.close_connection)

    def test_successful_reply_keeps_headers_body_and_connection_behavior(self):
        handler = self.handler()
        handler._reply(200, b"ok")
        self.assertEqual(len(handler.wfile.writes), 2)
        headers, body = handler.wfile.writes
        self.assertTrue(headers.startswith(b"HTTP/1.0 200 OK\r\n"))
        self.assertIn(b"Content-Length: 2\r\n", headers)
        self.assertIn(b"Cache-Control: no-store\r\n", headers)
        self.assertIn(b"X-Frame-Options: DENY\r\n", headers)
        self.assertEqual(body, b"ok")
        self.assertFalse(handler.close_connection)

    def test_application_oserror_still_returns_the_existing_503_response(self):
        handler = self.handler()
        handler.server.runtime.snapshot.side_effect = OSError("runtime unavailable")
        with patch.object(handler, "send_response", wraps=handler.send_response) as response, \
                patch.object(handler, "log_message"):
            handler.do_GET()
        response.assert_called_once_with(503)
        self.assertEqual(json.loads(handler.wfile.writes[1]), {"error": "runtime unavailable"})


if __name__ == "__main__":
    unittest.main()
