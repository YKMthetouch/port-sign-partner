"""HTTP boundary checks using only a loopback server and a fake tool adapter."""
from contextlib import redirect_stderr
from http.client import HTTPConnection, RemoteDisconnected
from email.message import Message
import io
import json
import threading
import time
import unittest
from unittest.mock import patch, Mock

from dimos_gateway import DimosGateway, DimosHandler, MAX_BODY, REJECT_DRAIN_SECONDS


NAMES = ("get_handsign_state", "get_handsign_events", "cancel_pending_handsign")


class FakeAdapter:
    def __init__(self):
        self.calls = []
        self.failure = None

    def tools(self):
        return [{"name": name, "description": "Test tool", "inputSchema": {
            "type": "object", "properties": {}, "additionalProperties": False,
        }} for name in NAMES]

    def call_tool(self, name, arguments):
        if name not in NAMES:
            raise ValueError("Unsupported hand-sign tool")
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be an object")
        if self.failure:
            raise self.failure
        self.calls.append((name, arguments))
        return {"session_id": "s1", "phase": "idle", "human_confirmation_required": True}


class DimosGatewayTests(unittest.TestCase):
    def setUp(self):
        self.adapter = FakeAdapter()
        self.server = DimosGateway(self.adapter, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": .01})
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def request(self, body=None, *, method="POST", path=None, headers=None):
        if isinstance(body, dict) or isinstance(body, list):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request(method, path if path is not None else self.server.path,
                               body=body, headers={"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            raw = response.read()
            # The capability is never returned in success/error responses.
            self.assertNotIn(self.server.capability.encode(), raw)
            self.assertNotIn(self.server.url.encode(), raw)
            return response.status, dict(response.getheaders()), json.loads(raw) if raw else None
        finally:
            connection.close()

    def rpc(self, method, params=None, identity=7, **kwargs):
        request = {"jsonrpc": "2.0", "id": identity, "method": method}
        if params is not None:
            request["params"] = params
        return self.request(request, **kwargs)

    def test_only_loopback_is_bound_and_legacy_initialize_needs_no_params(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        status, headers, payload = self.rpc("initialize", identity="pinned-client")
        self.assertEqual(status, 200)
        self.assertEqual(payload["id"], "pinned-client")
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", payload["result"]["capabilities"])
        self.assertIn("application/json", headers["Content-Type"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(self.adapter.calls, [])

    def test_tool_listing_exposes_exactly_the_three_limited_tools(self):
        status, _, payload = self.rpc("tools/list")
        self.assertEqual(status, 200)
        self.assertEqual([tool["name"] for tool in payload["result"]["tools"]], list(NAMES))
        self.assertEqual(self.adapter.calls, [])
        _, _, payload = self.rpc("tools/call", {"name": "get_handsign_state", "arguments": {}}, identity=31)
        self.assertEqual(payload["id"], 31)
        result = payload["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        self.assertEqual(self.adapter.calls, [("get_handsign_state", {})])

    def test_invalid_capability_host_origin_or_cross_site_never_calls_adapter(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "cancel_pending_handsign", "arguments": {}}}
        for path in ("/mcp", "/mcp/wrong", self.server.path + "?extra=1", "/"):
            with self.subTest(path_kind="invalid"):
                self.assertEqual(self.request(request, path=path)[0], 404)
        for headers in ({"Host": "outside.invalid"}, {"Origin": "https://outside.invalid"},
                        {"Origin": f"http://127.0.0.1:{self.server.server_port}"},
                        {"Sec-Fetch-Site": "cross-site"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request(request, headers=headers)[0], 403)
        self.assertEqual(self.adapter.calls, [])

    def test_non_post_methods_cannot_execute_tools(self):
        for method in ("GET", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"):
            with self.subTest(method=method):
                # Unsupported methods may use BaseHTTPRequestHandler's 501.
                connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
                try:
                    connection.request(method, self.server.path)
                    response = connection.getresponse()
                    body = response.read()
                    self.assertIn(response.status, (405, 501))
                    self.assertNotIn(self.server.capability.encode(), body)
                finally:
                    connection.close()
        self.assertEqual(self.adapter.calls, [])

    def test_malformed_nonfinite_batch_and_oversized_requests_are_rejected(self):
        for body in (b"{broken", b"\xff", b'{"jsonrpc":"2.0","id":NaN}',
                     b'{"jsonrpc":"2.0","id":Infinity}', b"[]", b"null"):
            with self.subTest(body=body):
                self.assertEqual(self.request(body)[0], 400)
        # Oversized or ambiguously framed bodies are deliberately not drained.
        # An HTTP rejection or a transport close are both rejection, never a
        # successful tool call. Small valid-length rejections must return HTTP.
        self.assert_rejected_or_closed(b"x" * (MAX_BODY + 1), 413)
        self.assertEqual(self.request(b"")[0], 413)
        self.assertEqual(self.request(b"{}", headers={"Content-Type": "text/plain"})[0], 415)
        self.assert_rejected_or_closed(b"{}", 400, headers={"Content-Length": "invalid"})
        self.assertEqual(self.adapter.calls, [])

    def assert_rejected_or_closed(self, body, status, **kwargs):
        try:
            self.assertEqual(self.request(body, **kwargs)[0], status)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, RemoteDisconnected):
            pass
        self.assertEqual(self.adapter.calls, [])

    def test_rejected_small_body_arriving_after_headers_gets_http_response(self):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            connection.putrequest("POST", self.server.path + "?wrong=1")
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", "2")
            connection.endheaders()
            time.sleep(.03)
            connection.send(b"{}")
            response = connection.getresponse()
            self.assertEqual(response.status, 404)
            self.assertNotIn(self.server.capability.encode(), response.read())
        finally:
            connection.close()
        self.assertEqual(self.adapter.calls, [])

    def test_rejected_body_that_never_arrives_has_bounded_wait(self):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        started = time.perf_counter()
        try:
            connection.putrequest("POST", "/unknown")
            connection.putheader("Content-Length", "1024")
            connection.endheaders()
            response = connection.getresponse()
            self.assertEqual(response.status, 404)
            response.read()
        finally:
            connection.close()
        self.assertLess(time.perf_counter() - started, 1.5)
        self.assertEqual(self.adapter.calls, [])

    def test_notifications_do_not_execute_a_tool_and_initialized_is_accepted(self):
        request = {"jsonrpc": "2.0", "method": "tools/call",
                   "params": {"name": "cancel_pending_handsign", "arguments": {}}}
        self.assertEqual(self.request(request)[0], 400)
        status, _, payload = self.request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual((status, payload), (202, None))
        self.assertEqual(self.adapter.calls, [])

    def test_unknown_method_and_invalid_rpc_fields_return_correlated_errors(self):
        status, _, payload = self.rpc("execute_action", identity="blocked")
        self.assertEqual((status, payload["id"], payload["error"]["code"]), (200, "blocked", -32601))
        for request in (
            {"jsonrpc": "1.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": True, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": [], "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 1, "method": []},
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": []},
        ):
            with self.subTest(request=request):
                self.assertEqual(self.request(request)[0], 400)
        for method, params in (("tools/list", {"cursor": "unknown"}),
                               ("tools/call", {}), ("tools/call", {"name": 4}),
                               ("tools/call", {"name": "get_handsign_state", "surprise": True})):
            with self.subTest(method=method, params=params):
                _, _, payload = self.rpc(method, params)
                self.assertEqual(payload["error"]["code"], -32602)
        self.assertEqual(self.adapter.calls, [])

    def test_forbidden_tools_and_bad_arguments_are_tool_errors(self):
        for name, arguments in (("confirm", {}), ("ExecuteAction", {"id": 23}),
                                ("get_handsign_state", [])):
            with self.subTest(name=name):
                status, _, payload = self.rpc("tools/call", {"name": name, "arguments": arguments})
                self.assertEqual(status, 200)
                self.assertTrue(payload["result"]["isError"])
        self.assertEqual(self.adapter.calls, [])

    def test_tool_error_is_not_misreported_as_success_and_unexpected_details_are_hidden(self):
        self.adapter.failure = ValueError("Current proposal changed")
        _, _, payload = self.rpc("tools/call", {"name": "cancel_pending_handsign"})
        self.assertTrue(payload["result"]["isError"])
        self.assertIn("Current proposal changed", payload["result"]["content"][0]["text"])
        self.adapter.failure = KeyError("private-diagnostic-marker")
        _, _, payload = self.rpc("tools/call", {"name": "get_handsign_state"})
        self.assertTrue(payload["result"]["isError"])
        self.assertNotIn("private-diagnostic-marker", json.dumps(payload))
        self.assertEqual(self.adapter.calls, [])

    def test_ping_and_requests_do_not_log_the_capability_url(self):
        log = io.StringIO()
        with redirect_stderr(log):
            _, _, result = self.rpc("ping", identity="check")
            self.request(b"{broken")
            self.request(b"{}", path=self.server.path + "?wrong=1")
        self.assertEqual(result["result"], {})
        self.assertNotIn(self.server.capability, log.getvalue())
        self.assertNotIn(self.server.url, log.getvalue())

    def test_invalid_protocol_version_type_is_rejected_without_closing_connection(self):
        for value in ([], {}, True, 12, None):
            with self.subTest(value=value):
                status, _, payload = self.rpc("initialize", {"protocolVersion": value})
                self.assertEqual(status, 200)
                self.assertEqual(payload["error"]["code"], -32602)
        self.assertEqual(self.adapter.calls, [])

    def test_invalid_url_target_returns_error_without_dispatch(self):
        status, _, _ = self.request(b"{}", path="//[", headers={
            "Host": f"127.0.0.1:{self.server.server_port}"})
        self.assertIn(status, (400, 404))
        self.assertEqual(self.adapter.calls, [])


class RejectionDrainBoundsTests(unittest.TestCase):
    def handler(self, lengths, *, transfer_encoding=None):
        handler = object.__new__(DimosHandler)
        handler.command = "POST"; handler.headers = Message()
        for value in lengths: handler.headers.add_header("Content-Length", value)
        if transfer_encoding: handler.headers.add_header("Transfer-Encoding", transfer_encoding)
        handler.connection = Mock(); handler.connection.gettimeout.return_value = None
        handler.rfile = Mock()
        return handler

    def test_oversized_invalid_ambiguous_and_chunked_bodies_are_never_read(self):
        cases = [([], None), (["-1"], None), (["invalid"], None), (["999999999999"], None),
                 ([str(MAX_BODY + 1)], None), (["2", "2"], None), (["2"], "chunked")]
        for lengths, encoding in cases:
            with self.subTest(lengths=lengths, encoding=encoding):
                handler = self.handler(lengths, transfer_encoding=encoding)
                self.assertEqual(handler._discard_rejected_body(), "skipped")
                handler.rfile.read1.assert_not_called()
                handler.connection.gettimeout.assert_not_called()

    def test_drip_feed_cannot_extend_the_absolute_deadline(self):
        handler = self.handler(["1000"]); now = [10.0]
        def one_byte(_):
            now[0] += .1
            return b"x"
        handler.rfile.read1.side_effect = one_byte
        with patch("dimos_gateway.perf_counter", side_effect=lambda: now[0]):
            self.assertEqual(handler._discard_rejected_body(), "deadline")
        self.assertEqual(handler.rfile.read1.call_count, 3)
        timeouts = [call.args[0] for call in handler.connection.settimeout.call_args_list]
        self.assertEqual(timeouts[-1], None)
        self.assertTrue(all(0 < value <= REJECT_DRAIN_SECONDS for value in timeouts[:-1]))
        self.assertGreater(timeouts[0], timeouts[1]); self.assertGreater(timeouts[1], timeouts[2])

    def test_bounded_body_consumption_does_not_consume_a_following_request(self):
        handler = self.handler(["2"]); handler.rfile = io.BytesIO(b"{}NEXT REQUEST")
        self.assertEqual(handler._discard_rejected_body(), "drained")
        self.assertEqual(handler.rfile.read(), b"NEXT REQUEST")


if __name__ == "__main__":
    unittest.main()
