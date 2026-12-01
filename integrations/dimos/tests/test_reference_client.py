from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from g1_dimos_observer.connection import EXPECTED_TOOLS, REFERENCE_COMMIT, load_connection
from reference_client import load_reference_adapter


class ConnectionTests(unittest.TestCase):
    def read(self, url, tools=None, commit=REFERENCE_COMMIT):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "connection.json"
            path.write_text(json.dumps({"mcp_server_url": url,
                "tool_names": sorted(EXPECTED_TOOLS) if tools is None else tools,
                "dimos_reference_commit": commit}), encoding="utf-8")
            return load_connection(path)

    def test_valid_loopback_url(self):
        url = "http://127.0.0.1:8767/mcp/" + "x" * 43
        self.assertEqual(self.read(url)["mcp_server_url"], url)

    def test_nonlocal_and_unprotected_urls_fail_without_exposing_token(self):
        secret = "secret" * 8
        for url in (f"http://192.168.123.161:80/mcp/{secret}",
                    f"http://127.0.0.1:80/mcp/{secret}?token={secret}",
                    "http://127.0.0.1:8767/api/action"):
            with self.subTest(url_kind=url.split(":")[0]):
                with self.assertRaises(ValueError) as caught:
                    self.read(url)
                self.assertNotIn(secret, str(caught.exception))

    def test_additional_or_missing_tools_are_rejected(self):
        for tools in (["confirm"], [*EXPECTED_TOOLS, "confirm"],
                      [name for name in EXPECTED_TOOLS if name != "propose_port_task"],
                      [*EXPECTED_TOOLS, "propose_port_task"]):
            with self.assertRaises(ValueError):
                self.read("http://127.0.0.1:8767/mcp/" + "x" * 43, tools)

    def test_original_url_controls_and_whitespace_are_rejected_without_secret(self):
        secret = "privateCapabilitySentinel0123456789"
        url = "http://127.0.0.1:8767/mcp/" + secret
        variants = [char + url for char in (" ", "\x00", "\n", "\t")]
        variants += [url[:35] + char + url[35:] for char in ("\n", "\r", "\t", "\x1f", "\x7f", "\u00a0")]
        variants += [url + " "]
        for value in variants:
            with self.assertRaises(ValueError) as caught:
                self.read(value)
            self.assertNotIn(secret[:10], str(caught.exception))

    def test_version_mismatch_is_rejected_without_echoing_private_connection(self):
        with self.assertRaises(ValueError) as caught:
            self.read("http://127.0.0.1:8767/mcp/" + "private" * 6, commit="other-version")
        self.assertNotIn("private", str(caught.exception))

    def test_four_tools_include_proposal_but_not_human_acceptance(self):
        self.assertEqual(EXPECTED_TOOLS, {"get_handsign_state", "get_handsign_events", "cancel_pending_handsign", "propose_port_task"})


class PinnedAdapterTests(unittest.TestCase):
    def test_original_adapter_uses_json_post_without_session_or_sse(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append({"body": body, "accept": self.headers.get("Accept"),
                              "mcp_session": self.headers.get("Mcp-Session-Id")})
                if body["method"] == "initialize":
                    result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                              "serverInfo": {"name": "local-test", "version": "1"}}
                elif body["method"] == "tools/list":
                    result = {"tools": [{"name": name, "description": name,
                              "inputSchema": {"type": "object", "properties": {}}}
                             for name in sorted(EXPECTED_TOOLS)]}
                else:
                    result = {"content": [{"type": "text", "text": "{}"}], "isError": False}
                data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
        try:
            os.environ.update(NO_PROXY="*", no_proxy="*")
            cls, _ = load_reference_adapter()
            adapter = cls(f"http://127.0.0.1:{server.server_port}/mcp/test", timeout=2)
            self.assertIn("result", adapter.initialize())
            self.assertEqual({t["name"] for t in adapter.list_tools()}, EXPECTED_TOOLS)
            self.assertFalse(adapter.call_tool("get_handsign_state")["isError"])
            self.assertEqual([c["body"]["method"] for c in calls],
                             ["initialize", "tools/list", "tools/call"])
            self.assertNotIn("params", calls[0]["body"])
            self.assertTrue(all(c["mcp_session"] is None for c in calls))
            self.assertTrue(all(c["accept"] == "*/*" for c in calls))
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
