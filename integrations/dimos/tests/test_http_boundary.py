"""Real local HTTP checks for the redirect boundary; no external requests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from g1_dimos_observer.connection import EXPECTED_TOOLS
from g1_dimos_observer.http_boundary import configure_loopback_session
from verify_client import verify_connection
import requests


class RedirectBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.redirect_status = None
        case = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                case.calls.append((self.path, body["method"]))
                if case.redirect_status:
                    self.send_response(case.redirect_status)
                    self.send_header("Location", "/redirect-target/private-capability")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if body["method"] == "tools/list":
                    result = {"tools": [{"name": name} for name in sorted(EXPECTED_TOOLS)]}
                elif body["method"] == "tools/call":
                    result = {"content": [{"type": "text", "text": "{}"}], "isError": False}
                else:
                    result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
                data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                case.calls.append((self.path, "GET"))
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/mcp/" + "privateCapability" * 3

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.assertFalse(self.thread.is_alive())

    def test_guarded_session_stops_all_redirects_before_a_second_request(self):
        with requests.Session() as session:
            configure_loopback_session(session)
            self.assertFalse(session.trust_env)
            for status in (301, 302, 303, 307, 308):
                self.redirect_status = status
                self.calls.clear()
                with self.assertRaisesRegex(RuntimeError, "redirects are not allowed") as caught:
                    session.post(self.url, json={"method": "initialize"}, timeout=2)
                self.assertNotIn("privateCapability", str(caught.exception))
                self.assertEqual(self.calls, [(self.url.split(f":{self.server.server_port}")[1], "initialize")])

    def test_reference_probe_rejects_redirect_without_global_requests_changes(self):
        original_post = requests.post
        self.redirect_status = 307
        with self.assertRaisesRegex(RuntimeError, "redirects are not allowed"):
            verify_connection({"mcp_server_url": self.url})
        self.assertIs(requests.post, original_post)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(any("redirect-target" in path for path, _ in self.calls))

    def test_reference_probe_keeps_wire_contract_and_ignores_environment_proxies(self):
        # A closed local proxy port makes an inherited proxy observable without
        # contacting any external host, including when this test fails.
        with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1",
                                     "NO_PROXY": "", "no_proxy": ""}):
            source = verify_connection({"mcp_server_url": self.url})
        self.assertEqual(source["file"], "mcp_adapter.py")
        self.assertEqual([method for _, method in self.calls],
                         ["initialize", "tools/list", "tools/call", "tools/call"])
        self.assertTrue(all(path.startswith("/mcp/") for path, _ in self.calls))


if __name__ == "__main__":
    unittest.main()
