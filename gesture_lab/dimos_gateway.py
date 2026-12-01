"""Loopback JSON-RPC/HTTP tools compatible with the pinned dimOS MCP client.

This intentionally small, stateless endpoint implements initialize, ping,
tools/list and tools/call. It is not a complete Streamable HTTP/SSE MCP server.
The URL contains a capability token because the reviewed dimOS client cannot
set authentication headers. Never print the private URL or put it in the UI.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
from time import perf_counter
from urllib.parse import urlsplit

DIMOS_COMMIT = "952431b5f0021a9e26906f5b385a9ddba1779504"
MAX_BODY = 32 * 1024
REJECT_DRAIN_SECONDS = .25
PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}


class DimosGateway(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, adapter, port=8767):
        self.adapter = adapter
        self.capability = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), DimosHandler)
        self.allowed_hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}
        self.path = "/mcp/" + self.capability
        self.url = f"http://127.0.0.1:{self.server_port}" + self.path


class DimosHandler(BaseHTTPRequestHandler):
    server_version = "G1HandsignGateway/1"

    def log_message(self, *_):
        # The request path contains a credential, including on errors.
        pass

    def _reply(self, status, payload=None):
        body = b"" if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        if status == 405:
            self.send_header("Allow", "POST")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _error(self, identity, code, message, status=200):
        self._reply(status, {"jsonrpc": "2.0", "id": identity,
                             "error": {"code": code, "message": message}})

    def _discard_rejected_body(self):
        """Drain only a small, unambiguous POST body under an absolute deadline.

        Closing with unread incoming body bytes can reset the TCP connection
        before Windows clients read the rejection response (RFC 9112 9.6).
        Invalid/oversized/chunked input is still closed without draining; an
        error response or transport closure both mean rejection in that case.
        Nothing read here is parsed or passed to the tool adapter.
        """
        if self.command != "POST" or self.headers.get("Transfer-Encoding"):
            return "skipped"
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            return "skipped"
        raw = lengths[0].strip()
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 5:
            return "skipped"
        remaining = int(raw)
        if not 0 < remaining <= MAX_BODY:
            return "skipped"
        deadline = perf_counter() + REJECT_DRAIN_SECONDS
        previous_timeout = self.connection.gettimeout()
        try:
            while remaining:
                available = deadline - perf_counter()
                if available <= 0:
                    return "deadline"
                self.connection.settimeout(available)
                # read(n) can perform repeated recv calls and extend a socket
                # timeout indefinitely under a drip-feed. read1 cannot.
                chunk = self.rfile.read1(min(remaining, 4096))
                if not chunk:
                    return "incomplete"
                remaining -= len(chunk)
            return "drained"
        except OSError:
            return "interrupted"
        finally:
            self.connection.settimeout(previous_timeout)

    def _reject(self, status, payload):
        self.close_connection = True
        self._discard_rejected_body()
        self._reply(status, payload)

    def _authorized(self):
        # No browser-origin calls are needed by this server-to-server adapter.
        if self.headers.get("Host") not in self.server.allowed_hosts or self.headers.get("Origin"):
            self._reject(403, {"error": "Local server-to-server access only"})
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._reject(403, {"error": "Cross-site access is unavailable"})
            return False
        try:
            path = urlsplit(self.path)
        except ValueError:
            self._reject(400, {"error": "Invalid request target"})
            return False
        if path.query or not secrets.compare_digest(path.path.encode("utf-8"), self.server.path.encode("utf-8")):
            self._reject(404, {"error": "Endpoint not found"})
            return False
        return True

    def do_GET(self):
        if self._authorized():
            self._reply(405, {"error": "Use JSON-RPC POST"})

    do_DELETE = do_GET

    def do_POST(self):
        if not self._authorized():
            return
        if self.headers.get_content_type() != "application/json":
            self._reject(415, {"error": "Expected application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._reject(400, {"error": "Invalid body length"})
            return
        if not 0 < length <= MAX_BODY:
            self._reject(413, {"error": "Body must be between 1 and 32768 bytes"})
            return
        try:
            self.connection.settimeout(3.0)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete body")
            def invalid_constant(_):
                raise ValueError("Non-finite value")
            request = json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
        except (OSError, UnicodeError, ValueError):
            self._error(None, -32700, "Invalid JSON request", 400)
            return
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            self._error(None, -32600, "Expected one JSON-RPC 2.0 request", 400)
            return
        identity = request.get("id")
        if type(identity) not in (str, int, type(None)):
            self._error(None, -32600, "Invalid request ID", 400)
            return
        method, params = request.get("method"), request.get("params", {})
        if not isinstance(method, str) or not isinstance(params, dict):
            self._error(identity, -32600, "Invalid method or params", 400)
            return
        if "id" not in request:
            if method == "notifications/initialized":
                self._reply(202)
            else:
                # In particular, tool calls without IDs never execute.
                self._reply(400, {"error": "Only initialized notifications are accepted"})
            return
        if method == "initialize":
            requested = params.get("protocolVersion", "2024-11-05")
            if not isinstance(requested, str):
                self._error(identity, -32602, "protocolVersion must be a string")
                return
            result = {"protocolVersion": requested if requested in PROTOCOLS else "2024-11-05",
                      "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "g1-handsign", "version": "1.0.0"},
                      "instructions": "Read hand-sign state and history; optionally cancel an unsent response. Human confirmation is available only in the operator dashboard. No direct robot control tools are exposed."}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            if params:
                self._error(identity, -32602, "Tool pagination is unavailable")
                return
            result = {"tools": self.server.adapter.tools()}
        elif method == "tools/call":
            if set(params) - {"name", "arguments", "_meta"} or not isinstance(params.get("name"), str):
                self._error(identity, -32602, "Expected tool name and arguments")
                return
            try:
                value = self.server.adapter.call_tool(params["name"], params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False, allow_nan=False)}],
                          "structuredContent": value, "isError": False}
            except (ValueError, TypeError, RuntimeError) as error:
                # Adapter errors are intentional operator-facing messages. No
                # traceback, object repr or capability URL is returned.
                result = {"content": [{"type": "text", "text": str(error)}], "isError": True}
            except Exception:
                result = {"content": [{"type": "text", "text": "Hand-sign service failed; check the local operator dashboard."}], "isError": True}
        else:
            self._error(identity, -32601, "Method not found")
            return
        self._reply(200, {"jsonrpc": "2.0", "id": identity, "result": result})
