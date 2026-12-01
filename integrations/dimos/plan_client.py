"""Submit a structured proposal from this conversation to the local desk.

This client never confirms a task or gesture, starts a camera, or sends a robot
command. It is also usable by a dimOS agent via the same four-tool contract.
Text interpretation is done by the calling assistant, not by a hidden local LLM.
"""
from __future__ import annotations

import argparse
from http.client import HTTPException
import json
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import Request, HTTPRedirectHandler, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parents[1] / "gesture_lab"))
from g1_dimos_observer.connection import EXPECTED_TOOLS, load_connection
from task_plans import validate_plan


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Local gateway redirects are not allowed")


class PlanClient:
    def __init__(self, connection_file):
        self.config = load_connection(connection_file)
        self._url = self.config["mcp_server_url"]
        self._http = build_opener(ProxyHandler({}), NoRedirect())
        self._counter = 0
        self._connected = False

    def rpc(self, method, params=None):
        self._counter += 1
        body = {"jsonrpc": "2.0", "id": self._counter, "method": method}
        if params is not None:
            body["params"] = params
        try:
            request = Request(self._url, json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                              {"Content-Type": "application/json"})
            with self._http.open(request, timeout=10) as response:
                raw = response.read(512001)
                if len(raw) > 512000:
                    raise ValueError("Gateway response too large")
                data = json.loads(raw)
        except (URLError, OSError, ValueError, HTTPException) as error:
            raise RuntimeError(f"Local dimOS connection failed ({type(error).__name__}); private URL omitted") from None
        if not isinstance(data, dict) or data.get("jsonrpc") != "2.0" or data.get("id") != self._counter or "error" in data or "result" not in data:
            raise RuntimeError("Invalid local dimOS response")
        return data["result"]

    def connect(self):
        self._connected = False
        self.rpc("initialize")
        result = self.rpc("tools/list")
        tools = result.get("tools", []) if isinstance(result, dict) else []
        if not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools):
            raise RuntimeError("Invalid gateway tool contract")
        names = [tool.get("name") for tool in tools]
        if not all(isinstance(name, str) for name in names) or set(names) != EXPECTED_TOOLS or len(names) != len(EXPECTED_TOOLS):
            raise RuntimeError("Unexpected gateway tool allowlist; restart the matching desk version")
        self._connected = True

    def tool(self, name, arguments=None):
        if name not in {"get_handsign_state", "get_handsign_events", "propose_port_task"}:
            raise ValueError("The proposal client cannot execute this operation")
        if not self._connected:
            raise RuntimeError("Connect and verify the four-tool contract before using the desk")
        result = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        if not isinstance(result, dict):
            raise RuntimeError("Invalid gateway tool response")
        if result.get("isError"):
            # The local server sanitizes tool errors; do not dump arbitrary transport output.
            raise RuntimeError("Task proposal was rejected; check active work, plan expiry and the operator screen")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        try:
            structured = json.loads(result["content"][0]["text"])
            if not isinstance(structured, dict):
                raise ValueError("Tool result must be an object")
            return structured
        except (KeyError, IndexError, TypeError, ValueError):
            raise RuntimeError("Invalid gateway tool response") from None

    def propose(self, plan):
        if not isinstance(plan, dict) or set(plan) - {"task", "persona", "signals", "instruction", "voice", "speech_rate"}:
            raise ValueError("Plan contains unsupported fields")
        state = self.tool("get_handsign_state")
        settings = state.get("task_settings", {})
        defaults = {"persona": state.get("persona") or "standard",
                    "voice": state.get("voice") or "metan",
                    "speech_rate": state.get("speech_rate") or "normal",
                    "signals": settings.get("signals") or ["CALL", "DONE"]}
        normalized = validate_plan(session_id=state["session_id"], **{**defaults, **plan})
        return self.tool("propose_port_task", normalized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, default=ROOT.parents[1] / "gesture_lab/.local/dimos_connection.json")
    parser.add_argument("--plan-file", type=Path, help="UTF-8 JSON plan; omitting this only reads state")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        client = PlanClient(args.connection)
        client.connect()
        if args.plan_file:
            plan = json.loads(args.plan_file.read_text(encoding="utf-8-sig"))
            result = client.propose(plan)
        else:
            result = client.tool("get_handsign_state")
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    except Exception as error:
        print(json.dumps({"passed": False, "error": str(error)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
