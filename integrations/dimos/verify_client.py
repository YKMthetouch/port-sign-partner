"""Read-only HTTP verification using the pinned, unmodified dimOS McpAdapter."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from g1_dimos_observer.connection import EXPECTED_TOOLS, load_connection
from g1_dimos_observer.http_boundary import configure_loopback_session
from reference_client import load_reference_adapter


def verify_connection(connection):
    adapter_class, source = load_reference_adapter()
    # Preserve the vendored implementation and its JSON-RPC wire behavior.
    # Only this freshly loaded module's requests binding is scoped to a real
    # Session with proxies and redirects disabled; global requests is unchanged.
    namespace = adapter_class.call.__globals__
    original_requests = namespace["requests"]
    with original_requests.Session() as session:
        configure_loopback_session(session)
        namespace["requests"] = SimpleNamespace(post=session.post,
            HTTPError=original_requests.HTTPError,
            ConnectionError=original_requests.ConnectionError)
        try:
            adapter = adapter_class(connection["mcp_server_url"], timeout=5)
            initialized = adapter.initialize()
            if "error" in initialized or "result" not in initialized:
                raise RuntimeError("Initialize did not return a result")
            tools = adapter.list_tools()
            if {tool["name"] for tool in tools} != EXPECTED_TOOLS or len(tools) != len(EXPECTED_TOOLS):
                raise RuntimeError("Unexpected tool allowlist")
            for tool in ("get_handsign_state", "get_handsign_events"):
                response = adapter.call_tool(tool)
                if response.get("isError") or not response.get("content"):
                    raise RuntimeError("Read-only tool returned an error or empty result")
        finally:
            namespace["requests"] = original_requests
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "scope": "Pinned original McpAdapter with real requests; constants/logger shims and proxy/redirect transport restrictions",
              "full_dimos_installed_or_started": False, "dimos_cli_executed": False,
              "llm_called": False, "robot_commands_sent": False, "cancel_tool_called": False,
              "network_scope": "HTTP loopback only", "connection_url_logged": False}
    try:
        connection = load_connection(args.connection)
        source = verify_connection(connection)
        report.update(passed=True, tool_names=sorted(EXPECTED_TOOLS),
                      methods=["initialize", "tools/list", "tools/call:get_handsign_state", "tools/call:get_handsign_events"],
                      reference_source=source)
    except Exception as error:
        # Raw requests exceptions can contain the capability URL.
        report["error_type"] = type(error).__name__
        report["error"] = "Reference client verification failed; URL and raw error are intentionally omitted"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "report": str(args.output)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
