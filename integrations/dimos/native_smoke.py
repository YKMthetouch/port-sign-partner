"""Bounded native dimOS Agent/MCP smoke, with a fixed non-LLM model fixture.

Run with the separately prepared Linux dimOS Python. This does not launch a
robot blueprint, ModuleCoordinator, Agent worker, camera, microphone or speech.
It constructs the real Agent, discovers four tools from the Windows mock desk,
and invokes its real LangGraph using dimOS's official playback-only MockModel.
Only the two read-only tools are permitted through the HTTP transport.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
REFERENCE_COMMIT = "952431b5f0021a9e26906f5b385a9ddba1779504"
READ_TOOLS = frozenset({"get_handsign_state", "get_handsign_events"})
EXPECTED_TOOLS = READ_TOOLS | {"cancel_pending_handsign", "propose_port_task"}
SENTINEL = "NATIVE_SMOKE_DONE_NO_LLM"


class SmokeFailure(RuntimeError):
    """A stable error identifier that cannot contain a capability or API key."""


def isolate_environment() -> None:
    """Drop non-system environment entries by name without inspecting values."""
    retained = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE",
                "TMPDIR", "TMP", "TEMP", "VIRTUAL_ENV", "LD_LIBRARY_PATH",
                "SYSTEMROOT", "WINDIR"}
    for name in list(os.environ):
        if name not in retained:
            del os.environ[name]
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "OTEL_SDK_DISABLED": "true",
                       "LANGSMITH_TRACING": "false", "TOKENIZERS_PARALLELISM": "false"})


def verify_source(checkout: Path) -> dict[str, str]:
    """Verify the actual imported sources against the pinned local Git objects."""
    commit = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    if commit != REFERENCE_COMMIT:
        raise SmokeFailure("source_commit_mismatch")
    hashes = {}
    for relative in ("dimos/agents/agent.py", "dimos/agents/testing/mock_model.py",
                     "dimos/core/module.py", "dimos/core/global_config.py",
                     "dimos/protocol/service/zenohservice.py"):
        original = subprocess.run(["git", "-C", str(checkout), "show", "HEAD:" + relative],
                                  check=True, capture_output=True).stdout
        current = (checkout / relative).read_bytes()
        if current != original:
            raise SmokeFailure("reviewed_source_file_modified")
        hashes[relative] = hashlib.sha256(current).hexdigest()
    return hashes


def fixture() -> dict[str, Any]:
    return {"responses": [
        {"content": "", "tool_calls": [{"id": "native-state", "name": "get_handsign_state", "args": {}}]},
        {"content": "", "tool_calls": [{"id": "native-events", "name": "get_handsign_events", "args": {"limit": 5}}]},
        {"content": SENTINEL, "tool_calls": []},
    ]}


def parse_tool_text(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise SmokeFailure("tool_result_not_object")
    return value


def run_native(connection_path: Path, checkout: Path, fixture_path: Path,
               report: dict[str, Any], save: Any) -> None:
    # Delayed imports are deliberate: credentials, .env and provider settings
    # must be isolated before importing the real optional runtime packages.
    import requests
    from requests.adapters import HTTPAdapter
    from dimos.core.global_config import global_config

    global_config.update(robot_ip=None, robot_ips=None, simulation="", replay=False,
                         record="", viewer="none", n_workers=1, transport="zenoh",
                         zenoh_connect="", zenoh_mode="peer", zenoh_scouting=False,
                         zenoh_multicast=False, zenoh_gossip=False, zenoh_interface="lo",
                         zenoh_domain="g1-native-smoke-" + str(os.getpid()),
                         zenoh_connect_timeout=0, serve_coordinator_rpc=False,
                         build_native=False, local_relay=False, topic_metadata=False,
                         relay_url=None, listen_host="127.0.0.1")
    from dimos.agents.agent import Agent
    from dimos.agents.testing.mock_model import MockModel
    from dimos.protocol.service.zenohservice import ZenohConfig
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    sys.path.insert(0, str(ROOT / "src"))
    from g1_dimos_observer.blueprint import DeskObserverAgent, observer
    from g1_dimos_observer.connection import load_connection

    if Path(inspect.getfile(Agent)).resolve() != (checkout / "dimos/agents/agent.py").resolve():
        raise SmokeFailure("imported_agent_outside_reviewed_checkout")
    if Path(inspect.getfile(MockModel)).resolve() != (checkout / "dimos/agents/testing/mock_model.py").resolve():
        raise SmokeFailure("imported_mock_model_outside_reviewed_checkout")
    report.update(phase="native_imports_ok", native_agent_imported=True,
                  dimos_version=importlib.metadata.version("dimos"),
                  agent_source_sha256=hashlib.sha256(Path(inspect.getfile(Agent)).read_bytes()).hexdigest())
    save()

    connection = load_connection(connection_path)
    if connection.get("mode") != "mock":
        raise SmokeFailure("only_mock_bridge_is_allowed")
    endpoint = connection["mcp_server_url"]
    parts = urlsplit(endpoint)
    report["http_port"] = parts.port  # Capability path intentionally omitted.
    blueprint = observer.solidify() if hasattr(observer, "solidify") else observer
    modules = [atom.module for atom in blueprint.blueprints]
    if modules != [DeskObserverAgent]:
        raise SmokeFailure("unexpected_blueprint_modules")
    report["blueprint_modules"] = [module.__module__ + "." + module.__name__ for module in modules]
    report["blueprint_inspected_not_deployed"] = True
    settings = ZenohConfig().to_wire()
    if (settings["connect"] or settings["listen"] != ["tcp/127.0.0.1:0"]
            or settings["multicast"] or settings["gossip"]):
        raise SmokeFailure("internal_transport_not_isolated")
    report["internal_transport_settings"] = settings
    wire_calls: list[str] = []

    class ReadOnlyMockHTTPAdapter(HTTPAdapter):
        """Real HTTP, restricted to this exact endpoint and read-only MCP calls."""

        def send(self, request: Any, **kwargs: Any) -> Any:
            if request.url != endpoint or request.method != "POST":
                raise SmokeFailure("http_endpoint_or_method_rejected")
            body = json.loads(request.body)
            method = body.get("method")
            if method in ("initialize", "tools/list"):
                label = method
            elif method == "tools/call" and body.get("params", {}).get("name") in READ_TOOLS:
                label = method + ":" + body["params"]["name"]
            else:
                raise SmokeFailure("non_readonly_mcp_request_rejected")
            kwargs["timeout"] = 5.0
            kwargs["proxies"] = {}
            wire_calls.append(label)
            return super().send(request, **kwargs)

    # Python sockets are also restricted to the bridge's loopback port. Zenoh
    # is native Rust and uses the separately verified loopback-only settings.
    def audit_network(event: str, args: tuple[Any, ...]) -> None:
        if event == "socket.connect":
            address = args[1]
            if not isinstance(address, tuple) or address[0] not in ("127.0.0.1", "::1") or address[1] != parts.port:
                raise SmokeFailure("unexpected_python_socket_connection")

    sys.addaudithook(audit_network)
    agent = None
    try:
        agent = DeskObserverAgent(connection_file=connection_path,
                                  model_fixture=str(fixture_path),
                                  model="fixed-fixture-no-provider", trace_dir=None,
                                  instance_name="g1_native_smoke")
        if not isinstance(agent, Agent):
            raise SmokeFailure("not_a_native_agent_instance")
        if type(agent.rpc).__name__ != "ZenohRPC":
            raise SmokeFailure("native_rpc_not_constructed")
        report.update(native_agent_constructed=True, phase="agent_constructed",
                      native_rpc_constructed=type(agent.rpc).__name__ == "ZenohRPC")
        agent._http_client.mount("http://", ReadOnlyMockHTTPAdapter())
        if agent._http_client.trust_env:
            raise SmokeFailure("http_proxy_environment_enabled")
        save()
        tools = agent._fetch_tools(timeout=5.0, interval=0.1)
        tool_map = {tool.name: tool for tool in tools}
        if set(tool_map) != EXPECTED_TOOLS or len(tools) != 4:
            raise SmokeFailure("tool_registration_mismatch")
        report.update(tool_names=sorted(tool_map), native_tool_classes=sorted({type(tool).__name__ for tool in tools}),
                      native_tools_registered=True, phase="four_native_tools_registered")
        save()
        # Preflight is read-only and must confirm mock before graph execution.
        state = parse_tool_text(tool_map["get_handsign_state"].invoke({}))
        if state.get("mode") != "mock" or state.get("agent_can_send_motion") is not False:
            raise SmokeFailure("bridge_state_is_not_mock_readonly")
        report["observed_state"] = {key: state.get(key) for key in (
            "mode", "phase", "input_source", "agent_can_send_motion", "agent_can_confirm", "agent_can_accept_task")}
        agent._agent_tools = tools
        agent._rebuild_agent()
        report.update(phase="native_graph_built_with_official_fixture", native_graph_compiled=True,
                      model_backend="dimos.agents.testing.mock_model.MockModel", model_fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest())
        save()
        graph = agent._state_graph
        if graph is None:
            raise SmokeFailure("native_graph_missing")
        result = graph.invoke({"messages": [HumanMessage(content="Run the fixed read-only native smoke fixture.")]},
                              config={"recursion_limit": 10})
        messages = result["messages"]
        calls = [call["name"] for message in messages if isinstance(message, AIMessage)
                 for call in message.tool_calls]
        outputs = [message for message in messages if isinstance(message, ToolMessage)]
        if calls != ["get_handsign_state", "get_handsign_events"] or len(outputs) != 2:
            raise SmokeFailure("fixture_tool_roundtrip_mismatch")
        if any(message.status == "error" for message in outputs):
            raise SmokeFailure("native_tool_roundtrip_returned_error")
        state_result = parse_tool_text(outputs[0].content)
        events_result = parse_tool_text(outputs[1].content)
        if state_result.get("mode") != "mock" or not isinstance(events_result.get("events"), list):
            raise SmokeFailure("native_tool_roundtrip_payload_mismatch")
        if not isinstance(messages[-1], AIMessage) or messages[-1].content != SENTINEL:
            raise SmokeFailure("fixture_did_not_finish")
        report.update(native_graph_fixture_roundtrip=True, graph_tool_calls=calls,
                      graph_tool_result_count=len(outputs), events_returned=len(events_result["events"]),
                      final_fixture_marker=SENTINEL, passed=True, phase="checks_complete")
    finally:
        report["http_method_trace"] = wire_calls
        if agent is not None:
            try:
                agent.stop()
                report["native_agent_closed"] = True
                for thread in threading.enumerate():
                    if thread.name == "Agent-preload":
                        thread.join(timeout=5.0)
                report["python_threads_after_agent_stop"] = [thread.name for thread in threading.enumerate()]
            except Exception as error:
                report.update(passed=False, cleanup_error_type=type(error).__name__)
        save()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--source-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    connection_path, checkout, output = (value.resolve() for value in (args.connection, args.source_checkout, args.output))
    fixture_path = output.with_name(output.stem + ".fixture.json")
    if output in (connection_path, Path(__file__).resolve()) or fixture_path == connection_path:
        parser.error("Report must not overwrite the connection or script")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False, "phase": "starting",
        "process_id": os.getpid(),
        "scope": "Real dimOS Agent construction, four MCP tools and native LangGraph with official deterministic MockModel",
        "llm_called": False, "llm_behavior_verified": False, "api_credentials_read": False,
        "provider_model_initialized": False, "model_is_fixed_playback_fixture": True,
        "robot_commands_sent": False, "robot_blueprint_started": False,
        "camera_started": False, "microphone_started": False, "speech_started": False,
        "dds_constructed": False, "agent_worker_started": False, "module_coordinator_started": False,
        "agent_start_lifecycle_called": False, "dimos_cli_executed": False,
        "cancel_tool_called": False, "proposal_tool_called": False, "connection_url_logged": False,
        "reference_commit": REFERENCE_COMMIT,
        "not_verified": ["Live LLM reasoning or OpenAI API", "Agent worker/coordinator lifecycle",
                         "Real robot, camera, microphone or speech", "Motion or task execution",
                         "propose_port_task and cancel_pending_handsign invocation"],
    }

    def save() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save()
    previous_cwd = Path.cwd()
    try:
        isolate_environment()
        report["non_system_environment_removed_before_imports"] = True
        report["reviewed_source_hashes"] = verify_source(checkout)
        fixture_path.write_text(json.dumps(fixture(), indent=2) + "\n", encoding="utf-8")
        # GlobalConfig reads .env relative to CWD. Use an empty temporary
        # directory rather than opening any user/project configuration file.
        with tempfile.TemporaryDirectory(prefix="g1-native-smoke-") as isolated_cwd:
            os.chdir(isolated_cwd)
            report["dotenv_isolated_by_empty_working_directory"] = True
            report["phase"] = "loading_native_runtime"
            save()
            run_native(connection_path, checkout, fixture_path, report, save)
    except Exception as error:
        report.update(passed=False, failed_at=report["phase"], phase="failed", error_type=type(error).__name__)
        report["error_frames"] = [{"file": frame.filename, "line": frame.lineno, "function": frame.name}
                                  for frame in traceback.extract_tb(error.__traceback__)]
        if isinstance(error, SmokeFailure):
            report["failure_code"] = str(error)
        elif isinstance(error, ModuleNotFoundError):
            report["missing_module"] = error.name
        # Do not include arbitrary exception text: requests errors can hold the
        # private capability URL, and config errors can include environment data.
    finally:
        os.chdir(previous_cwd)
        save()
    print(json.dumps({"passed": report["passed"], "phase": report["phase"], "report": str(output),
                      "llm_called": False, "robot_commands_sent": False}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
