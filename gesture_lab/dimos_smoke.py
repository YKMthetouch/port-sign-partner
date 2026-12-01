"""Hand-sign UI + dimOS JSON-RPC + actual SDK mock, with no robot/camera/LLM."""
from __future__ import annotations

from datetime import datetime, timezone
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time
import traceback

from desk import DeskServer
from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from dimos_gateway import DimosGateway

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/day2_validation/dimos"


def exercise():
    runtime = DeskRuntime(mode="mock", run_dir=OUT / "workflow")
    dashboard = DeskServer(runtime, 0)
    gateway = DimosGateway(DimosAdapter(runtime), 0)
    threads = []
    for server in (dashboard, gateway):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        threads.append(thread)
    checks = []
    identity = 0

    def http(server, method, path, value=None, headers=None):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
        try:
            connection.request(method, path, None if value is None else json.dumps(value), headers or {})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def ui(action=None, **fields):
        if action is None:
            status, state = http(dashboard, "GET", "/api/state")
        else:
            status, state = http(dashboard, "POST", "/api/action",
                {"action": action, "session_id": runtime.snapshot()["session_id"], **fields},
                {"Content-Type": "application/json", "X-Desk-Token": dashboard.token})
        assert status == 200, (status, state)
        return state

    def rpc(method, params=None):
        nonlocal identity
        identity += 1
        payload = {"jsonrpc": "2.0", "id": identity, "method": method}
        if params is not None:
            payload["params"] = params
        status, response = http(gateway, "POST", gateway.path, payload, {"Content-Type": "application/json"})
        assert status == 200 and response["id"] == identity and "result" in response, response
        return response["result"]

    def tool(name, args=None, error=False):
        result = rpc("tools/call", {"name": name, "arguments": args or {}})
        assert result["isError"] is error, result
        if not error:
            return json.loads(result["content"][0]["text"])
        return result

    def until(condition, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = ui()
            observed = tool("get_handsign_state")
            assert observed["session_id"] == state["session_id"]
            assert not observed["agent_can_confirm"] and not observed["agent_can_send_motion"]
            if condition(state):
                return state
            time.sleep(.05)
        raise AssertionError("Workflow did not reach expected phase: " + state["phase"])

    try:
        init = rpc("initialize")  # Pinned dimOS client omits initialize params.
        assert init["capabilities"]["tools"]["listChanged"] is False
        names = {item["name"] for item in rpc("tools/list")["tools"]}
        assert names == {"get_handsign_state", "get_handsign_events", "cancel_pending_handsign", "propose_port_task"}
        checks.append("pinned_dimos_initialize_and_four_tools")
        assert ui()["desk"]["mode"] == "mock"
        old_proposal = None
        for label in ("CALL", "DONE"):
            ui("demo", label="UNKNOWN")
            time.sleep(.12)
            ui("demo", label=label)
            pending = until(lambda s: s["can_confirm"] and s["proposal_id"] != old_proposal)
            proposal_id = pending["proposal_id"]
            observed = tool("get_handsign_state")
            assert observed["proposal"]["signal"] == label and observed["can_human_confirm"]
            tool("confirm", {"session_id": pending["session_id"], "proposal_id": proposal_id}, error=True)
            assert not ui()["proposal"]["human_confirmed"]
            ui("confirm", proposal_id=proposal_id)
            ui("confirm", proposal_id=proposal_id)
            completed = until(lambda s: s["phase"] == "completed")
            assert completed["requires_result_review"]
            observed = tool("get_handsign_state")
            assert observed["proposal"]["human_confirmed"] and not observed["physical_motion_completed"]
            tool("result_review", {"session_id": pending["session_id"], "proposal_id": proposal_id, "accepted": True}, error=True)
            ui("result_review", proposal_id=proposal_id, accepted=True)
            checks.append(label + "_human_confirmed_flow_visible_to_dimos")
            old_proposal = proposal_id

        seen = []
        cursor = None
        while True:
            page = tool("get_handsign_events", {"after_event_id": cursor, "limit": 7})
            assert not page["gap"]
            seen.extend(page["events"])
            cursor = page["next_cursor"]
            if not page["has_more"]:
                break
        assert len({event["event_id"] for event in seen}) == len(seen)
        assert sum(event["kind"] == "human_confirmation" and event.get("accepted") for event in seen) == 2
        checks.append("correlated_event_pagination_without_duplicate_events")

        ui("demo", label="UNKNOWN")
        time.sleep(.12)
        ui("demo", label="CALL")
        pending = until(lambda s: s["phase"] == "echo_settling")
        args = {key: pending[key] for key in ("session_id", "proposal_id")}
        tool("cancel_pending_handsign", {"session_id": pending["session_id"], "proposal_id": old_proposal}, error=True)
        assert tool("get_handsign_state")["phase"] == "echo_settling"
        cancelled = tool("cancel_pending_handsign", args)
        assert cancelled["cancelled"] and cancelled["state"]["phase"] == "cancelled"
        tool("cancel_pending_handsign", args, error=True)
        checks.append("stale_cancellation_rejected_and_exact_pending_proposal_cancelled_once")

        ui("demo", label="UNKNOWN")
        time.sleep(.12)
        ui("demo", label="DONE")
        until(lambda s: s["phase"] == "echo_settling")
        deadline = time.monotonic() + 2.5
        # No human UI requests during this interval; the AI keeps polling.
        while time.monotonic() < deadline:
            disconnected = tool("get_handsign_state")
            tool("get_handsign_events")
            time.sleep(.05)
        assert disconnected["human_viewer_connected"] is False
        assert disconnected["phase"] == "cancelled" and disconnected["input_source"] == "idle"
        checks.append("continuous_agent_polling_does_not_keep_human_viewer_alive")

        runtime.close()
        events = [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]
        requests = [event["request"] for event in events if event["kind"] == "request_sent"]
        responses = [event["response"] for event in events if event["kind"] == "response_received"]
        assert [request["payload"]["name"] for request in requests if request["operation"] == "gesture"] == ["right hand up", "hands up"]
        assert sum(request["operation"] == "release" for request in requests) == 2
        assert all(response["source"] == "mock_sdk" and not response["api_called"] and not response["blocked_network_or_dds_attempts"] for response in responses)
        assert not runtime.snapshot()["backend"]["alive"]
        assert not any(gateway.capability in json.dumps(value) for value in (seen, disconnected))
        checks.append("sdk_requests_allowlisted_mock_only_and_worker_closed")
        return {"passed": True, "checks": checks, "event_count": len(events),
                "sdk_request_count": len(requests), "log": str(runtime.log_file)}
    finally:
        for server in (dashboard, gateway):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(3)
            assert not thread.is_alive()
        runtime.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "network_scope": "Loopback HTTP only; SDK mock blocks sockets and DDS",
              "robot_commands_sent": False, "camera_used": False, "llm_used": False,
              "dimos_runtime_started": False,
              "scope": "Dashboard HTTP, limited dimOS JSON-RPC contract, real SDK mock worker"}
    try:
        report["workflow"] = exercise()
        report["passed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
