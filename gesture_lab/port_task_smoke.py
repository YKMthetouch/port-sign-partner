"""Exercise task planning through local HTTP and the real SDK's memory mock.

There is intentionally no live-mode flag. The test never starts a camera,
speaker, LLM, simulator or DDS participant. UI approvals and observations are
synthetic; their boundaries and real SDK request construction are exercised.
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time
import traceback
from unittest.mock import patch

from desk import DeskServer
from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from dimos_gateway import DimosGateway

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/port_task_validation"
TOOLS = {"get_handsign_state", "get_handsign_events", "cancel_pending_handsign", "propose_port_task"}


def exercise():
    runtime = DeskRuntime(mode="mock", run_dir=OUT / "workflow")
    dashboard, gateway = DeskServer(runtime, 0), DimosGateway(DimosAdapter(runtime), 0)
    threads = []
    for server in (dashboard, gateway):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        threads.append(thread)
    checks, flows = [], []
    identity = 0

    def http(server, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
        try:
            connection.request(method, path, None if body is None else json.dumps(body), headers or {})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def ui(action=None, *, expected=200, **fields):
        if action is None:
            status, value = http(dashboard, "GET", "/api/state")
        else:
            body = {"action": action, "session_id": runtime.snapshot()["session_id"], **fields}
            status, value = http(dashboard, "POST", "/api/action", body,
                {"Content-Type": "application/json", "X-Desk-Token": dashboard.token})
        assert status == expected, (status, expected, value)
        return value

    def rpc(method, params=None):
        nonlocal identity
        identity += 1
        payload = {"jsonrpc": "2.0", "id": identity, "method": method}
        if params is not None:
            payload["params"] = params
        status, value = http(gateway, "POST", gateway.path, payload, {"Content-Type": "application/json"})
        assert status == 200 and value["id"] == identity and "result" in value
        return value["result"]

    def tool(name, args=None, *, error=False):
        result = rpc("tools/call", {"name": name, "arguments": args or {}})
        assert result["isError"] is error, result
        return result if error else json.loads(result["content"][0]["text"])

    def events():
        with runtime._lock:
            return [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]

    def request_count():
        return sum(event["kind"] == "request_sent" for event in events())

    def until(predicate, timeout=18):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state = ui()
            if predicate(state):
                return state
            assert state["phase"] != "failed", state["message"]
            time.sleep(.04)
        raise AssertionError("Timed out waiting for the task workflow: " + state["phase"])

    def plan_args(**changes):
        return {"session_id": ui()["session_id"], "task": "handsign_support",
                "persona": "kansai", "voice": "haruka", "speech_rate": "normal",
                "signals": ["CALL", "DONE"], "instruction": "港湾の合図支援を関西弁で始めて", **changes}

    try:
        rpc("initialize")
        names = {item["name"] for item in rpc("tools/list")["tools"]}
        assert names == TOOLS
        initial = ui()
        assert initial["desk"]["mode"] == "mock"
        assert initial["backend"]["ready_details"]["transport_initialized"] is False
        checks.append("four_tool_contract_and_offline_sdk_worker")

        args = plan_args()
        proposed = tool("propose_port_task", args)
        plan = proposed["task_plan"]
        assert plan["source"] == "agent" and plan["status"] == "pending"
        assert tool("propose_port_task", args) == proposed
        assert not proposed["robot_commands_sent"] and not proposed["camera_started"]
        assert request_count() == 0 and runtime._camera is None
        tool("propose_port_task", {**args, "persona": "gentle"}, error=True)
        tool("task_accept", {"session_id": args["session_id"], "plan_id": plan["plan_id"]}, error=True)
        ui("camera_start", expected=409)
        ui("demo", label="CALL", expected=409)
        ui("restart", expected=409)
        assert request_count() == 0 and ui()["phase"] == "idle"
        checks.append("agent_proposal_is_idempotent_and_has_no_execution_authority")

        accepted = ui("task_accept", plan_id=plan["plan_id"])
        assert accepted["session_id"] != args["session_id"]
        assert accepted["task_plan"]["applied_session_id"] == accepted["session_id"]
        assert accepted["task_plan"]["status"] == "accepted"
        assert (accepted["persona"], accepted["voice"], accepted["speech_rate"]) == ("kansai", "haruka", "normal")
        assert accepted["desk"]["input_source"] == "idle" and runtime._camera is None
        assert request_count() == 0
        ui("task_accept", plan_id=plan["plan_id"], expected=409)
        tool("propose_port_task", args, error=True)
        checks.append("human_accept_creates_correlated_idle_session_and_preserves_persona_voice")

        for label, expected_action in (("CALL", 23), ("DONE", 15)):
            ui("demo", label="UNKNOWN")
            time.sleep(.12)
            ui("demo", label=label)
            pending = until(lambda state: state["can_confirm"])
            proposal_id = pending["proposal_id"]
            tool("confirm", {"session_id": pending["session_id"], "proposal_id": proposal_id}, error=True)
            assert not ui()["proposal"]["human_confirmed"]
            ui("confirm", proposal_id=proposal_id)
            ui("confirm", proposal_id=proposal_id)
            completed = until(lambda state: state["requires_result_review"])
            assert completed["phase"] == "completed" and completed["physical_motion_completed"] is False
            tool("result_review", {"session_id": completed["session_id"], "proposal_id": proposal_id, "accepted": True}, error=True)
            ui("demo", label="CALL", expected=409)
            reviewed = ui("result_review", proposal_id=proposal_id, accepted=True)
            assert not reviewed["requires_result_review"] and reviewed["needs_neutral_after_review"]
            assert reviewed["result_review"]["simulated"]
            ui("result_review", proposal_id=proposal_id, accepted=True, expected=409)
            local = [event for event in events() if event.get("proposal_id") == proposal_id]
            sent = [event["request"] for event in local if event["kind"] == "request_sent"]
            received = [event["response"] for event in local if event["kind"] == "response_received"]
            assert [request["operation"] for request in sent] == ["play_audio", "play_audio", "gesture", "release"]
            assert [response["request_details"]["api_id"] for response in received] == [1003, 1003, 7106, 7106]
            assert [response["request_details"]["parameter"]["data"] for response in received[2:]] == [expected_action, 99]
            assert [request["payload"]["clip"] for request in sent[:2]] == [f"pose_kansai_{label.lower()}_echo", f"pose_kansai_{label.lower()}_confirmed"]
            flows.append({"signal": label, "passed": True, "proposal_id": proposal_id,
                          "persona": "kansai", "voice": "haruka", "speech_rate": "normal",
                          "sdk_action_ids": [expected_action, 99], "requests": len(sent)})
        checks.append("two_poses_include_human_confirmation_speech_hold_release_and_result_review")

        ui("camera_stop")
        subset = tool("propose_port_task", plan_args(signals=["CALL"], instruction="右腕の合図だけを扱って"))["task_plan"]
        ui("task_accept", plan_id=subset["plan_id"])
        before = request_count()
        ui("demo", label="DONE")
        end = time.monotonic() + .85
        while time.monotonic() < end:
            state = ui()
            assert not state["can_confirm"] and state["proposal_id"] is None
            time.sleep(.04)
        assert state["desk"]["filtered_signal"] == "DONE" and request_count() == before
        ui("camera_stop")
        checks.append("accepted_subset_filters_unapproved_pose_before_any_sdk_request")

        # A short lease is a local test fixture, not a production setting.
        with patch("task_plans.PLAN_SECONDS", .2):
            expiring = tool("propose_port_task", plan_args(instruction="期限切れの試験"))["task_plan"]
        until(lambda state: state["task_plan"]["status"] == "expired", timeout=2)
        ui("task_accept", plan_id=expiring["plan_id"], expected=409)
        assert request_count() == before
        manual = ui("task_propose_manual", persona="gentle", signals=["DONE"], instruction="手動提案の却下試験")["task_plan"]
        assert manual["source"] == "manual"
        rejected = ui("task_reject", plan_id=manual["plan_id"])
        assert rejected["task_plan"]["status"] == "rejected"
        assert request_count() == before and rejected["persona"] == "kansai"
        checks.append("expired_or_rejected_plans_do_not_change_execution_settings")

        runtime.close()
        all_events = events()
        responses = [event["response"] for event in all_events if event["kind"] == "response_received"]
        assert len(responses) == 8
        assert all(response["source"] == "mock_sdk" and response["api_called"] is False
                   and response["sdk_method_called"] is True and response["status"] == "ok"
                   and not response["blocked_network_or_dds_attempts"] for response in responses)
        assert not runtime.snapshot()["backend"]["alive"]
        assert not any(gateway.capability in json.dumps(value) for value in (flows, all_events))
        checks.append("all_sdk_requests_use_memory_mock_and_worker_closes")
        return {"passed": True, "checks": checks, "flows": flows, "events": len(all_events),
                "sdk_requests": request_count(), "source_log": str(runtime.log_file)}
    finally:
        for server in (dashboard, gateway):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(3)
            assert not thread.is_alive()
        runtime.close()
        (OUT / "workflow_events.jsonl").write_bytes(runtime.log_file.read_bytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "robot_commands_sent": False, "live_dds_used": False, "camera_used": False,
              "audio_played": False, "llm_used": False, "full_dimos_started": False,
              "network_scope": "Loopback HTTP only; SDK worker blocks sockets and DDS",
              "scope": "Agent tool proposal and synthetic human UI -> real task/runtime/Session -> installed SDK request construction with memory stub"}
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
