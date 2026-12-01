"""Exercise the loopback dashboard API with mock SDK, never camera or live DDS."""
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

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/day2_validation"


def exercise(fault="none"):
    runtime = DeskRuntime(mode="mock", mock_fault=fault, run_dir=OUT / ("http_" + fault))
    server = DeskServer(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    checks = []

    def request(action=None, **fields):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            if action is None:
                connection.request("GET", "/api/state")
            else:
                body = json.dumps({"action": action, **fields})
                connection.request("POST", "/api/action", body, {"Content-Type": "application/json", "X-Desk-Token": server.token})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def action(name, **fields):
        status, state = request(name, session_id=request()[1]["session_id"], **fields)
        assert status == 200, (status, state)
        return state

    def until(predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, state = request()
            assert status == 200
            if predicate(state):
                return state
            time.sleep(.04)
        raise AssertionError("Timed out: " + json.dumps(state, ensure_ascii=False))

    try:
        status, state = request()
        assert status == 200 and state["desk"]["mode"] == "mock"
        assert not state["backend"]["ready_details"]["transport_initialized"]
        if fault != "none":
            action("demo", label="CALL")
            failed = until(lambda s: s["phase"] == "failed", 6)
            assert not failed["can_confirm"]
            checks.append("speech_failure_disables_confirmation")
        else:
            old_session = state["session_id"]
            action("demo", label="HOLD")
            time.sleep(.8)
            unsupported = request()[1]
            assert unsupported["proposal_id"] is None and not unsupported["can_confirm"]
            checks.append("unmapped_pose_has_no_proposal_or_motion")
            for label in ("CALL", "DONE"):
                action("demo", label="UNKNOWN")
                time.sleep(.1)
                old_proposal = request()[1]["proposal_id"]
                action("demo", label=label)
                proposed = until(lambda s: s["can_confirm"] and s["proposal_id"] != old_proposal)
                accepted = action("confirm", proposal_id=proposed["proposal_id"])
                assert accepted["proposal"]["human_confirmed"]
                action("confirm", proposal_id=proposed["proposal_id"])
                completed = until(lambda s: s["phase"] == "completed")
                assert not completed["physical_motion_completed"]
                assert completed["requires_result_review"]
                wrong, _ = request("result_review", session_id=completed["session_id"], proposal_id="old", accepted=True)
                assert wrong == 409
                reviewed = action("result_review", proposal_id=completed["proposal_id"], accepted=True)
                assert not reviewed["requires_result_review"]
                duplicate, _ = request("result_review", session_id=completed["session_id"], proposal_id=completed["proposal_id"], accepted=True)
                assert duplicate == 409
                checks.append(label + "_completed_without_duplicate_motion")
            action("demo", label="UNKNOWN")
            time.sleep(.1)
            action("demo", label="CALL")
            until(lambda s: s["phase"] == "echo_settling")
            stopped = action("stop")
            assert stopped["stopped"] and not stopped["backend"]["alive"]
            restarted = action("restart", persona="kansai")
            assert restarted["session_id"] != old_session and restarted["desk"]["input_source"] == "idle"
            assert restarted["persona"] == "kansai"
            stale_status, _ = request("confirm", session_id=old_session, proposal_id=proposed["proposal_id"])
            assert stale_status == 409
            checks.append("stop_restart_stale_session")
            action("demo", label="DONE")
            pending = until(lambda s: s["phase"] == "echo_settling")
            # Deliberately stop polling. The view lease must expire before any
            # confirmation or subsequent motion could be accepted.
            time.sleep(2.4)
            disconnected = request()[1]
            assert disconnected["desk"]["input_source"] == "idle" and not disconnected["can_confirm"]
            checks.append("browser_disconnect_cancels_pending")
        runtime.close()
        events = [json.loads(line) for line in Path(runtime.log_file).read_text(encoding="utf-8").splitlines()]
        responses = [e["response"] for e in events if e["kind"] == "response_received"]
        requests = [e["request"] for e in events if e["kind"] == "request_sent"]
        assert responses and all(r["source"] == "mock_sdk" and r["api_called"] is False and not r["blocked_network_or_dds_attempts"] for r in responses)
        gestures = [r for r in requests if r["operation"] == "gesture"]
        if fault == "none":
            assert [r["payload"]["name"] for r in gestures] == ["right hand up", "hands up"]
            assert sum(r["operation"] == "release" for r in requests) == 2
            reviews = [e for e in events if e["kind"] == "human_result_review"]
            assert len(reviews) == 2
        else:
            assert not gestures
        return {"fault": fault, "passed": True, "checks": checks, "events": len(events), "requests": len(requests), "gesture_count": len(gestures), "log": str(runtime.log_file)}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)
        runtime.close()
        assert not thread.is_alive()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "robot_commands_sent": False, "live_dds_used": False, "camera_used": False,
              "network_scope": "HTTP loopback only; SDK worker blocks sockets and DDS", "cases": []}
    try:
        report["cases"] = [exercise(), exercise("speech_error")]
        report["passed"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (OUT / "http_smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
