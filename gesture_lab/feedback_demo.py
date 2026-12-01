"""Deterministic gesture-to-simulated-feedback scenarios. No camera or SDK."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gesture_core import GestureGate
from feedback import SimFeedbackAdapter, dispatch_gate_event


def run_scenarios():
    cases = []
    specs = [
        ("confirmed", "CALL", "確認を受け付ける", "confirmed", None),
        ("rejected", "HOLD", "人が訂正する", "rejected", None),
        ("tracking_lost", "DONE", "確認前に人物を見失う", "cancelled", None),
        ("deadline", "CALL", "確認期限を過ぎる", "timeout", None),
        ("reply_error", "CALL", "確認後の模擬応答が失敗する", "feedback_failed", "error"),
        ("reply_timeout", "CALL", "確認後の模擬応答が時間切れになる", "feedback_failed", "timeout"),
        ("echo_error", "CALL", "候補の模擬復唱が失敗する", "feedback_failed", "error"),
    ]
    for name, signal, title, expected_state, fault in specs:
        gate, adapter = GestureGate(), SimFeedbackAdapter()
        steps = []

        def consume(events):
            for event in events:
                inject = fault if ((name == "echo_error" and event["kind"] == "proposal") or
                                   (name.startswith("reply_") and event["kind"] == "confirmed")) else None
                dispatched = dispatch_gate_event(gate, adapter, event, fault=inject)
                steps.append({"gate_event": event, "feedback_events": dispatched["feedback_events"],
                              "gate_followup_events": dispatched["gate_followup_events"],
                              "snapshot": adapter.snapshot(), "gate_snapshot": gate.snapshot()})

        for now in (0.0, 0.2, 0.4, 0.65):
            consume(gate.update(signal, 0.95, now))
        if name == "rejected":
            consume(gate.respond(False, 0.9))
        elif name == "tracking_lost":
            consume(gate.update("UNKNOWN", 0.0, 0.9))
            consume(gate.respond(True, 1.0))  # Must not resurrect the cancelled proposal.
        elif name == "deadline":
            consume(gate.respond(True, 5.65))  # Exact deadline is too late.
        else:
            consume(gate.respond(True, 0.9))

        responses = [response for step in steps for response in step["feedback_events"]]
        gestures = [r["gesture_request"] for r in responses if r.get("gesture_request")]
        checks = {
            "expected_final_state": adapter.snapshot()["state"] == expected_state,
            "only_confirmed_requests_a_gesture": gestures == (["high wave"] if name == "confirmed" else []),
            "proposal_has_no_gesture_request": all(not r.get("gesture_request") for r in steps[0]["feedback_events"]),
            "no_pending_or_queued_command_at_end": adapter.snapshot()["pending"] is None and gate.snapshot()["pending"] is None and adapter.snapshot()["command_queue_length"] == 0,
            "all_responses_are_simulated": all(r["source"] == "simulated" and not r["api_called"] and not r["robot_connected"] and not r["physical_motion_completed"] for r in responses),
        }
        cases.append({"name": name, "title": title, "signal": signal, "steps": steps,
                      "expected_state": expected_state, "checks": checks, "passed": all(checks.values())})
    return {"schema_version": 1, "input": "synthetic labels and keyboard responses",
            "camera_used": False, "robot_connected": False, "api_called": False,
            "cases": cases, "passed": all(case["passed"] for case in cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "runs" / "feedback_scenarios.json")
    args = parser.parse_args()
    report = run_scenarios()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]), "output": str(args.output)}, ensure_ascii=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
