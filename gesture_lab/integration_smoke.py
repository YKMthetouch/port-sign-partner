"""Run the Day2 pose flows through a separate, offline-only SDK worker.

This executable has no live-mode option. Observations and human confirmations
are synthetic, while SDK request construction and WAV loading are real. No
camera, audio playback, simulator, DDS entity or robot connection is opened.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
import traceback

from bridge_client import BridgeClient
from session import Session
from signal_catalog import PERSONAS, audio_clip_name


ROOT = Path(__file__).resolve().parent
SDK_PYTHON = ROOT.parent / "humanoid_hackathon_env/.pixi/envs/default/python.exe"
SIGNALS = ("CALL", "DONE")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_case(signal, persona, events, final):
    requested = [e for e in events if e["kind"] == "rpc_requested"]
    received = [e for e in events if e["kind"] == "response_received"]
    human = [e for e in events if e["kind"] == "human_confirmation"]
    operations = [e["request"]["operation"] for e in requested]
    expected = ["play_audio", "play_audio", "gesture", "release"]
    require(operations == expected, f"{signal}: unexpected command order {operations}")
    require(len(received) == len(expected), f"{signal}: missing or duplicate responses")
    require(len(human) == 1 and human[0]["accepted"], f"{signal}: confirmation is not unique")
    require(requested[0]["request"]["payload"] == {"clip": audio_clip_name(signal, "echo", persona)}, "wrong echo clip")
    require(requested[1]["request"]["payload"] == {"clip": audio_clip_name(signal, "confirmed", persona)}, "wrong confirmation clip")
    require(requested[2]["request"]["payload"] == {"name": {"CALL": "right hand up", "DONE": "hands up"}[signal]}, "wrong arm action")
    require(final["phase"] == "completed" and not final["requires_operator_check"], "workflow did not complete")
    require(final["inflight"] is None and final["command_queue_length"] == 0, "pending command remains")
    require(final["physical_motion_completed"] is False, "physical completion was incorrectly claimed")
    require(final["requires_result_review"], "human result review was not required")
    ids = [e["request"]["request_id"] for e in requested]
    require(len(ids) == len(set(ids)), "request identity reused")
    for sent, answered in zip(requested, received):
        request, response = sent["request"], answered["response"]
        require(all(request[key] == response[key] for key in ("session_id", "proposal_id", "request_id", "operation")), "response identity mismatch")
        require(response["status"] == "ok" and response["code"] == 0, "SDK stub returned an error")
        require(response["source"] == "mock_sdk" and response["api_called"] is False, "non-mock transport result")
        require(response["sdk_method_called"] is True, "real SDK method was not exercised")
        require(response["physical_motion_completed"] is False and response["audio_playback_completed"] is False, "physical output incorrectly claimed")
        require(not response["blocked_network_or_dds_attempts"], "network or DDS was attempted")
        require(answered["abandoned"] is False, "response was abandoned")
    echo_pause = human[0]["at"] - received[0]["at"]
    reply_pause = requested[2]["at"] - received[1]["at"]
    require(echo_pause >= received[0]["response"]["audio_duration_seconds"], "echo was confirmed before its pacing interval")
    require(reply_pause >= received[1]["response"]["audio_duration_seconds"], "gesture was sent before response audio pacing")
    hold_pause = requested[3]["at"] - received[2]["at"]
    if hold_pause is not None:
        require(hold_pause >= final["settings"]["hold_seconds"], "Pose released before its dwell")
    return {"signal": signal, "persona": persona, "passed": True, "operations": operations,
            "proposal_id": final["proposal_id"], "request_ids": ids,
            "echo_pacing_seconds": round(echo_pause, 3),
            "reply_pacing_seconds": round(reply_pause, 3),
            "hold_pacing_seconds": round(hold_pause, 3) if hold_pause is not None else None,
            "final_phase": final["phase"], "requests": [e["request"] for e in requested],
            "responses": [e["response"] for e in received]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/integration_smoke")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + 150.0
    baseline_threads = {t.ident for t in threading.enumerate()}
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "source": "mock_sdk", "robot_commands_sent": False, "live_dds_used": False,
              "camera_used": False, "audio_played": False, "simulator_used": False,
              "app_python": sys.executable, "sdk_python": str(SDK_PYTHON),
              "scope": "Synthetic observations -> real Session -> stdio worker -> real installed SDK methods -> memory stub; WAV bytes validated and loaded, no actual playback.",
              "cases": [], "limitations": ["No real camera classification accuracy test", "No DDS discovery, robot service or firmware check", "API responses and elapsed WAV durations do not prove physical audio/motion completion"]}
    bridge, session, all_events = None, None, []
    with (output / "events.jsonl").open("w", encoding="utf-8") as stream:
        def record(event):
            all_events.append(event)
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        try:
            require(SDK_PYTHON.is_file(), "existing SDK environment Python is missing")
            bridge = BridgeClient(SDK_PYTHON, mode="mock")
            ready = bridge.start(timeout=5)
            report["worker_ready"] = ready
            require(ready["mode"] == "mock" and ready["source"] == "mock_sdk", "worker is not offline")
            require(ready["robot_connected"] is False and ready["transport_initialized"] is False, "transport was initialized")
            require(not ready["blocked_network_or_dds_attempts"], "worker attempted DDS or a socket")
            for persona, signal in ((persona, signal) for persona in PERSONAS for signal in SIGNALS):
                if session is None or session.persona != persona:
                    if session is not None:
                        session.stop()
                        require(not bridge.snapshot()["alive"], "previous persona worker remained alive")
                        bridge = BridgeClient(SDK_PYTHON, mode="mock")
                        bridge.start()
                    session = Session(bridge, event_sink=record, voice_mode="wav_ja", confirm_timeout=10.0, persona=persona)
                session.observe("UNKNOWN", 1.0)
                time.sleep(.02)
                first_event = len(all_events)
                confirmed = False
                while time.monotonic() < deadline:
                    snapshot = session.observe(signal, 1.0)
                    if snapshot["can_confirm"] and not confirmed:
                        snapshot = session.respond(True, snapshot["proposal_id"])
                        confirmed = True
                    # A neutral observation clears gate suppression but keeps
                    # the previous workflow's terminal status on screen until
                    # the next proposal becomes stable.
                    if snapshot["phase"] == "completed" and confirmed:
                        report["cases"].append(check_case(signal, persona, all_events[first_event:], snapshot))
                        reviewed = session.record_result_review(True, snapshot["proposal_id"], simulated=True)
                        require(not reviewed["requires_result_review"], "result review did not unlock workflow")
                        break
                    if snapshot["phase"] in ("failed", "cancelled", "stopped"):
                        raise RuntimeError(f"{signal} ended in {snapshot['phase']}: {snapshot['message']}")
                    time.sleep(.02)
                else:
                    raise TimeoutError("integration smoke exceeded its 150-second work deadline")
            require(len(report["cases"]) == 2 * len(PERSONAS), "not all poses/personas completed")
            report["before_stop"] = session.snapshot()
            report["passed"] = True
        except BaseException as error:
            report["error"] = str(error)
            report["traceback"] = traceback.format_exc()
        finally:
            try:
                if session is not None:
                    report["after_stop"] = session.stop()
                elif bridge is not None:
                    bridge.close()
            except BaseException as error:
                report["passed"] = False
                report["cleanup_error"] = str(error)
            report["new_live_bridge_threads"] = [t.name for t in threading.enumerate()
                if t.ident not in baseline_threads and t.name.startswith("G1Bridge-")]
            if report["new_live_bridge_threads"] or (bridge and bridge.snapshot()["alive"]):
                report["passed"] = False
                report["cleanup_error"] = "SDK worker or reader threads did not exit"
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            report["events_recorded"] = len(all_events)
            (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]),
                      "elapsed_seconds": report["elapsed_seconds"], "result": str(output / "result.json"),
                      "error": report.get("error"), "cleanup_error": report.get("cleanup_error")}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
