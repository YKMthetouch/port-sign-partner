"""Validate all prepared speech assets and voice selection through SDK mock.

No live-mode option exists. This loads PCM into the installed SDK's in-memory
transport stub; it never opens a speaker, microphone, camera or DDS transport.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback
import wave

from bridge_client import BridgeClient
from desk_runtime import DeskRuntime, SDK_PYTHON
from dimos_adapter import DimosAdapter
from signal_catalog import AUDIO_CLIPS, audio_catalog, audio_clip_name, get_voice_options

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/voice_validation"
PCM_CHUNK_BYTES = 96000


def inspect_assets():
    definitions = audio_catalog()
    assert len(definitions) == len(AUDIO_CLIPS) == 108
    manifest = json.loads((ROOT / "assets/audio/manifest.json").read_text(encoding="utf-8-sig"))
    results = []
    for clip, item in sorted(definitions.items()):
        path = ROOT / "assets/audio" / item["file"]
        metadata = manifest["clips"][clip]
        assert item["file"] == metadata["file"] == clip + ".wav"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
        for field in ("text", "persona", "voice", "speech_rate", "credit", "signal", "phase"):
            assert metadata[field] == item[field], (clip, field)
        with wave.open(str(path), "rb") as sound:
            assert sound.getparams()[:3] == (1, 2, 16000) and sound.getcomptype() == "NONE"
            duration = sound.getnframes() / sound.getframerate()
            pcm = sound.readframes(sound.getnframes())
            assert len(pcm) == sound.getnframes() * 2
        assert 0 < duration <= 10
        assert abs(metadata["duration_seconds"] - duration) <= 1 / 16000
        results.append({"clip": clip, "passed": True, "voice": item["voice"],
                        "speech_rate": item["speech_rate"], "persona": item["persona"],
                        "signal": item["signal"], "phase": item["phase"],
                        "duration_seconds": duration, "pcm_bytes": len(pcm),
                        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                        "wav_sha256": metadata["sha256"]})
    assert all(item["available"] for item in get_voice_options())
    return results


def verify_chunked_pcm(response, asset):
    """Match every installed-SDK chunk to the source WAV's PCM, in order."""
    with wave.open(str(ROOT / "assets/audio" / (asset["clip"] + ".wav")), "rb") as sound:
        pcm = sound.readframes(sound.getnframes())
    full_hash = hashlib.sha256(pcm).hexdigest()
    assert len(pcm) == asset["pcm_bytes"] == response["audio_pcm_bytes"]
    assert full_hash == asset["pcm_sha256"] == response["audio_pcm_sha256"]
    expected_count = (len(pcm) + PCM_CHUNK_BYTES - 1) // PCM_CHUNK_BYTES
    chunks = response["audio_chunks"]
    assert len(chunks) == expected_count == response["audio_chunk_count"]
    stream_id = chunks[0]["stream_id"]
    assert isinstance(stream_id, str) and stream_id.isascii() and stream_id.isdigit()
    covered_bytes = 0
    reconstructed_hash = hashlib.sha256()
    for index, chunk in enumerate(chunks):
        offset = index * PCM_CHUNK_BYTES
        expected = pcm[offset:offset + PCM_CHUNK_BYTES]
        expected_hash = hashlib.sha256(expected).hexdigest()
        assert chunk["index"] == index and chunk["offset_bytes"] == offset
        assert 0 < chunk["pcm_bytes"] == len(expected) <= PCM_CHUNK_BYTES
        assert chunk["pcm_sha256"] == expected_hash
        assert chunk["code"] == 0 and chunk["api_id"] == 1003
        assert chunk["stream_id"] == stream_id
        details = chunk["request_details"]
        assert details["service"] == "voice" and details["api_id"] == 1003
        assert details["binary_bytes"] == len(expected)
        assert details["binary_sha256"] == expected_hash
        assert details["parameter"] == {"app_name": "gesture_lab", "stream_id": stream_id}
        covered_bytes += len(expected)
        reconstructed_hash.update(expected)
    assert covered_bytes == len(pcm) and reconstructed_hash.hexdigest() == full_hash
    assert response["request_details"] == chunks[-1]["request_details"]
    assert abs(response["audio_duration_seconds"] - asset["duration_seconds"]) <= 1 / 16000
    return len(chunks)


def check_all_sdk_clips(assets):
    bridge = BridgeClient(SDK_PYTHON, mode="mock")
    try:
        ready = bridge.start()
        assert not ready["transport_initialized"] and not ready["robot_connected"]
        chunk_requests = 0
        stream_ids = set()
        for index, item in enumerate(assets):
            now = time.monotonic()
            request = {"version": 1, "session_id": "voice-validation",
                       "proposal_id": "assets", "request_id": f"voice-{index:03d}",
                       "operation": "play_audio", "payload": {"clip": item["clip"]},
                       "expires_at": now + 3}
            bridge.submit(request)
            response = None
            while time.monotonic() < now + 4:
                values = bridge.poll()
                if values:
                    assert len(values) == 1
                    response = values[0]
                    break
                time.sleep(.005)
            assert response is not None, item["clip"]
            assert response["request_id"] == request["request_id"]
            assert response["status"] == "ok" and response["code"] == 0
            assert response["source"] == "mock_sdk" and not response["api_called"]
            assert response["sdk_method_called"] and not response["blocked_network_or_dds_attempts"]
            chunk_count = verify_chunked_pcm(response, item)
            stream_id = response["audio_chunks"][0]["stream_id"]
            assert stream_id not in stream_ids
            stream_ids.add(stream_id)
            chunk_requests += chunk_count
            item["sdk_pcm_verified"] = True
            item["sdk_chunk_count"] = chunk_count
        return {"passed": True, "clips": len(assets), "api_id": 1003,
                "sdk_audio_chunk_requests": chunk_requests, "max_chunk_bytes": PCM_CHUNK_BYTES,
                "numeric_unique_stream_ids": True, "chunk_order_and_content_verified": True,
                "wav_headers_excluded_from_pcm": True, "actual_playback": False}
    finally:
        bridge.close()
        assert not bridge.snapshot()["alive"]


def exercise_selection(persona, voice, rate, signal, asset_map):
    runtime = DeskRuntime(mode="mock", run_dir=OUT / (voice + "_" + rate))
    adapter = DimosAdapter(runtime)

    def human(action, **fields):
        runtime.view_heartbeat()
        return runtime.action({"action": action, "session_id": runtime.snapshot()["session_id"], **fields})

    def until(condition, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            runtime.view_heartbeat()
            state = runtime.snapshot()
            if condition(state):
                return state
            assert state["phase"] != "failed", state["message"]
            time.sleep(.03)
        raise AssertionError("Voice workflow did not reach expected state: " + state["phase"])

    try:
        initial = runtime.snapshot()
        plan = adapter.call_tool("propose_port_task", {"session_id": initial["session_id"],
            "task": "handsign_support", "persona": persona, "voice": voice,
            "speech_rate": rate, "signals": [signal], "instruction": "指定した人格・声・速さで合図支援を準備"})["task_plan"]
        assert runtime.snapshot()["persona"] == "standard"
        accepted = human("task_accept", plan_id=plan["plan_id"])
        assert accepted["desk"]["input_source"] == "idle" and runtime._camera is None
        assert (accepted["persona"], accepted["voice"], accepted["speech_rate"]) == (persona, voice, rate)
        assert accepted["task_settings"]["voice"] == voice and accepted["task_settings"]["speech_rate"] == rate
        human("demo", label=signal)
        pending = until(lambda state: state["can_confirm"])
        confirmation_window = pending["proposal"]["deadline"] - pending["now"]
        assert confirmation_window >= 5
        human("confirm", proposal_id=pending["proposal_id"])
        completed = until(lambda state: state["requires_result_review"])
        human("result_review", proposal_id=completed["proposal_id"], accepted=True)
        runtime.close()
        events = [json.loads(line) for line in runtime.log_file.read_text(encoding="utf-8").splitlines()]
        requests = [event["request"] for event in events if event["kind"] == "request_sent"]
        responses = [event["response"] for event in events if event["kind"] == "response_received"]
        expected = [audio_clip_name(signal, phase, persona, voice, rate) for phase in ("echo", "confirmed")]
        assert [item["operation"] for item in requests] == ["play_audio", "play_audio", "gesture", "release"]
        assert [item["payload"]["clip"] for item in requests[:2]] == expected
        audio_chunk_requests = 0
        for response, clip in zip(responses[:2], expected):
            asset = asset_map[clip]
            assert response["audio_clip"] == clip
            audio_chunk_requests += verify_chunked_pcm(response, asset)
        assert all(response["status"] == "ok" and not response["api_called"]
                   and not response["blocked_network_or_dds_attempts"] for response in responses)
        return {"passed": True, "persona": persona, "voice": voice, "speech_rate": rate,
                "signal": signal, "audio_clips": expected, "sdk_requests": len(requests),
                "sdk_audio_chunk_requests": audio_chunk_requests,
                "sdk_physical_requests": audio_chunk_requests + len(requests) - len(expected),
                "human_confirmation_window_seconds": round(confirmation_window, 3),
                "human_result_review_simulated": True, "log": str(runtime.log_file)}
    finally:
        runtime.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "robot_commands_sent": False, "live_dds_used": False, "audio_played": False,
              "camera_used": False, "llm_used": False, "network_used": False,
              "scope": "108 local WAVs and installed SDK PCM construction; two synthetic human-reviewed voice selections through the production task/runtime/Session"}
    try:
        assets = inspect_assets()
        report["assets"] = assets
        report["sdk_assets"] = check_all_sdk_clips(assets)
        index = {item["clip"]: item for item in assets}
        report["flows"] = [exercise_selection("gentle", "metan", "slow", "CALL", index),
                           exercise_selection("kansai", "zundamon", "fast", "DONE", index)]
        worst = max((item for item in assets if item["phase"] == "echo"), key=lambda item: item["duration_seconds"])
        report["confirmation_pacing"] = {"slowest_echo_clip": worst["clip"],
            "slowest_echo_seconds": worst["duration_seconds"], "configured_confirm_seconds": 15,
            "remaining_with_two_second_ack_delay": round(15 - 2 - worst["duration_seconds"], 3),
            "logical_rpc_timeout_seconds": 3,
            "remaining_with_three_second_transfer_budget": round(15 - 3 - worst["duration_seconds"], 3),
            "observation_timeout_seconds": .5, "note": "Intervals are application pacing, not observed physical playback completion."}
        report["passed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "asset_count": len(report.get("assets", [])),
                      "flows": report.get("flows", []), "confirmation_pacing": report.get("confirmation_pacing"),
                      "elapsed_seconds": report["elapsed_seconds"], "error": report.get("error")}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
