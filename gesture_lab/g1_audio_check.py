"""G1 speaker check: one English TTS phrase and one existing Japanese PCM clip.

Explicit local wired IP is required. Does not change volume or move the robot.
Run with the installed SDK Python in a bounded child process.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import time
import wave
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-address", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
              "interface_address": str(args.interface_address), "volume_changed": False,
              "motion_commands_sent": False, "low_level_api_used": False,
              "audible_playback_observed": False, "calls": [], "passed": False}

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        assets = Path(__file__).resolve().parent / "assets/audio"
        entry = json.loads((assets / "manifest.json").read_text(encoding="utf-8-sig"))["clips"]["call_confirmed"]
        wav_path = assets / "call_confirmed.wav"
        if hashlib.sha256(wav_path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Audio does not match the reviewed manifest")
        with wave.open(str(wav_path), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
                raise ValueError("Expected 16 kHz mono 16-bit PCM WAV")
            pcm = wav.readframes(wav.getnframes())
            duration = wav.getnframes() / 16000
        if not 0 < len(pcm) <= 96000:
            raise ValueError("Clip must fit one official-example-sized PCM chunk")
        report["japanese_clip"] = {"text": entry["text"], "duration_seconds": duration,
                                   "pcm_bytes": len(pcm), "sha256": entry["sha256"]}
        import unitree_sdk2py.core.channel as channel
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        config = ET.fromstring(channel.ChannelConfigHasInterface)
        interface = config.find(".//NetworkInterface")
        interface.attrib.pop("name", None)
        interface.set("address", str(args.interface_address))
        config.find(".//OutputFile").text = str(output.parent / "dds.log")
        channel.ChannelConfigHasInterface = ET.tostring(config, encoding="unicode")
        channel.ChannelFactoryInitialize(0, "explicit-local-address")
        client = AudioClient()
        client.SetTimeout(3.0)
        client.Init()
        time.sleep(6.0)
        app_name = "gesture_lab_audio_check"
        original = client._Call

        def log_call(api_id, parameter):
            if api_id not in (1001, 1004, 1005):
                raise ValueError("Unexpected audio operation")
            entry = {"api_id": api_id, "parameter": json.loads(parameter)}
            report["calls"].append(entry)
            save()
            result = original(api_id, parameter)
            entry["code"] = result[0]
            save()
            return result

        client._Call = log_call
        report["volume_before"] = client.GetVolume()
        save()
        if report["volume_before"][0] != 0:
            raise RuntimeError("Volume getter failed; no audio trial sent")
        client.tts_index = 1  # Installed SDK doubles this field; the wire index is 2.
        phrase = "This is a G1 audio connection test."
        report["english_text"] = phrase
        report["english_tts_code"] = client.TtsMaker(phrase, 1)
        save()
        print("English TTS API result:", report["english_tts_code"], flush=True)
        time.sleep(8.0)
        stream_id = str(int(time.time() * 1000))
        report["pcm_request"] = {"api_id": 1003, "app_name": app_name, "stream_id": stream_id}
        save()
        try:
            code, data = client.PlayStream(app_name, stream_id, pcm)
            report["japanese_pcm_code"] = code
            save()
            print("Japanese PCM API result:", code, flush=True)
            time.sleep(duration + 1.0)
        finally:
            # PlayStop always returns zero in this SDK. log_call records its
            # actual RPC response so it is not mistaken for a successful stop.
            client.PlayStop(app_name)
        report["volume_after"] = client.GetVolume()
        report["passed"] = report["english_tts_code"] == 0 and report["japanese_pcm_code"] == 0
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps({"passed": report["passed"], "report": str(output), "error": report.get("error")}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
