"""Synthetic Japanese speech -> offline ASR -> strict parser, without a mic.

Required cases use explicit recommended phrases. Short forms are separately
reported diagnostics and never silently corrected to canonical commands.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import random
import struct
import subprocess
import time
import wave

from intent_commands import COMMAND_CATALOG, parse_instruction
from speech_input import LocalSpeechInput, RECOMMENDED_PHRASES

ROOT = Path(__file__).resolve().parent
NEGATIVE_PHRASES = {
    "NEGATED_HOIST": "巻き上げないでください", "NEGATED_STOP": "停止しないでください",
    "NEGATED_EMERGENCY": "緊急停止しないでください", "UNRELATED": "今日はいい天気です",
    "AMBIGUOUS": "右へ移動して左へ移動してください", "QUESTION": "停止できますか",
    "CONDITIONAL": "危険なら停止してください", "NEGATED_ALTERNATIVE": "右ではなく左へ移動してください",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("auto", "faster_whisper_small", "windows_speech"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/multimodal_prep/speech_selftest_v2")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for key, text in RECOMMENDED_PHRASES.items():
        catalog[key] = {"file": key.lower() + ".wav", "text": text, "expected_intent": key, "required": True}
    for key, text in NEGATIVE_PHRASES.items():
        catalog[key] = {"file": key.lower() + ".wav", "text": text, "expected_intent": None, "required": True}
    for key, item in COMMAND_CATALOG.items():
        catalog["SHORT_" + key] = {"file": "short_" + key.lower() + ".wav", "text": item["example_utterance"],
                                    "expected_intent": key, "required": False}
    for definition in catalog.values():
        definition.update(voice="haruka", speech_rate="normal")
    fixture_catalog = output / "fixtures.json"
    fixture_catalog.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "prepare_command_audio.ps1"),
                    "-CatalogPath", str(fixture_catalog), "-AudioDir", str(output)],
                   check=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), capture_output=True)
    for key in ("SILENCE", "NOISE"):
        generator = random.Random(42)
        pcm = bytes(32000) if key == "SILENCE" else b"".join(struct.pack("<h", generator.randint(-2000, 2000)) for _ in range(16000))
        file = key.lower() + ".wav"
        with wave.open(str(output / file), "wb") as sound:
            sound.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            sound.writeframes(pcm)
        catalog[key] = {"file": file, "text": None, "expected_intent": None, "required": True}
    recognizer = LocalSpeechInput(engine=args.engine)
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "source": "Synthetic Haruka speech and generated noise/silence; not human microphone or field accuracy",
              "microphone_opened": False, "audio_played": False, "robot_commands_sent": False, "network_used": False,
              "engine": recognizer.status(), "recommended_phrases": RECOMMENDED_PHRASES, "cases": []}
    for key, definition in catalog.items():
        case = {"case": key, "expected_intent": definition["expected_intent"], "source_text": definition["text"],
                "required": definition["required"]}
        with wave.open(str(output / definition["file"]), "rb") as sound:
            pcm = sound.readframes(sound.getnframes())
        started = time.monotonic()
        try:
            result = recognizer.transcribe(pcm)
            parsed = parse_instruction(result["text"])
            case.update(transcript=result["text"], confidence=result["confidence"], parsed=parsed,
                        confidence_kind=result.get("confidence_kind"))
            case["passed"] = (parsed["intent"] == definition["expected_intent"] if definition["expected_intent"] else parsed["status"] == "rejected")
        except ValueError as error:
            case.update(error=str(error), rejection=True, passed=definition["expected_intent"] is None)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            case.update(error=str(error), engine_error=True, passed=False)
        case["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["cases"].append(case)
        report["passed"] = all(item["passed"] for item in report["cases"] if item["required"])
        (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(case, ensure_ascii=True), flush=True)
    report["required_passed"] = sum(item["passed"] for item in report["cases"] if item["required"])
    report["required_total"] = sum(item["required"] for item in report["cases"])
    report["short_form_diagnostic_passed"] = sum(item["passed"] for item in report["cases"] if not item["required"])
    report["short_form_diagnostic_total"] = sum(not item["required"] for item in report["cases"])
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
