"""Generate reviewed fixed demo phrases on CPU; never play or transmit audio.

Run using the dedicated Python 3.12 voicevox environment, not the SDK or camera
environment. The official engine produces 24 kHz PCM; audioop converts it to
the G1's tested 16 kHz format. This module has no robot dependency.
"""
from __future__ import annotations

import argparse
import audioop
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import wave

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "gesture_lab"))
from signal_catalog import VOICES, audio_catalog, finalize_manifest


def mono_16k(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as sound:
        if sound.getnchannels() != 1 or sound.getsampwidth() != 2 or sound.getcomptype() != "NONE":
            raise ValueError("VOICEVOX output must be 16-bit mono PCM")
        rate = sound.getframerate()
        pcm = sound.readframes(sound.getnframes())
    if rate != 16000:
        pcm, _ = audioop.ratecv(pcm, 2, 1, rate, 16000, None)
    if not pcm or audioop.max(pcm, 2) == 0:
        raise ValueError("Synthesizer produced silent audio")
    if len(pcm) / 32000 > 10:
        raise ValueError("Audio is longer than ten seconds")
    result = io.BytesIO()
    with wave.open(result, "wb") as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        sound.writeframes(pcm)
    return result.getvalue(), len(pcm) / 32000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=ROOT / ".runtime/core")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "gesture_lab/assets/audio")
    parser.add_argument("--clips", nargs="+", help="Regenerate only these reviewed catalog clip names")
    parser.add_argument("--report", type=Path, default=ROOT / "generation.json")
    parser.add_argument("--command-catalog", action="store_true", help="Generate the fixed crane command and warning announcements")
    args = parser.parse_args()
    if args.command_catalog:
        from command_audio import command_audio_catalog
        definitions = {name: item for name, item in command_audio_catalog().items() if item["voice"] != "haruka"}
    else:
        definitions = {name: item for name, item in audio_catalog().items() if item["voice"] != "haruka"}
    if args.clips:
        unknown = set(args.clips) - definitions.keys()
        if unknown:
            parser.error("Unknown VOICEVOX catalog clips: " + ", ".join(sorted(unknown)))
        definitions = {name: item for name, item in definitions.items() if name in args.clips}
    from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile
    began = time.monotonic()
    ort_file = args.core / "onnxruntime/lib/voicevox_onnxruntime.dll"
    model_file = args.core / "models/vvms/0.vvm"
    ort = Onnxruntime.load_once(filename=str(ort_file.resolve()))
    analyzer = OpenJtalk(args.core / "dict/open_jtalk_dic_utf_8-1.11")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
        "engine": "VOICEVOX CORE 0.17.1", "model_version": "0.17.1", "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "onnxruntime_sha256": hashlib.sha256(ort_file.read_bytes()).hexdigest(),
        "cpu_only": True, "audio_played": False, "robot_commands_sent": False,
        "credits": [VOICES[name]["credit"] for name in ("metan", "zundamon")],
        "requested_clip_count": len(definitions), "clips": []}
    args.output.mkdir(parents=True, exist_ok=True)
    with Synthesizer(ort, analyzer, acceleration_mode="CPU", cpu_num_threads=4) as synth:
        with VoiceModelFile.open(model_file) as model:
            synth.load_voice_model(model)
        if synth.is_gpu_mode:
            raise RuntimeError("CPU-only generation was requested")
        for name, definition in definitions.items():
            style = VOICES[definition["voice"]]["speaker_id"]
            query = synth.create_audio_query(definition["text"], style)
            query.speed_scale = 1.1 * definition["speed_scale"]
            query.output_sampling_rate = 24000
            query.output_stereo = False
            query.validate()
            data, duration = mono_16k(synth.synthesis(query, style))
            (args.output / definition["file"]).write_bytes(data)
            report["clips"].append({"clip": name, "duration_seconds": duration,
                                     "sha256": hashlib.sha256(data).hexdigest()})
            if len(report["clips"]) % 12 == 0:
                print(json.dumps({"generated": len(report["clips"]), "total": len(definitions)}), flush=True)
    if not args.command_catalog:
        finalize_manifest(args.output)
    report.update(passed=len(report["clips"]) == len(definitions), elapsed_seconds=round(time.monotonic() - began, 3))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "generated": len(report["clips"]), "seconds": report["elapsed_seconds"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
