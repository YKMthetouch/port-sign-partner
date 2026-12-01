"""Reviewed pose-imitation demo definitions and fixed personality phrases.

CALL/DONE are compatibility labels for recognition, not crane or machinery
operating signals. HOLD is visible as a T pose but has no approved matching
registered G1 action, so it must never become an executable proposal.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import wave


SIGNAL_CATALOG = {
    "CALL": {"signal": "CALL", "name_ja": "右腕上げ", "pose_ja": "右腕を上げ、左腕を下げる",
             "enabled": True, "arm_action": "right hand up", "arm_action_id": 23,
             "requires_release": True, "disabled_reason": None},
    "DONE": {"signal": "DONE", "name_ja": "両腕上げ", "pose_ja": "両腕を上げる",
             "enabled": True, "arm_action": "hands up", "arm_action_id": 15,
             "requires_release": True, "disabled_reason": None},
    "HOLD": {"signal": "HOLD", "name_ja": "T字姿勢", "pose_ja": "両腕を左右へ水平に伸ばす",
             "enabled": False, "arm_action": None, "arm_action_id": None,
             "requires_release": False, "disabled_reason": "一致する登録動作が未確認のため、認識表示のみ"},
}

PERSONAS = {
    "standard": {"id": "standard", "name_ja": "標準", "description": "落ち着いた丁寧な案内"},
    "gentle": {"id": "gentle", "name_ja": "やわらか", "description": "親しみやすく、やわらかい案内"},
    "kansai": {"id": "kansai", "name_ja": "関西弁", "description": "関西弁の言い回しによる案内。声は別に選べます"},
}

DEFAULT_VOICE = "metan"

VOICES = {
    "haruka": {"id": "haruka", "name_ja": "はるか（Windows）", "credit": "Microsoft Haruka Desktop", "speaker_id": None},
    "metan": {"id": "metan", "name_ja": "四国めたん", "credit": "VOICEVOX:四国めたん", "speaker_id": 2},
    "zundamon": {"id": "zundamon", "name_ja": "ずんだもん", "credit": "VOICEVOX:ずんだもん", "speaker_id": 3},
}
SPEECH_RATES = {
    "normal": {"id": "normal", "name_ja": "ふつう", "scale": 1.0},
    "slow": {"id": "slow", "name_ja": "ゆっくり", "scale": .9},
    "fast": {"id": "fast", "name_ja": "はやめ", "scale": 1.15},
}

_PHRASES = {
    "standard": {
        "CALL": {"echo": "右腕を上げる合図ですね。そのままお待ちください。",
                 "confirmed": "右腕の合図を確認しました。作業を開始します。"},
        "DONE": {"echo": "両腕を上げる合図ですね。そのままお待ちください。",
                 "confirmed": "両腕の合図を確認しました。作業を開始します。"},
    },
    "gentle": {
        "CALL": {"echo": "右腕を上げる合図だね。そのまま待っていてね。",
                 "confirmed": "右腕の合図だね。いっしょに作業を始めよう。"},
        "DONE": {"echo": "両腕を上げる合図だね。そのまま待っていてね。",
                 "confirmed": "両腕の合図だね。いっしょに作業を始めよう。"},
    },
    "kansai": {
        "CALL": {"echo": "右腕を上げる合図やね。そのまま待っててな。",
                 "confirmed": "右腕の合図、確認したで。ほな、作業を始めるで。"},
        "DONE": {"echo": "両腕を上げる合図やね。そのまま待っててな。",
                 "confirmed": "両腕の合図、確認したで。ほな、作業を始めるで。"},
    },
}


def get_signal_catalog():
    return deepcopy(list(SIGNAL_CATALOG.values()))


def get_personas():
    return deepcopy(list(PERSONAS.values()))


def speech_text(signal, phase, persona="standard"):
    try:
        return _PHRASES[persona][signal][phase]
    except (KeyError, TypeError) as error:
        raise ValueError("Unsupported signal, phrase phase or persona") from error


def audio_clip_name(signal, phase, persona="standard", voice="haruka", speech_rate="normal"):
    speech_text(signal, phase, persona)  # Validate before constructing any path.
    if not isinstance(voice, str) or voice not in VOICES or not isinstance(speech_rate, str) or speech_rate not in SPEECH_RATES:
        raise ValueError("Unsupported voice or speech rate")
    base = f"pose_{persona}_{signal.lower()}_{phase}"
    return base if (voice, speech_rate) == ("haruka", "normal") else f"{base}_{voice}_{speech_rate}"


def audio_catalog():
    return {audio_clip_name(signal, phase, persona, voice, rate): {
                "file": audio_clip_name(signal, phase, persona, voice, rate) + ".wav",
                "text": speech_text(signal, phase, persona),
                "signal": signal, "phase": phase, "persona": persona,
                "voice": voice, "speech_rate": rate, "speed_scale": SPEECH_RATES[rate]["scale"],
                "credit": VOICES[voice]["credit"]}
            for voice in VOICES for rate in SPEECH_RATES
            for persona in PERSONAS for signal in ("CALL", "DONE") for phase in ("echo", "confirmed")}


AUDIO_CLIPS = frozenset(audio_catalog())


def get_voice_options():
    audio_dir = Path(__file__).resolve().parent / "assets/audio"
    return [{**deepcopy(info), "available": all((audio_dir / item["file"]).is_file()
                for item in audio_catalog().values() if item["voice"] == voice)}
            for voice, info in VOICES.items()]


def get_speech_rates():
    return deepcopy(list(SPEECH_RATES.values()))


def english_speech_text(signal, phase):
    if signal not in ("CALL", "DONE") or phase not in ("echo", "confirmed"):
        raise ValueError("Unsupported executable signal or phrase phase")
    pose = "your right arm" if signal == "CALL" else "both arms"
    return (f"You raised {pose}. Please wait a moment."
            if phase == "echo" else "Signal confirmed. I will mirror your pose and begin the demonstration.")


def finalize_manifest(audio_dir):
    """Merge fixed generated clips with existing legacy clips; validate WAVs."""
    audio_dir = Path(audio_dir)
    path = audio_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    clips = manifest.setdefault("clips", {})
    for name, definition in audio_catalog().items():
        wav_path = audio_dir / definition["file"]
        if not wav_path.is_file():
            continue  # Unprepared voices are disabled in get_voice_options().
        data = wav_path.read_bytes()
        with wave.open(str(wav_path), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
                raise ValueError(f"Invalid audio format: {name}")
            duration = wav.getnframes() / wav.getframerate()
            if not 0 < duration <= 10:
                raise ValueError(f"Audio duration must be at most ten seconds: {name}")
        clips[name] = {**definition, "sha256": hashlib.sha256(data).hexdigest(), "duration_seconds": duration}
    manifest.update(format={"sample_rate": 16000, "channels": 1, "sample_width": 2},
                    generator="Windows System.Speech and VOICEVOX CORE (see per-clip credit)",
                    pose_catalog_version=2)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-audio-catalog", type=Path)
    parser.add_argument("--finalize-audio-dir", type=Path)
    parser.add_argument("--voice", choices=tuple(VOICES))
    args = parser.parse_args()
    if args.write_audio_catalog:
        catalog = {key: value for key, value in audio_catalog().items() if args.voice is None or value["voice"] == args.voice}
        args.write_audio_catalog.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.finalize_audio_dir:
        manifest = finalize_manifest(args.finalize_audio_dir)
        print(json.dumps({"pose_clips": len(AUDIO_CLIPS), "total_clips": len(manifest["clips"])}))
