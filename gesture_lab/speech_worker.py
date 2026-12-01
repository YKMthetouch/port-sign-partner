"""Offline CPU Japanese ASR for an existing bounded WAV; never opens a mic."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    def deny_network(event, details):
        if event in {"socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}:
            raise RuntimeError("Offline speech worker forbids network access")
    sys.addaudithook(deny_network)
    required = [args.model_dir / name for name in ("model.bin", "config.json", "tokenizer.json")]
    if not all(path.is_file() for path in required):
        raise ValueError("Local speech model is not prepared; runtime downloads are disabled")
    import numpy as np
    from faster_whisper import WhisperModel
    if args.probe:
        import ctranslate2
        print(json.dumps({"available": "int8" in ctranslate2.get_supported_compute_types("cpu"),
                          "engine": "faster_whisper_small", "language": "ja-JP", "local_only": True,
                          "device": "cpu", "compute_type": "int8", "network_used": False}))
        return 0
    if args.input is None:
        raise ValueError("A local input WAV is required")
    with wave.open(str(args.input), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 16000) or stream.getcomptype() != "NONE" or not 1600 <= stream.getnframes() <= 160000:
            raise ValueError("Input must be 0.1..10 seconds of 16 kHz mono PCM16")
        pcm = stream.readframes(stream.getnframes())
        if len(pcm) != stream.getnframes() * 2:
            raise ValueError("Truncated PCM input")
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(audio * audio)))
    result = {"text": "", "confidence": 0.0, "engine": "faster_whisper_small", "language": "ja-JP",
              "local_only": True, "device": "cpu", "compute_type": "int8", "network_used": False,
              "microphone_opened": False, "confidence_kind": "minimum_segment_geometric_token_score",
              "confidence_is_calibrated_probability": False, "rms": rms,
              "prompt_or_forced_command_grammar": False, "speech_seconds": 0.0}
    if rms < .001:
        result["rejection_reason"] = "silence_or_too_quiet"
    else:
        model = WhisperModel(str(args.model_dir.resolve()), device="cpu", compute_type="int8",
                             cpu_threads=4, num_workers=1, local_files_only=True)
        segments, info = model.transcribe(audio, language="ja", beam_size=5, temperature=0,
            condition_on_previous_text=False, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 200},
            no_speech_threshold=.6, log_prob_threshold=-1.0, compression_ratio_threshold=2.4)
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        scores = [float(segment.avg_logprob) for segment in segments]
        confidence = min(1.0, math.exp(min(scores))) if scores and all(math.isfinite(score) for score in scores) else 0.0
        result.update(text=text, confidence=confidence, segment_log_probabilities=scores,
                      speech_seconds=float(info.duration_after_vad), segment_count=len(segments))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
