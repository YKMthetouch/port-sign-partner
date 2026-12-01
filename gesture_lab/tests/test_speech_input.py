"""Audio boundary checks; mock ASR process, no microphone/network/hardware."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

from speech_input import LocalSpeechInput, MAX_PCM_BYTES, MIN_CONFIDENCE, validate_audio_request


class SpeechInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Path(self.temp.name)
        for name in ("model.bin", "config.json", "tokenizer.json"):
            (self.model / name).write_bytes(b"test-only")
        self.pcm = b"\x10\x00" * 1600
        self.calls = []
        self.wav_paths = []
        self.result = {"text": "停止しないでください", "confidence": .8,
                       "engine": "faster_whisper_small", "local_only": True}

    def runner(self, command, **options):
        self.calls.append(command)
        if "--probe" in command:
            value = {"available": True, "engine": "faster_whisper_small", "local_only": True}
        else:
            path = Path(command[command.index("--input") + 1])
            self.wav_paths.append(path)
            self.assertTrue(path.is_file())
            self.assertNotIn("--grammar", command)
            self.assertFalse((path.parent / "phrases.json").exists())
            with wave.open(str(path), "rb") as stream:
                self.assertEqual(stream.getparams()[:3], (1, 2, 16000))
                self.assertEqual(stream.readframes(stream.getnframes()), self.pcm)
            value = self.result
        return SimpleNamespace(returncode=0, stdout=json.dumps(value))

    def engine(self, runner=None):
        return LocalSpeechInput(runner=runner or self.runner, python_path=sys.executable, model_dir=self.model)

    def test_default_is_local_model_and_transcript_is_not_rewritten_to_a_command(self):
        engine = self.engine()
        state = engine.status()
        self.assertEqual(state["engine"], "faster_whisper_small")
        self.assertTrue(state["local_only"])
        self.assertEqual(len(state["recommended_phrases"]), 7)
        result = engine.transcribe(self.pcm)
        self.assertEqual(result["text"], "停止しないでください")
        self.assertFalse(result["confidence_is_calibrated_probability"])
        self.assertFalse(self.wav_paths[-1].exists())
        self.assertEqual(len(self.calls), 2)

    def test_low_confidence_empty_and_invalid_results_are_not_accepted(self):
        for patch in ({"confidence": MIN_CONFIDENCE - .01}, {"text": ""}, {"confidence": float("nan")},
                      {"confidence": True}, {"engine": "unknown"}, {"local_only": False}, {"text": "x" * 501}):
            with self.subTest(patch=patch):
                self.result = {"text": "停止", "confidence": .8, "engine": "faster_whisper_small", "local_only": True, **patch}
                engine = self.engine()
                with self.assertRaises((ValueError, RuntimeError)):
                    engine.transcribe(self.pcm)
                self.assertFalse(engine._lock.locked())
                self.assertFalse(self.wav_paths[-1].exists())

    def test_missing_model_does_not_fall_back_to_windows_or_download(self):
        (self.model / "model.bin").unlink()
        engine = self.engine()
        self.assertFalse(engine.status()["available"])
        with self.assertRaises(RuntimeError):
            engine.transcribe(self.pcm)
        self.assertEqual(self.calls, [])

    def test_bad_pcm_is_rejected_before_process_or_status_probe(self):
        engine = self.engine()
        for pcm in (b"", b"x", bytes(MAX_PCM_BYTES + 2), "audio", bytearray(3200)):
            with self.subTest(length=len(pcm)), self.assertRaises(ValueError):
                engine.transcribe(pcm)
        self.assertEqual(self.calls, [])

    def test_second_inflight_request_is_rejected_and_process_failure_releases_lock(self):
        engine = self.engine()
        engine.status()
        engine._lock.acquire()
        with self.assertRaises(RuntimeError):
            engine.transcribe(self.pcm)
        engine._lock.release()
        def fail(command, **options):
            if "--probe" in command:
                return self.runner(command, **options)
            self.wav_paths.append(Path(command[command.index("--input") + 1]))
            raise subprocess.TimeoutExpired(command, options["timeout"])
        engine = self.engine(fail)
        with self.assertRaises(RuntimeError):
            engine.transcribe(self.pcm)
        self.assertFalse(engine._lock.locked())
        self.assertFalse(self.wav_paths[-1].exists())

    def test_http_audio_schema_length_rate_and_encoding_guards(self):
        value = {"session_id": "session", "utterance_id": "voice-1", "sample_rate": 16000,
                 "pcm_base64": base64.b64encode(self.pcm).decode("ascii")}
        self.assertEqual(validate_audio_request(value), self.pcm)
        for patch in ({"sample_rate": 44100}, {"sample_rate": True}, {"pcm_base64": "%%%"},
                      {"session_id": "bad id"}, {"extra": "ignored"}, {"pcm_base64": base64.b64encode(b"x").decode("ascii")}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_audio_request({**value, **patch})


if __name__ == "__main__":
    unittest.main()
