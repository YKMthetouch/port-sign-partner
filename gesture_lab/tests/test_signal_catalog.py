"""Pose mapping and shipped fixed WAV consistency; no playback or connection."""
import hashlib
import json
from pathlib import Path
import unittest
import wave

from signal_catalog import (AUDIO_CLIPS, PERSONAS, SIGNAL_CATALOG, audio_catalog,
                            audio_clip_name, get_personas, get_signal_catalog, speech_text)


class SignalCatalogTests(unittest.TestCase):
    def test_executable_poses_match_reviewed_registered_actions(self):
        enabled = {signal: (item["arm_action"], item["arm_action_id"])
                   for signal, item in SIGNAL_CATALOG.items() if item["enabled"]}
        self.assertEqual(enabled, {"CALL": ("right hand up", 23), "DONE": ("hands up", 15)})
        self.assertTrue(all(SIGNAL_CATALOG[signal]["requires_release"] for signal in enabled))
        self.assertFalse(SIGNAL_CATALOG["HOLD"]["enabled"])
        self.assertIsNone(SIGNAL_CATALOG["HOLD"]["arm_action"])
        with self.assertRaises(ValueError):
            audio_clip_name("HOLD", "echo")

    def test_catalog_snapshots_cannot_change_the_shared_definitions(self):
        get_signal_catalog()[0]["enabled"] = False
        get_personas()[0]["name_ja"] = "changed"
        self.assertTrue(SIGNAL_CATALOG["CALL"]["enabled"])
        self.assertNotEqual(PERSONAS["standard"]["name_ja"], "changed")

    def test_fixed_persona_phrases_and_all_shipped_wavs_match_exactly(self):
        root = Path(__file__).resolve().parents[1] / "assets" / "audio"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
        catalog = audio_catalog()
        self.assertEqual(set(catalog), AUDIO_CLIPS)
        self.assertEqual(len(AUDIO_CLIPS), 108)
        self.assertTrue({"call_echo", "call_confirmed", "hold_echo", "hold_confirmed",
                         "done_echo", "done_confirmed"} <= set(manifest["clips"]))
        for name, definition in catalog.items():
            with self.subTest(clip=name):
                clip = manifest["clips"][name]
                self.assertEqual({key: clip[key] for key in definition}, definition)
                self.assertEqual(clip["text"], speech_text(clip["signal"], clip["phase"], clip["persona"]))
                data = (root / clip["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), clip["sha256"])
                with wave.open(str(root / clip["file"]), "rb") as wav:
                    self.assertEqual(wav.getparams()[:3], (1, 2, 16000))
                    self.assertEqual(wav.getcomptype(), "NONE")
                    duration = wav.getnframes() / wav.getframerate()
                self.assertGreater(duration, 0)
                self.assertLessEqual(duration, 10)
                self.assertEqual(duration, clip["duration_seconds"])


if __name__ == "__main__":
    unittest.main()
