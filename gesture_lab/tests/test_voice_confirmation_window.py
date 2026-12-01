"""The slowest prepared echo leaves time for a human without weakening freshness."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from desk_runtime import DeskRuntime
from session import Session
from signal_catalog import audio_catalog
from test_desk_runtime import FakeBridge as RuntimeBridge
from test_session import FakeBridge

ROOT = Path(__file__).resolve().parents[1]


class VoiceConfirmationWindowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        with patch("desk_runtime.BridgeClient", RuntimeBridge):
            runtime = DeskRuntime(run_dir=self.temp.name)
            try:
                self.confirm_seconds = runtime._session.gate.confirm_timeout
            finally:
                runtime.close()
        self.assertEqual(self.confirm_seconds, 15)
        choices = []
        for name, item in audio_catalog().items():
            if item["phase"] != "echo":
                continue
            with wave.open(str(ROOT / "assets/audio" / item["file"]), "rb") as sound:
                choices.append((sound.getnframes() / sound.getframerate(), name, item))
        self.duration, self.clip, self.definition = max(choices, key=lambda row: row[0])

    def ready_after_slow_echo(self):
        bridge = FakeBridge()
        item = self.definition
        session = Session(bridge, stable_seconds=0, confirm_timeout=self.confirm_seconds,
                          persona=item["persona"], voice=item["voice"], speech_rate=item["speech_rate"])
        state = session.observe(item["signal"], 1, 0)
        for step in range(1, 8):
            session.observe(item["signal"], 1, step / 4)
        # Exercise a two-second successful API response delay as well as the
        # measured WAV pacing interval. Tracking remains fresh throughout.
        bridge.respond(audio_duration_seconds=self.duration)
        state = session.observe(item["signal"], 1, 2)
        now = 2
        while not state["can_confirm"]:
            now += .25
            state = session.observe(item["signal"], 1, now)
            self.assertNotIn(state["phase"], ("failed", "cancelled"))
        return session, bridge, state, now

    def test_slowest_echo_leaves_five_seconds_even_after_rpc_delay(self):
        session, bridge, state, now = self.ready_after_slow_echo()
        self.assertEqual(bridge.requests[0]["payload"]["clip"], self.clip)
        self.assertGreaterEqual(state["proposal"]["deadline"] - now, 5)
        self.assertFalse(state["proposal"]["human_confirmed"])
        self.assertEqual(len(bridge.requests), 1)

    def test_extended_window_still_expires_without_confirmation(self):
        session, bridge, state, now = self.ready_after_slow_echo()
        deadline = state["proposal"]["deadline"]
        while now < deadline:
            now = min(deadline, now + .25)
            state = session.observe(self.definition["signal"], 1, now)
        self.assertEqual(state["phase"], "cancelled")
        self.assertFalse(state["can_confirm"])
        self.assertEqual(len(bridge.requests), 1)

    def test_extended_window_does_not_allow_stale_observation(self):
        session, bridge, state, now = self.ready_after_slow_echo()
        stale = session.tick(now + .51)
        self.assertEqual(stale["phase"], "cancelled")
        self.assertFalse(stale["can_confirm"])
        self.assertEqual(len(bridge.requests), 1)


if __name__ == "__main__":
    unittest.main()
