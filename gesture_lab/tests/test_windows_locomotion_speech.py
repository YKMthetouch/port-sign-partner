"""Windows grammar contents through a fake runner; no SAPI or microphone."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from intent_commands import COMMAND_PHRASES
from locomotion_intents import LOCOMOTION_EXAMPLES, parse_locomotion_instruction
from speech_input import LocalSpeechInput, RECOMMENDED_PHRASES, WINDOWS_LOCOMOTION_PHRASES


class WindowsLocomotionSpeechTests(unittest.TestCase):
    def test_windows_transcribe_contains_six_directions_stop_and_crane(self):
        captured = {}

        def fake_runner(command, **options):
            if '-Probe' in command:
                value = {'available': True, 'local_only': True, 'engine': 'windows_speech'}
            else:
                grammar = Path(command[command.index('-GrammarPath') + 1])
                captured['grammar_path'] = grammar
                captured['phrases'] = json.loads(grammar.read_text(encoding='utf8'))
                value = {'text': 'G1、前へ20センチ移動', 'confidence': .9,
                         'local_only': True, 'engine': 'windows_speech'}
            return SimpleNamespace(returncode=0, stdout=json.dumps(value))

        speech = LocalSpeechInput(runner=fake_runner, engine='windows_speech')
        with patch('speech_input.sys.platform', 'win32'):
            result = speech.transcribe(b'\0' * 3200)
        phrases = set(captured['phrases'])
        self.assertTrue(set(COMMAND_PHRASES) <= phrases)
        self.assertTrue(set(LOCOMOTION_EXAMPLES) <= phrases)
        for direction in ('前', '後ろ', '左', '右'):
            for distance in (5, 10, 20, 30):
                self.assertIn(f'G1、{direction}へ{distance}センチ移動', phrases)
        for direction in ('左', '右'):
            for angle in (5, 15, 30):
                self.assertIn(f'G1、{direction}へ{angle}度旋回', phrases)
        for target in ('G1', 'ジーワン', 'ロボット'):
            self.assertIn(f'{target}、停止', phrases)
        self.assertEqual(parse_locomotion_instruction(result['text'])['intent'], 'LOCOMOTION_MOVE')
        self.assertFalse(captured['grammar_path'].exists())
        self.assertEqual(speech.status()['recommended_phrases'], RECOMMENDED_PHRASES)

    def test_fixed_phrases_have_no_unsupported_positive_motion_and_guard_negation(self):
        for phrase in WINDOWS_LOCOMOTION_PHRASES:
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_locomotion_instruction(phrase)['status'], 'recognized')
                self.assertEqual(parse_locomotion_instruction(phrase + 'しないで')['status'], 'rejected')
                self.assertEqual(parse_locomotion_instruction(phrase + 'できますか')['status'], 'rejected')

    def test_auto_engine_unchanged(self):
        speech = LocalSpeechInput(runner=lambda *args, **kwargs: self.fail('No subprocess should start'))
        self.assertEqual(speech.engine, 'faster_whisper_small')


if __name__ == '__main__':
    unittest.main()
