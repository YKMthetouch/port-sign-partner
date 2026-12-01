import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from locomotion_intents import LOCOMOTION_EXAMPLES, parse_locomotion_instruction
from intent_commands import parse_instruction


class LocomotionIntentTests(unittest.TestCase):
    def accepted(self, text, kind, direction=None, amount=None, default=False):
        result = parse_locomotion_instruction(text)
        self.assertIsNotNone(result, text)
        self.assertEqual(result['status'], 'recognized', (text, result))
        self.assertIsNone(result['reason'])
        self.assertTrue(result['echo_text'])
        command = result['command']
        self.assertEqual(command['type'], kind)
        if kind != 'stop':
            self.assertEqual(command['direction'], direction)
            self.assertEqual(command['used_default'], default)
            self.assertIs(command['approximate'], True)
            self.assertAlmostEqual(command['distance_m' if kind == 'move' else 'angle_deg'], amount)
            self.assertIn('目安', result['echo_text'])
        return result

    def rejected(self, text, reason=None):
        result = parse_locomotion_instruction(text)
        self.assertIsNotNone(result, text)
        self.assertEqual(result['status'], 'rejected', (text, result))
        self.assertIsNone(result['command'])
        self.assertIsNone(result['intent'])
        if reason:
            self.assertEqual(result['reason'], reason, text)

    def test_requested_examples(self):
        self.accepted('G1、前へ20センチ', 'move', 'forward', .2)
        self.accepted('ロボット、後ろへ10cm', 'move', 'backward', .1)
        self.accepted('G1、右へ30度旋回', 'turn', 'right', 30)
        self.accepted('G1、左に20度回転', 'turn', 'left', 20)
        self.accepted('G1、停止', 'stop')

    def test_eight_asr_variations(self):
        for text in ('ジーワン、前へ二十センチ進んでください。',
                     'じーわん前に20せんち移動してください',
                     'ジー1、２０センチ前へ歩いてください',
                     'Ｇ１、前方に二〇センチメートルお願いします。',
                     'ロボット本体、前に20cm進んで',
                     'G 1、どうぞ前へ0.2メートル移動してください。',
                     'ジイワンさん、前進20センチ',
                     'ロボット、20センチ前進してくださいね'):
            with self.subTest(text=text):
                self.accepted(text, 'move', 'forward', .2)

    def test_fullwidth_and_units(self):
        self.accepted('Ｇ１、右に３０度旋回してください', 'turn', 'right', 30)
        self.accepted('G1、左へ１５°回って', 'turn', 'left', 15)
        self.accepted('G1、左へ５㌢移動して', 'move', 'left', .05)
        self.accepted('ロボット、後方に０．１ｍ下がってください', 'move', 'backward', .1)

    def test_kanji_basic_one_to_thirty(self):
        digits = '一二三四五六七八九'
        for n in range(1, 31):
            tens, ones = divmod(n, 10)
            word = (('' if tens == 1 else digits[tens - 1]) + '十' if tens else '') + (digits[ones - 1] if ones else '')
            with self.subTest(n=n):
                if n < 5:
                    self.rejected(f'G1、前へ{word}センチ', 'distance_out_of_range')
                    self.rejected(f'G1、左へ{word}度回転', 'angle_out_of_range')
                else:
                    self.accepted(f'G1、前へ{word}センチ', 'move', 'forward', n / 100)
                    self.accepted(f'G1、左へ{word}度回転', 'turn', 'left', n)

    def test_defaults_need_explicit_robot_and_verb(self):
        for text, direction in (('G1、前進', 'forward'), ('G1、後退', 'backward'),
                                ('G1、右へ移動', 'right'), ('G1、左に歩いて', 'left'),
                                ('G1、進んでください', 'forward'), ('G1、下がって', 'backward')):
            self.accepted(text, 'move', direction, .1, True)
        self.accepted('G1、右に回って', 'turn', 'right', 15, True)
        self.accepted('ロボット、左へ向きを変えてください', 'turn', 'left', 15, True)
        for text in ('G1、前へ', 'G1、後ろ', 'G1、右', 'G1、左に'):
            self.rejected(text, 'missing_action')

    def test_crane_route_unchanged(self):
        for text in ('右へ移動', '前進', '後退', '右に回って', '停止', '急停止',
                     'G1、クレーンを右へ移動', 'ロボット、巻き上げの合図',
                     'ジーワン、停止の合図', '人間が前へ20センチ', 'G10、前へ20cm'):
            self.assertIsNone(parse_locomotion_instruction(text), text)
        self.assertEqual(parse_instruction('右へ移動')['intent'], 'MOVE_RIGHT')

    def test_robot_unknown_does_not_fall_through(self):
        for text in ('G1、飛んで', 'G1、右にジャンプ', 'G1、右に10歩',
                     'G1、こんにちは', 'G1、', 'G1、巻き上げ', 'G1、作業完了'):
            self.rejected(text)

    def test_no_silent_clamping_or_wrong_units(self):
        for text in ('G1、前へ4cm', 'G1、前へ31cm', 'G1、前へ0cm',
                     'G1、後ろに100cm', 'G1、前へ0.301m', 'G1、左へ三十一センチ'):
            self.rejected(text, 'distance_out_of_range')
        for text in ('G1、右へ4度旋回', 'G1、左へ31度', 'G1、右に0度回転'):
            self.rejected(text, 'angle_out_of_range')
        for text in ('G1、前へ20度', 'G1、右へ20cm旋回', 'G1、左へ10度移動',
                     'G1、前へ20cm後退', 'G1、後ろへ20cm前進', 'G1、前へ-20cm',
                     'G1、前へ1e1cm', 'G1、前へ十十cm', 'G1、前へNaNcm', 'G1、前へ20mm'):
            self.rejected(text)

    def test_negations_questions_conditions_and_combinations(self):
        for text in ('G1、前へ20cm進まないで', 'G1、右へ旋回禁止', 'G1、前進するな',
                     'G1、停止しないで', 'G1、前に進まずに', 'G1、前に動かなくていい'):
            self.rejected(text, 'negated')
        for text in ('G1、前へ20cm進めますか', 'G1、右に回って？', 'G1、前進できますか'):
            self.rejected(text, 'question')
        for text in ('G1、もし安全なら前へ20cm', 'G1、人がいないとき前進',
                     'G1、前進してから右に回って', 'G1、前へ20cmまで'):
            self.rejected(text)
        for text in ('G1、前へ20cmそして後ろへ10cm', 'G1、左か右に回って',
                     'G1、前へ20cm、右へ20度旋回', 'G1、前進;停止',
                     'G1、前へ20cm。停止', 'G1、前進または後退'):
            self.rejected(text)

    def test_stop_polite_and_no_tail_execution(self):
        for text in ('G1、停止してください', 'ジーワン、止まってくださいね',
                     'ロボット本体を停止', 'G1、ストップをお願いします'):
            self.accepted(text, 'stop')
        for text in ('G1、停止して前進', 'G1、停止?前進', 'G1、停止しました'):
            self.rejected(text)

    def test_examples_all_recognized(self):
        for text in LOCOMOTION_EXAMPLES:
            self.assertEqual(parse_locomotion_instruction(text)['status'], 'recognized', text)

    def test_invalid_payloads_and_control_characters(self):
        for value in (None, 5, {}, '', ' ', 'G1、前進\x00', 'G1、前進\u200b', 'G1' * 251):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_locomotion_instruction(value)


if __name__ == '__main__':
    unittest.main()
