"""Gesture event handoff/latch tests; synthetic poses, no devices or accuracy claim."""
import unittest
from functools import partial

from crane_vision import CraneRecognizer as BaseCraneRecognizer, PROFILE
from test_crane_vision import frame

CraneRecognizer = partial(BaseCraneRecognizer, profile=PROFILE['id'])


def samples(recognizer, kind, start, seconds, *, fps=30, speed=1.):
    return [recognizer.update(frame(kind, (start + i / fps) * speed), start + i / fps)
            for i in range(round(seconds * fps) + 1)]


def arm(recognizer, start=0., *, fps=30):
    result = samples(recognizer, 'neutral', start, .8, fps=fps)[-1]
    if not result['armed']:
        raise AssertionError('fixture did not arm from a visible neutral pose')
    return result


class CraneVisionEventTests(unittest.TestCase):
    def test_initial_sign_without_visible_neutral_is_display_only(self):
        recognizer = CraneRecognizer()
        states = samples(recognizer, 'stop', 0., 2.)
        self.assertEqual(states[-1]['candidate'], 'STOP')
        self.assertTrue(states[-1]['stable_candidate'])
        self.assertTrue(states[-1]['needs_neutral'])
        self.assertFalse(any(s['candidate_event'] or s['event_valid'] for s in states))

    def test_slow_window_flicker_and_static_hold_publish_once(self):
        for kind in ('move', 'emergency', 'stop'):
            with self.subTest(kind=kind):
                recognizer = CraneRecognizer()
                arm(recognizer)
                states = samples(recognizer, kind, .9, 8., speed=.5)
                self.assertEqual(sum(s['candidate_event'] for s in states), 1)
                self.assertEqual(states[-1]['event_sequence'], 1)
                self.assertTrue(states[-1]['needs_neutral'])

    def test_one_occluded_frame_cannot_rearm_or_restore_old_event(self):
        recognizer = CraneRecognizer()
        arm(recognizer)
        first = samples(recognizer, 'stop', .9, 1.2)
        self.assertEqual(sum(s['candidate_event'] for s in first), 1)
        lost = recognizer.update(None, 2.2)
        self.assertFalse(lost['armed'])
        self.assertFalse(lost['event_valid'])
        self.assertEqual(lost['event_sequence'], 1)
        states = samples(recognizer, 'stop', 2.3, 3.)
        self.assertFalse(any(s['candidate_event'] or s['event_valid'] for s in states))
        self.assertEqual(states[-1]['event_sequence'], 1)

    def test_new_visible_neutral_allows_one_fresh_sequence(self):
        recognizer = CraneRecognizer()
        run_id = arm(recognizer)['recognizer_run_id']
        samples(recognizer, 'stop', .9, 1.2)
        recognizer.reset('fixture_reset')
        neutral = arm(recognizer, 2.2)
        self.assertFalse(neutral['event_valid'])
        states = samples(recognizer, 'stop', 3.1, 1.2)
        emitted = [s for s in states if s['candidate_event']]
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]['event_sequence'], 2)
        self.assertEqual(emitted[0]['latest_event']['sequence'], 2)
        self.assertEqual(emitted[0]['recognizer_run_id'], run_id)
        self.assertNotEqual(CraneRecognizer()._run_id, run_id)

    def test_latched_event_covers_30ms_polling_that_misses_one_frame_pulse(self):
        recognizer = CraneRecognizer()
        arm(recognizer, fps=120)
        states = samples(recognizer, 'stop', .9, 2., fps=120)
        times = [.9 + i / 120 for i in range(len(states))]
        observed_missed_pulse = False
        for offset_ms in range(30):
            polls = [offset_ms / 1000 + .03 * i for i in range(110)]
            selected = []
            index = -1
            for at in polls:
                while index + 1 < len(times) and times[index + 1] <= at:
                    index += 1
                if index >= 0:
                    selected.append(states[index])
            pulses = sum(s['candidate_event'] for s in selected)
            sequences = {s['latest_event']['sequence'] for s in selected if s['event_valid']}
            self.assertEqual(sequences, {1})
            observed_missed_pulse |= pulses == 0
        self.assertTrue(observed_missed_pulse, 'fixture must expose polling loss in the old pulse contract')

    def test_event_expires_and_copy_mutation_does_not_change_source(self):
        recognizer = CraneRecognizer()
        arm(recognizer)
        states = samples(recognizer, 'stop', .9, 2.)
        emitted = next(s for s in states if s['candidate_event'])
        issued_at = emitted['latest_event']['observed_at']
        emitted['latest_event']['intent'] = 'tampered'
        self.assertEqual(states[-1]['latest_event']['intent'], 'STOP')
        self.assertFalse(states[-1]['event_valid'])
        for index, result in enumerate(states):
            if .9 + index / 30 - issued_at > .60000001:
                self.assertFalse(result['event_valid'])

    def test_invalid_people_gap_and_timestamp_immediately_invalidate_event(self):
        for invalid in ('people', 'gap', 'timestamp'):
            with self.subTest(invalid=invalid):
                recognizer = CraneRecognizer()
                arm(recognizer)
                emitted = None
                for i in range(60):
                    at = .9 + i / 30
                    result = recognizer.update(frame('stop', at), at)
                    if result['candidate_event']:
                        emitted = result
                        break
                self.assertIsNotNone(emitted)
                self.assertTrue(emitted['event_valid'])
                if invalid == 'people':
                    lost = recognizer.update(frame('stop'), at + .01, people=2)
                elif invalid == 'gap':
                    lost = recognizer.update(frame('stop'), at + .31)
                else:
                    lost = recognizer.update(frame('stop'), at)
                self.assertFalse(lost['armed'])
                self.assertFalse(lost['event_valid'])
                self.assertEqual(lost['event_sequence'], 1)


if __name__ == '__main__':
    unittest.main()
