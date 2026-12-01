from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_learned_signs import phase_normalized_arrays


class NormalizedTimelineTests(unittest.TestCase):
    def clip(self, derivation=False):
        # Prefix/suffix are intentionally far from the gesture values. They
        # must not enter the source-timed recognition projection.
        q = np.repeat(np.array([-99., 10., 20., 50., 99.])[:, None], 14, axis=1)
        return {'first': 1, 'last': 3, 'source_fps': 100,
                'meta': {'derivation': derivation},
                'source_indices': np.array([0., 250., 350., 650., 1000.]),
                'arrays': {'actual_q': q, 'source_phase': np.array([0., 0., .25, 1., 1.])}}

    def test_source_excerpt_retains_time_and_endpoints_without_neutral(self):
        result = phase_normalized_arrays(self.clip(), 'actual_q', fps=25)
        self.assertEqual(result.shape, (101, 14))  # 4 seconds, not whole source
        np.testing.assert_allclose(result[0], 10.)
        np.testing.assert_allclose(result[25], 20.)
        np.testing.assert_allclose(result[-1], 50.)

    def test_derived_stop_has_three_second_hold_timeline(self):
        result = phase_normalized_arrays(self.clip(True), 'actual_q', fps=20)
        self.assertEqual(result.shape, (61, 14))
        np.testing.assert_allclose(result[15], 20.)
        np.testing.assert_allclose(result[0], 10.)
        np.testing.assert_allclose(result[-1], 50.)

    def test_invalid_rates_are_rejected_before_interpolation(self):
        for rate in (0, -10, float('nan'), float('inf'), 1001):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                phase_normalized_arrays(self.clip(), 'actual_q', fps=rate)


if __name__ == '__main__':
    unittest.main()
