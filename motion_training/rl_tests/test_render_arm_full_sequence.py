from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from render_arm_full_sequence import phase_label,selected_clips,DEFAULT_CLIPS


class FullSequenceTests(unittest.TestCase):
    def test_phase_boundary_includes_entire_motion_and_neutral_intervals(self):
        c={'meta':{'frames':100},'first':20,'last':70}
        self.assertEqual(phase_label(0,c),phase_label(19,c))
        self.assertEqual(phase_label(20,c),phase_label(70,c))
        self.assertEqual(phase_label(71,c),phase_label(99,c))
        self.assertNotEqual(phase_label(19,c),phase_label(20,c))
        self.assertNotEqual(phase_label(70,c),phase_label(71,c))
        for f in (-1,100,1.5,True):
            with self.assertRaises(ValueError):phase_label(f,c)

    def test_default_replay_is_hoist_then_derived_stop(self):
        c=[{'id':i} for i in reversed(DEFAULT_CLIPS)]
        self.assertEqual([x['id'] for x in selected_clips(c,None)],list(DEFAULT_CLIPS))
        for ids in (['unknown'],[DEFAULT_CLIPS[0]]*2):
            with self.assertRaises(ValueError):selected_clips(c,ids)


if __name__=='__main__':unittest.main()
