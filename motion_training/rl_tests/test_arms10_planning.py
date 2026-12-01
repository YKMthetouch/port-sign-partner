"""Numerical path/planner checks on native23, with source preservation."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'motion_training'))
from arms10_model import build_model,NEUTRAL_ARM
from arms10_ik import WristPriorityProjector
from arms10_pacing import pace_curve
from arms10_demo_dataset import CROPS
from render_arms10_comparison import matched_source


class NativePlanningTests(unittest.TestCase):
    def test_pacer_bounds_stationary_ends_and_preserves_geometric_path(self):
        t=np.array([0,.5,1.,1.2,2.,2.5])
        q=np.zeros((6,10)); q[:,0]=[0,0,.8,-.4,.2,.2];q[:,6]=[0,-.5,.3,.1,0,0]
        curve=PchipInterpolator(t,q,axis=0)
        time,phase,values,report=pace_curve(curve,t[-1],speed=.4,acceleration=.7)
        np.testing.assert_allclose(values,curve(phase),rtol=0,atol=1e-12)
        self.assertTrue(np.all(np.diff(phase)>=0));self.assertEqual(phase[0],0)
        self.assertAlmostEqual(phase[-1],t[-1]);self.assertAlmostEqual(time[1]-time[0],.02)
        velocity=np.diff(values,axis=0)*50
        acceleration=np.diff(np.vstack([np.zeros((1,10)),velocity,np.zeros((1,10))]),axis=0)*50
        self.assertLessEqual(np.max(abs(velocity)),.40005)
        self.assertLessEqual(np.max(abs(acceleration)),.70007)
        self.assertEqual(report['minimum_phase_speed'],0)

    def test_native_ik_keeps_feasible_neutral_identical_and_input_unchanged(self):
        model,_,_=build_model();planner=WristPriorityProjector(model)
        source=NEUTRAL_ARM.copy();before=source.copy()
        output,info=planner.project_wrist_priority(source)
        np.testing.assert_array_equal(source,before)
        np.testing.assert_array_equal(output,source)
        self.assertEqual(info['method'],'unchanged_feasible_source')
        self.assertGreaterEqual(planner.minimum_margin(output),0)
        self.assertEqual(len(planner.wrists),2)

    def test_cropped_phase_retains_original_frame_number_and_named_ten_axes(self):
        from arms10_model import ARM_SDK_INDICES
        # Synthetic source identifies each original frame and joint separately.
        source=np.arange(1200)[:,None]*100+np.arange(29)[None,:]
        for identifier,(first,last) in CROPS.items():
            phase=np.array([first,last])/(len(source)-1)
            result,indices=matched_source(source,phase,None)
            np.testing.assert_allclose(indices,[first,last])
            np.testing.assert_allclose(result,source[[first,last]][:,ARM_SDK_INDICES])


if __name__=='__main__':unittest.main()
