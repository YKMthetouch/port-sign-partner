import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capsule_kinematics import parse_model, forward, pinned_model, diagnose
from motion_contract import JOINT_NAMES

XML = b'''<mujoco><compiler angle="radian"/><worldbody><body name="base" pos="0 0 99"><freejoint/>
<body name="hinge" pos="1 0 0"><joint name="turn" axis="0 0 1" pos="1 0 0"/>
<body name="tip" pos="2 0 0"/></body></body></worldbody></mujoco>'''

class KinematicsTests(unittest.TestCase):
    def assertVector(self, actual, expected):
        for a,b in zip(actual, expected): self.assertAlmostEqual(a,b,places=9)
    def test_free_root_replaces_xml_default_and_zero_joint_keeps_offsets(self):
        state = forward(parse_model(XML), [0,0,1], [0,0,0,1], [0])
        self.assertVector(state['bodies']['base']['position'], [0,0,1])
        self.assertVector(state['bodies']['tip']['position'], [3,0,1])
    def test_nonzero_joint_anchor_rotation_is_about_anchor_not_body_origin(self):
        state = forward(parse_model(XML), [0,0,0], [0,0,0,1], [math.pi/2])
        self.assertVector(state['joint_anchors']['turn'], [2,0,0])
        self.assertVector(state['bodies']['hinge']['position'], [2,-1,0])
        self.assertVector(state['bodies']['tip']['position'], [2,1,0])
    def test_root_xyzw_quaternion_rotates_children(self):
        s = math.sqrt(.5)
        state = forward(parse_model(XML), [10,0,0], [0,0,s,s], [0])
        self.assertVector(state['bodies']['tip']['position'], [10,3,0])
    def test_pinned_order_and_wrong_profile_are_rejected(self):
        self.assertEqual(tuple(pinned_model()['joint_names']), JOINT_NAMES)
        with self.assertRaises(ValueError): parse_model(XML, expected_names=['wrong'])
        with self.assertRaises(ValueError): diagnose('not-opened.zip')
    def test_nonfinite_or_nonunit_input_is_rejected(self):
        model = parse_model(XML)
        with self.assertRaises(ValueError): forward(model,[0,0,0],[0,0,0,0],[0])
        with self.assertRaises(ValueError): forward(model,[0,0,0],[0,0,0,1],[float('nan')])

if __name__ == '__main__': unittest.main()
