from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_fixture import fixture
from motion_contract import JOINT_NAMES, validate_motion, quality_report, export_csv, load_motion
from prepare_training import prepare, reference_check
from inspect_bvh import inspect


class MotionContractTests(unittest.TestCase):
    def test_joint_order_is_verified_against_official_named_source(self):
        self.assertTrue(reference_check()["joint_order_verified"])

    def test_fixture_derivatives_and_no_physical_approval(self):
        report = quality_report(validate_motion(fixture()))
        self.assertTrue(report["format_valid"])
        self.assertEqual(report["quality_warnings"], [])
        self.assertGreater(report["metrics"]["joint_speed_rad_s"], 0)
        self.assertEqual(report["metrics"]["lower_body_range_rad"], 0)
        self.assertFalse(report["robot_execution_allowed"])
        self.assertFalse(report["joint_limits_verified"])

    def test_named_joint_reordering_and_csv_xyzw_columns(self):
        value = fixture()
        value["joint_names"].reverse()
        for frame in value["frames"]:
            frame["joint_positions"].reverse()
            frame["root_quaternion_xyzw"] = [.5,.5,.5,.5]
        before = deepcopy(value)
        canonical = validate_motion(value)
        self.assertEqual(value, before)
        self.assertEqual(canonical["frames"][0]["joint_positions"], fixture()["frames"][0]["joint_positions"])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "reference.csv"
            export_csv(canonical,target)
            with target.open(encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows),121)
            self.assertEqual(len(rows[0]),36)
            self.assertEqual(list(map(float,rows[0][3:7])),[.5,.5,.5,.5])
            self.assertEqual(list(map(float,rows[0][7:])),canonical["frames"][0]["joint_positions"])
            with self.assertRaises(FileExistsError): export_csv(canonical,target)

    def test_wrong_units_coordinates_and_policy_offsets_rejected(self):
        for key,value in [("units",{"angle":"deg","distance":"m","time":"s"}),
                          ("coordinates","y_up"),("joint_reference","delta_policy_action")]:
            motion=fixture(); motion[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_motion(motion)

    def test_duplicate_or_missing_named_joint_rejected(self):
        for replacement in ("left_hip_pitch_joint","finger_joint"):
            motion=fixture(); motion["joint_names"][-1]=replacement
            with self.assertRaises(ValueError): validate_motion(motion)

    def test_nonfinite_and_boolean_values_rejected(self):
        for bad in (float("nan"),float("inf"),True):
            motion=fixture(); motion["frames"][1]["joint_positions"][4]=bad
            with self.subTest(bad=bad), self.assertRaises(ValueError): validate_motion(motion)

    def test_zero_quaternion_and_wrong_frame_width_rejected(self):
        for key,value in [("root_quaternion_xyzw",[0,0,0,0]),("joint_positions",[0]*28)]:
            motion=fixture();motion["frames"][0][key]=value
            with self.assertRaises(ValueError): validate_motion(motion)

    def test_quaternion_sign_flips_do_not_create_false_rotation(self):
        motion=fixture()
        for frame in motion["frames"][::2]: frame["root_quaternion_xyzw"]=[0,0,0,-1]
        self.assertEqual(quality_report(validate_motion(motion))["metrics"]["root_angular_speed_rad_s"],0)

    def test_sudden_motion_produces_review_flags_not_safe_claim(self):
        motion=fixture();motion["frames"][1]["joint_positions"][0]+=1
        report=quality_report(validate_motion(motion))
        self.assertTrue(report["quality_warnings"])
        self.assertFalse(report["physical_feasibility_verified"])

    def test_numeric_derivative_overflow_fails(self):
        motion=fixture();motion["frames"][1]["joint_positions"][0]=1e308
        with self.assertRaises(ValueError): quality_report(validate_motion(motion))

    def test_fps_and_frame_count_rejected(self):
        for bad in (True,0,29.97,241):
            motion=fixture();motion["fps"]=bad
            with self.assertRaises(ValueError): validate_motion(motion)
        motion=fixture();motion["frames"]=motion["frames"][:2]
        with self.assertRaises(ValueError): validate_motion(motion)

    def test_plan_cannot_claim_training_and_no_deploy_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"motion.json";path.write_text(json.dumps(fixture()),encoding="utf-8")
            plan=prepare(path,directory)
            self.assertTrue(plan["training_required_by_project"])
            self.assertFalse(plan["training_ready"])
            self.assertFalse(plan["training_started"])
            self.assertFalse(plan["robot_execution_allowed"])
            self.assertIn("Synthetic fixture",plan["blockers"][0])
            self.assertEqual(plan["ppo_smoke_argv_not_executed"][1],"scripts/rsl_rl/train.py")
            self.assertEqual(len(plan["csv_layout"]),36)


BVH = """HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Arm
 {
  OFFSET 0 1 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  End Site
  {
   OFFSET 0 1 0
  }
 }
}
MOTION
Frames: 3
Frame Time: 0.02
0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0
"""


class BVHIntakeTests(unittest.TestCase):
    def check(self,text):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"input.bvh";path.write_text(text,encoding="utf-8")
            return inspect(path)

    def test_metadata_without_retargeting_claim(self):
        report=self.check(BVH)
        self.assertEqual(report["fps"],50)
        self.assertEqual(report["joint_names"],["Hips","Arm"])
        self.assertFalse(report["g1_motion_ready"])

    def test_incomplete_samples_invalid_channels_and_nan_rejected(self):
        for data in (BVH.replace("Frames: 3","Frames: 4"),BVH.replace("CHANNELS 3","CHANNELS 4"),BVH.replace("0 0 0 0 0 0 0 0 0\n","NaN 0 0 0 0 0 0 0 0\n",1)):
            with self.assertRaises(ValueError):self.check(data)

    def test_invalid_frame_time_and_duplicate_joint_rejected(self):
        for data in (BVH.replace("Frame Time: 0.02","Frame Time: 0"),BVH.replace("Frame Time: 0.02","Frame Time: 1e-320"),BVH.replace("JOINT Arm","JOINT Hips")):
            with self.assertRaises(ValueError):self.check(data)


if __name__ == "__main__": unittest.main()
