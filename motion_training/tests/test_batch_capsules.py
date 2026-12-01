from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch_capsules as batch
from capsule_import import load_capsule
from test_capsule_import import motion_pickle, metadata


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'motion'; self.source.mkdir()
        self.out = self.root/'working/runs/batch'
        self.index = self.root/'working/preview_index.json'
        self.addCleanup(patch.stopall)
        patch.object(batch, 'ROOT', self.root/'working').start()
        patch.object(batch, 'render_contact_sheet', lambda states,model,fps,path: path.write_bytes(b'fixture-only-not-an-image')).start()

    def capsule(self, name='1.zip'):
        path = self.source/name
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('test_Metadata.json', json.dumps(metadata(21)))
            archive.writestr('test_RobotMotion.pkl', motion_pickle(count=21))
        return path

    def run_batch(self):
        return batch.process_capsules(self.source,self.out,assumed_profile=batch.PROFILE_ID,
            acknowledge_unverified_source=True,preview_index=self.index)

    def test_outputs_preserve_frames_and_publish_matching_source_hash(self):
        source = self.capsule(); digest = hashlib.sha256(source.read_bytes()).hexdigest()
        original = load_capsule(source)
        catalog = self.run_batch()
        self.assertTrue(catalog['passed']); self.assertEqual(catalog['clip_count'],1)
        reference = json.loads((self.out/'1/candidate_reference.json').read_text())
        self.assertEqual(reference['frames'][10]['joint_positions'], original['arrays']['dof_pos'][10])
        self.assertEqual(reference['frames'][10]['root_quaternion_xyzw'],original['arrays']['root_rot'][10])
        preview = json.loads((self.out/'1/body_preview.json').read_text())
        self.assertEqual(preview['frame_count'],21)
        self.assertEqual(preview['archive_sha256'],digest)
        index = json.loads(self.index.read_text())
        self.assertEqual(index['previews']['1']['archive_sha256'],digest)
        self.assertEqual(index['previews']['1']['path'],'batch/1/body_preview.json')
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)
        self.assertFalse(catalog['clips'][0]['robot_execution_allowed'])
        self.assertEqual(catalog['clips'][0]['signal_intent'],'unassigned')

    def test_empty_capsule_is_reported_without_blocking_valid_capsule(self):
        self.capsule('valid.zip'); (self.source/'waiting.zip').touch()
        result = self.run_batch()
        self.assertFalse(result['passed']); self.assertEqual(result['clip_count'],1)
        self.assertEqual(result['errors'][0]['file'],'waiting.zip')
        self.assertEqual(set(json.loads(self.index.read_text())['previews']),{'valid'})

    def test_explicit_assumptions_and_non_source_output_are_required(self):
        self.capsule()
        with self.assertRaises(ValueError):
            batch.process_capsules(self.source,self.out,assumed_profile=batch.PROFILE_ID)
        with self.assertRaises(ValueError):
            batch.process_capsules(self.source,self.source/'derived',assumed_profile=batch.PROFILE_ID,acknowledge_unverified_source=True)
        self.assertFalse(self.out.exists())

    def test_existing_outputs_are_not_overwritten(self):
        self.capsule(); self.run_batch()
        original = (self.out/'catalog.json').read_bytes()
        with self.assertRaises(ValueError): self.run_batch()
        self.assertEqual((self.out/'catalog.json').read_bytes(),original)

    def test_jumps_and_joint_groups_are_measured_without_clipping_or_filename_labels(self):
        frames = [{'joint_positions':[0.]*29} for _ in range(3)]
        frames[1]['joint_positions'][22] = 2.
        trajectory = [{'left_wrist_above_shoulder_m':-.3,'right_wrist_above_shoulder_m':-.3,
            'left_shoulder_xyz_m':[0,.1,1.], 'right_shoulder_xyz_m':[0,-.1,1.],
            'left_wrist_xyz_m':[0,.1,.7], 'right_wrist_xyz_m':[0,-.1,.7],
            'left_minus_right_wrist_torso_y_m':.2} for _ in range(3)]
        before = deepcopy(frames)
        result = batch.movement_summary({'frames':frames,'fps':100},trajectory)
        self.assertEqual(result['dominant_motion_group'],'minimal_wrist_translation')
        self.assertEqual(result['dominant_joint_variation_group'],'right_arm')
        self.assertEqual(result['largest_frame_jumps'][0]['max_frame_jump_rad'],2.)
        self.assertEqual(result['largest_frame_jumps'][0]['max_speed_rad_s'],200.)
        self.assertEqual(frames,before)
        self.assertEqual(result['signal_intent'],'unassigned')
        self.assertEqual(result['tentative_signal_hypotheses'],[])


if __name__ == '__main__': unittest.main()
