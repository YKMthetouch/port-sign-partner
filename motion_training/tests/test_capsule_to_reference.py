"""Conditional interpretation using self-authored numeric archives, no devices."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capsule_to_reference as convert
from motion_contract import JOINT_NAMES


class CapsuleConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'fixture.zip'
        self.frames = 21
        self.data = {'fps': 100., 'root_pos': np.tile([.1, .2, .8], (self.frames, 1)),
                     'root_rot': np.tile([0., 0., 0., 1.], (self.frames, 1)),
                     'dof_pos': np.tile(np.arange(29) * .001, (self.frames, 1)),
                     'local_body_pos': None, 'link_body_list': None}
        self.meta = {'schema_version': 1, 'capsule_id': 'self-authored-fixture', 'title': 'test',
                     'target_robot': {'manufacturer': 'unitree', 'model': 'g1', 'variant': 'g1_29dof'},
                     'result': {'frame_count': self.frames, 'input_fps': 100., 'start_seconds': 1.5},
                     'files': [{'type': 'robot_motion', 'path': 'test_RobotMotion.pkl',
                                'fps': 100., 'frame_count': self.frames, 'start_seconds': 1.5}]}
        self.write_fixture()

    def write_fixture(self):
        with zipfile.ZipFile(self.path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('test_Metadata.json', json.dumps(self.meta))
            archive.writestr('test_RobotMotion.pkl', pickle.dumps(self.data, protocol=4))

    def run_conversion(self, **options):
        return convert.convert_capsule(self.path, profile=convert.PROFILE_ID,
            acknowledge_unverified_source=True, source_kind='synthetic_fixture', **options)

    def test_explicit_acknowledgement_and_exact_profile_required_before_load(self):
        with patch.object(convert, 'load_capsule') as loader:
            for ack in (False, None, 1, 'yes'):
                with self.assertRaises(ValueError):
                    convert.convert_capsule(self.path, profile=convert.PROFILE_ID, acknowledge_unverified_source=ack)
            with self.assertRaises(ValueError):
                convert.convert_capsule(self.path, profile='guessed', acknowledge_unverified_source=True)
            loader.assert_not_called()

    def test_preserves_all_frames_numbers_quaternion_order_and_provenance(self):
        before = self.path.read_bytes()
        reference, report = self.run_conversion()
        self.assertEqual(reference['joint_names'], list(JOINT_NAMES))
        self.assertEqual(reference['frames'][0]['joint_positions'], self.data['dof_pos'][0].tolist())
        self.assertEqual(reference['frames'][-1]['root_position'], [.1, .2, .8])
        self.assertEqual(reference['frames'][0]['root_quaternion_xyzw'], [0, 0, 0, 1])
        self.assertEqual(reference['fps'], 100)
        self.assertEqual(len(reference['frames']), self.frames)
        self.assertTrue(reference['source']['synthetic'])
        self.assertEqual(report['source_start_seconds'], 1.5)
        self.assertFalse(report['source_mapping_verified'])
        self.assertFalse(report['robot_execution_allowed'])
        self.assertFalse(report['training_ready'])
        self.assertFalse(report['retargeting_performed'])
        self.assertEqual(report['source_provenance']['archive_sha256'], hashlib.sha256(before).hexdigest())
        self.assertEqual(report['reference_sha256'], hashlib.sha256(convert._json_bytes(reference)).hexdigest())
        self.assertEqual(self.path.read_bytes(), before)

    def test_refuses_non_integer_fps_instead_of_resampling(self):
        self.data['fps'] = 99.9
        self.meta['result']['input_fps'] = 99.9
        self.meta['files'][0]['fps'] = 99.9
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'integer fps'):
            self.run_conversion()

    def test_refuses_nonfinite_and_wrong_joint_dimensions(self):
        self.data['dof_pos'][1, 0] = np.nan
        self.write_fixture()
        with self.assertRaises(ValueError): self.run_conversion()
        self.data['dof_pos'] = np.zeros((self.frames, 28))
        self.write_fixture()
        with self.assertRaises(ValueError): self.run_conversion()

    def test_quaternion_is_not_silently_normalized(self):
        self.data['root_rot'][:, 3] = 2
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'unit length'):
            self.run_conversion()

    def test_large_joint_value_is_reported_without_clipping(self):
        self.data['dof_pos'][5, 0] = 4
        self.write_fixture()
        reference, report = self.run_conversion()
        self.assertEqual(reference['frames'][5]['joint_positions'][0], 4)
        self.assertFalse(report['source_model_joint_limits']['passed'])
        self.assertEqual(report['source_model_joint_limits']['frame_joint_violations'], 1)
        self.assertFalse(report['preservation']['joint_clipping_applied'])

    def test_missing_or_modified_profile_is_rejected(self):
        source = json.loads((convert.REFERENCE / (convert.PROFILE_ID + '.profile.json')).read_text())
        modified = deepcopy(source)
        modified['joint_names'][0], modified['joint_names'][1] = modified['joint_names'][1], modified['joint_names'][0]
        original = Path.read_bytes
        def read(path):
            return json.dumps(modified).encode() if path.name.endswith('.profile.json') else original(path)
        with patch.object(Path, 'read_bytes', read):
            with self.assertRaisesRegex(ValueError, 'Profile semantic'):
                self.run_conversion()

    def test_written_digest_matches_and_no_file_is_overwritten(self):
        reference_path, report_path = self.root/'reference.json', self.root/'interpretation.json'
        report = convert.write_conversion(self.path, reference_path, report_path,
            profile=convert.PROFILE_ID, acknowledge_unverified_source=True, source_kind='synthetic_fixture')
        self.assertEqual(hashlib.sha256(reference_path.read_bytes()).hexdigest(), report['reference_sha256'])
        before = {p: p.read_bytes() for p in (self.path, reference_path, report_path)}
        with self.assertRaises(ValueError):
            convert.write_conversion(self.path, reference_path, report_path,
                profile=convert.PROFILE_ID, acknowledge_unverified_source=True)
        with self.assertRaises(ValueError):
            convert.write_conversion(self.path, self.path, report_path,
                profile=convert.PROFILE_ID, acknowledge_unverified_source=True)
        for path, data in before.items(): self.assertEqual(path.read_bytes(), data)

    def test_preview_requires_matching_attestation_and_explicit_acknowledgement(self):
        preview_path = Path(__file__).resolve().parents[2] / 'isaac_check/g1_capsule_preview.py'
        spec = importlib.util.spec_from_file_location('g1_capsule_preview_test', preview_path)
        preview = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preview)
        reference_path, report_path = self.root/'ref.json', self.root/'attestation.json'
        report = convert.write_conversion(self.path, reference_path, report_path,
            profile=convert.PROFILE_ID, acknowledge_unverified_source=True, source_kind='synthetic_fixture')
        with self.assertRaises(ValueError):
            preview.validate_preview(reference_path, report_path, False)
        loaded, _, _ = preview.validate_preview(reference_path, report_path, True)
        self.assertEqual(len(loaded['frames']), self.frames)
        report['reference_sha256'] = '0'*64
        report_path.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            preview.validate_preview(reference_path, report_path, True)


if __name__ == '__main__':
    unittest.main()
