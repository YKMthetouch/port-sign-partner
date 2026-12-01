"""Capsule storage/boundary tests, with synthetic pickles and no NumPy execution."""
import json
from pathlib import Path
import pickle
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capsule_import as capsule


def text(value):
    raw = value.encode('utf-8')
    return b'X' + struct.pack('<I', len(raw)) + raw


def integer(value):
    return b'J' + struct.pack('<i', value)


def buffer(value):
    return b'B' + struct.pack('<I', len(value)) + value


def array(shape, values, *, dtype='f8', endian='<', fortran=False):
    # The global names are input bytes, never resolved or imported by this test.
    result = b'cnumpy._core.multiarray\n_reconstruct\n('
    result += b'cnumpy\nndarray\n' + integer(0) + b'\x85' + buffer(b'b') + b'tR'
    result += b'(' + integer(1) + b'(' + b''.join(integer(x) for x in shape) + b't'
    result += b'cnumpy\ndtype\n(' + text(dtype) + b'\x89\x88tR'
    result += b'(' + integer(3) + text(endian) + b'NNN' + integer(-1) + integer(-1) + integer(0) + b'tb'
    result += b'\x88' if fortran else b'\x89'
    code = 'f' if dtype == 'f4' else 'd'
    result += buffer(struct.pack(endian + code * len(values), *values)) + b'tb'
    return result


def motion_pickle(*, count=3, fps=100., root_shape=None, root_values=None, dtype='f8', endian='<', fortran=False):
    values = {'fps': b'G' + struct.pack('>d', fps),
              'root_pos': array(root_shape or (count, 3), root_values or [0., 0., .8] * count, dtype=dtype, endian=endian, fortran=fortran),
              'root_rot': array((count, 4), [1., 0., 0., 0.] * count),
              'dof_pos': array((count, 29), [0.] * (count * 29)),
              'local_body_pos': b'N', 'link_body_list': b'N'}
    return b'\x80\x04}(' + b''.join(text(key) + value for key, value in values.items()) + b'u.'


def metadata(count=3):
    return {'schema_version': 1, 'capsule_id': 'test', 'title': 'unassigned',
            'target_robot': {'manufacturer': 'unitree', 'model': 'g1', 'variant': 'g1_29dof'},
            'timeline': None, 'time_reference': None,
            'result': {'frame_count': count, 'input_fps': 100., 'start_seconds': 0.},
            'files': [{'type': 'robot_motion', 'path': 'test_RobotMotion.pkl', 'frame_count': count,
                       'fps': 100., 'start_seconds': 0.}]}


class CapsuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'test.zip'

    def archive(self, data=None, meta=None, extra=None):
        with zipfile.ZipFile(self.path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('test_Metadata.json', json.dumps(meta or metadata()))
            archive.writestr('test_RobotMotion.pkl', data if data is not None else motion_pickle())
            for name, value in (extra or {}).items():
                archive.writestr(name, value)
        return self.path

    def test_valid_numeric_import_preserves_unknown_interpretation_and_source(self):
        path = self.archive()
        original = path.read_bytes()
        result = capsule.load_capsule(path)
        self.assertEqual(result['frame_count'], 3)
        self.assertEqual(result['duration_seconds'], .02)
        self.assertEqual(result['arrays']['root_rot'][0], [1., 0., 0., 0.])
        self.assertEqual(result['interpretation']['joint_order'], 'unknown')
        self.assertEqual(result['interpretation']['quaternion_order'], 'unknown')
        self.assertEqual(result['interpretation']['signal_intent'], 'unassigned')
        self.assertFalse(result['robot_execution_allowed'])
        self.assertFalse(result['retargeting_verified'])
        self.assertEqual(path.read_bytes(), original)
        report = capsule.inspect_capsule(path)
        self.assertEqual(report['array_summary']['dof_pos']['shape'], [3, 29])
        self.assertEqual(report['root_rotation_norm']['min'], 1.)
        json.dumps(report, allow_nan=False)

    def test_float32_and_big_endian_buffers_are_decoded_explicitly(self):
        result = capsule.load_capsule(self.archive(motion_pickle(dtype='f4', endian='>')))
        self.assertAlmostEqual(result['arrays']['root_pos'][0][2], .8, places=6)

    def test_empty_incomplete_and_trailing_pickle_inputs_are_rejected(self):
        for data in (b'', b'PK\x03\x04broken'):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError): capsule.load_capsule(self.path)
        for raw in (motion_pickle()[:-1], motion_pickle() + b'junk'):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(raw))

    def test_arbitrary_globals_and_persistent_or_extension_opcodes_are_rejected(self):
        malicious = b'\x80\x04cbuiltins\neval\n(' + text("__import__('os').system('not-run')") + b'tR.'
        with patch('os.system', side_effect=AssertionError('Must not execute')):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(malicious))
        for raw in (b'\x80\x04Psecret\n.', b'\x80\x04\x82\x01.'):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(raw))

    def test_large_memo_index_is_rejected_before_allocation(self):
        raw = b'\x80\x04Nr' + struct.pack('<I', 0xffffffff) + b'.'
        with self.assertRaisesRegex(ValueError, 'memo index'):
            capsule.load_capsule(self.archive(raw))

    def test_object_dtypes_fortran_buffers_and_unbuilt_arrays_are_rejected(self):
        for raw in (motion_pickle().replace(text('f8'), text('O8'), 1), motion_pickle(fortran=True),
                    motion_pickle().replace(b'tb', b't', 1)):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(raw))

    def test_shapes_nonfinite_and_metadata_mismatch_are_rejected(self):
        for raw in (motion_pickle(root_shape=(1, 9)),
                    motion_pickle(root_values=[float('nan')] + [0.] * 8),
                    motion_pickle(root_values=[float('inf')] + [0.] * 8),
                    motion_pickle(fps=50.)):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(raw))
        for change in ({'frame_count': 4}, {'input_fps': 50.}, {'start_seconds': 1.}):
            meta = metadata(); meta['result'].update(change)
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(meta=meta))

    def test_raw_lists_are_not_silently_accepted_as_numpy_arrays(self):
        raw = pickle.dumps({'fps': 100., 'root_pos': [[0., 0., .8]] * 3,
                            'root_rot': [[1., 0., 0., 0.]] * 3, 'dof_pos': [[0.] * 29] * 3}, protocol=4)
        with self.assertRaises(ValueError): capsule.load_capsule(self.archive(raw))

    def test_archive_paths_links_duplicates_and_member_limits(self):
        for name in ('../escape.txt', '/absolute.txt', 'C:/drive.txt', '..\\escape.txt'):
            with self.assertRaises(ValueError): capsule.load_capsule(self.archive(extra={name: b'x'}))
        linked = zipfile.ZipInfo('link'); linked.create_system = 3; linked.external_attr = 0o120777 << 16
        self.archive()
        with zipfile.ZipFile(self.path, 'a') as archive: archive.writestr(linked, b'target')
        with self.assertRaises(ValueError): capsule.load_capsule(self.path)
        self.archive()
        with patch.object(capsule, 'MAX_MEMBER_BYTES', 20):
            with self.assertRaises(ValueError): capsule.load_capsule(self.path)
        self.archive()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(self.path, 'a') as archive:
                archive.writestr('test_Metadata.json', json.dumps(metadata()))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            capsule.load_capsule(self.path)

    def test_repeated_array_builds_have_cumulative_resource_bounds(self):
        raw = b'\x80\x04}(' + b''.join(text(str(i)) + array((3, 3), [0.] * 9) for i in range(17)) + b'u.'
        with self.assertRaisesRegex(ValueError, 'Too many numeric arrays'):
            capsule.load_capsule(self.archive(raw))
        raw = b'\x80\x04}(' + b''.join(text(str(i)) + array((3, 29), [0.] * 87) for i in range(3)) + b'u.'
        with patch.object(capsule, 'MAX_ARRAY_VALUES', 100):
            with self.assertRaisesRegex(ValueError, 'Total decoded numeric values'):
                capsule.load_capsule(self.archive(raw))

    def test_oversized_numeric_metadata_fails_without_integer_overflow(self):
        meta = metadata(); meta['files'][0]['fps'] = 10**400
        with self.assertRaisesRegex(ValueError, 'finite numeric'):
            capsule.load_capsule(self.archive(meta=meta))

    def test_wrong_target_and_missing_referenced_motion_are_rejected(self):
        meta = metadata(); meta['target_robot']['variant'] = 'g1_23dof'
        with self.assertRaises(ValueError): capsule.load_capsule(self.archive(meta=meta))
        meta = metadata(); meta['files'][0]['path'] = '../escape.pkl'
        with self.assertRaises(ValueError): capsule.load_capsule(self.archive(meta=meta))
        meta['files'][0]['path'] = 'missing.pkl'
        with self.assertRaises(ValueError): capsule.load_capsule(self.archive(meta=meta))


if __name__ == '__main__':
    unittest.main()
