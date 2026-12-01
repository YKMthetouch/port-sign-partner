"""Motion discovery and HTTP review never dispatch anything to a robot."""
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'motion_training/tests'))
from test_capsule_import import metadata, motion_pickle
from motion_library import MotionLibrary
from desk import DeskServer


class NoActions:
    def action(self, value): raise AssertionError('Review must not call actions')


class MotionLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bindings = self.root / 'bindings.json'
        self.preview_index = self.root / 'preview_index.json'
        self.preview_root = self.root / 'previews'
        self.library = MotionLibrary(self.root, self.bindings, self.preview_index, self.preview_root)

    def fixture(self, name='record_7.zip', title='7'):
        path = self.root / name
        meta = metadata(); meta['title'] = title
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('test_Metadata.json', json.dumps(meta))
            archive.writestr('test_RobotMotion.pkl', motion_pickle())
        return path

    def test_empty_invalid_ready_are_distinguished_without_guessing_labels(self):
        (self.root/'record_1.zip').touch()
        (self.root/'record_2.zip').write_bytes(b'not a zip')
        self.fixture()
        state = self.library.catalog()
        self.assertEqual([c['state'] for c in state['clips']], ['empty', 'invalid', 'ready_raw'])
        clip = state['clips'][-1]
        self.assertEqual(clip['fps'], 100.)
        self.assertEqual(clip['frame_count'], 3)
        self.assertIsNone(clip['mapping']['intent'])
        data = self.library.load(clip['id'])
        self.assertEqual(len(data['arrays']['dof_pos'][0]), 29)
        self.assertEqual(data['interpretation']['joint_order'], 'unknown')
        self.assertFalse(data['robot_execution_allowed'])

    def test_copy_completion_is_visible_on_refresh(self):
        (self.root/'record_7.zip').touch()
        self.assertEqual(self.library.catalog()['clips'][0]['state'], 'empty')
        self.fixture()
        self.assertEqual(self.library.catalog()['clips'][0]['state'], 'ready_raw')

    def test_mapping_requires_exact_archive_hash_and_never_enables_execution(self):
        path = self.fixture()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.bindings.write_text(json.dumps({'version':1,'bindings':{'record_7':{
            'intent':'WORK_COMPLETE','archive_sha256':digest,'confirmed_by':'synthetic-test'}}}))
        clip = self.library.catalog()['clips'][0]
        self.assertEqual(clip['mapping']['status'], 'assigned_review_only')
        self.assertFalse(self.library.load('record_7')['robot_execution_allowed'])
        self.fixture(title='changed recording')
        clip = self.library.catalog()['clips'][0]
        self.assertEqual(clip['mapping']['status'], 'source_changed')
        self.assertIsNone(clip['mapping']['intent'])

    def test_invalid_mapping_cannot_be_used_or_block_numeric_review(self):
        self.fixture()
        self.bindings.write_text('{invalid')
        result = self.library.catalog()
        self.assertTrue(result['binding_error'])
        self.assertIsNone(self.library.load('record_7')['mapping']['intent'])

    def test_unknown_identity_and_paths_are_rejected(self):
        self.fixture()
        for name in ('../record_7', 'record_7.zip', '/record_7', 'record_7%2f', 'C:\\record_7'):
            with self.assertRaises(ValueError): self.library.load(name)
        with self.assertRaises(KeyError): self.library.load('unknown')

    def preview(self):
        path = self.fixture()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.preview_root.mkdir()
        preview = {'format':'g1_conditional_fk_preview/v1','archive_sha256':digest,
            'fps':100.,'frame_count':3,'profile_applies_to_recording':'unconfirmed',
            'robot_execution_allowed':False,'body_names':['pelvis','hand'], 'edges':[['pelvis','hand']],
            'frames':[{'pelvis':[0,0,.8],'hand':[0,.2,1.2]} for _ in range(3)]}
        target = self.preview_root/'body.json'
        target.write_text(json.dumps(preview))
        self.preview_index.write_text(json.dumps({'version':1,'previews':{'record_7':{
            'archive_sha256':digest,'path':'body.json'}}}))
        return target, preview

    def test_conditional_preview_requires_matching_hash_frames_and_numeric_points(self):
        path, preview = self.preview()
        self.assertEqual(self.library.load('record_7')['kinematic_preview_url'], '/api/motions/record_7/kinematics')
        self.assertEqual(len(self.library.kinematics('record_7')['frames']), 3)
        for field, invalid in [('archive_sha256','f'*64), ('frame_count',4), ('robot_execution_allowed',True)]:
            changed = {**preview, field:invalid}; path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError): self.library.kinematics('record_7')
        preview['frames'][0]['hand'][0] = float('nan')
        path.write_text(json.dumps(preview))
        with self.assertRaises(ValueError): self.library.kinematics('record_7')

    def test_replaced_recording_cannot_reuse_old_fk_and_index_cannot_expose_other_files(self):
        self.preview()
        self.fixture(title='different capture')
        self.assertNotIn('kinematic_preview_url', self.library.load('record_7'))
        with self.assertRaises(KeyError): self.library.kinematics('record_7')
        digest = hashlib.sha256((self.root/'record_7.zip').read_bytes()).hexdigest()
        self.preview_index.write_text(json.dumps({'version':1,'previews':{'record_7':{
            'archive_sha256':digest,'path':'../bindings.json'}}}))
        self.assertNotIn('kinematic_preview_url', self.library.load('record_7'))

    def test_http_catalog_and_numeric_data_are_read_only_and_same_origin(self):
        self.fixture()
        server = DeskServer(NoActions(), 0)
        server.motion_library = self.library
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
        thread.start()
        def request(path, headers=None):
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            try:
                connection.request('GET', path, headers=headers or {})
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally: connection.close()
        try:
            status, result = request('/api/motions')
            self.assertEqual(status, 200)
            self.assertEqual(result['clips'][0]['id'], 'record_7')
            status, result = request('/api/motions/record_7')
            self.assertEqual(status, 200)
            self.assertFalse(result['robot_execution_allowed'])
            self.assertEqual(request('/api/motions/no-such-clip')[0], 404)
            self.assertEqual(request('/api/motions/../record_7')[0], 409)
            self.assertEqual(request('/api/motions', {'Origin':'https://example.invalid'})[0], 403)
        finally:
            server.shutdown(); server.server_close(); thread.join(2)
        self.assertFalse(thread.is_alive())


if __name__ == '__main__': unittest.main()
