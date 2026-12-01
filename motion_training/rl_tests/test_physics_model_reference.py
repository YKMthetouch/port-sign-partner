"""A model SHA alone must not silently permit changed collision meshes."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from physics_model_reference import make_physics_model_reference, resolve_physics_model, file_sha


class PhysicsModelReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        (self.root/'meshes').mkdir(); self.mesh = self.root/'meshes/hand.STL'
        self.mesh.write_bytes(b'synthetic mesh identity fixture, not a real STL')
        self.xml = self.root/'model.xml'
        self.xml.write_text('<mujoco><compiler meshdir="meshes"/><asset><mesh name="hand" file="hand.STL"/></asset></mujoco>', encoding='utf8')
        self.manifest = self.root/'meshes.json'
        self.spec = make_physics_model_reference(self.xml, self.manifest, profile='g1_29_arms14',
            hand_model='synthetic-test-only', rubber_hand_collision_enabled=True, root=self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_model_and_referenced_assets_are_bound(self):
        self.assertEqual(resolve_physics_model(self.spec, profile='g1_29_arms14', root=self.root), self.xml)

    def test_xml_or_mesh_change_rejected_even_without_changing_the_other(self):
        self.mesh.write_bytes(b'different mesh')
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            resolve_physics_model(self.spec, root=self.root)
        self.mesh.write_bytes(b'synthetic mesh identity fixture, not a real STL')
        self.xml.write_text('<mujoco/>', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            resolve_physics_model(self.spec, root=self.root)

    def test_rehashed_incomplete_asset_manifest_is_rejected(self):
        self.manifest.write_text(json.dumps({'format':'g1_physics_mesh_manifest/v1','meshes':[]}), encoding='utf8')
        self.spec['mesh_manifest_sha256'] = file_sha(self.manifest)
        with self.assertRaisesRegex(ValueError, 'exactly match XML'):
            resolve_physics_model(self.spec, root=self.root)

    def test_wrong_profile_and_nonmatching_manifest_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, 'profile mismatch'):
            resolve_physics_model(self.spec, profile='g1_23_arms10', root=self.root)
        self.spec['mesh_manifest_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            resolve_physics_model(self.spec, root=self.root)

    def test_duplicate_mesh_entries_are_rejected(self):
        value = json.loads(self.manifest.read_bytes())
        value['meshes'].append(deepcopy(value['meshes'][0]))
        self.manifest.write_text(json.dumps(value), encoding='utf8')
        self.spec['mesh_manifest_sha256'] = file_sha(self.manifest)
        with self.assertRaisesRegex(ValueError, 'exactly match XML'):
            resolve_physics_model(self.spec, root=self.root)


if __name__ == '__main__':
    unittest.main()
