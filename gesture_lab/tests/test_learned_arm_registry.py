from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from learned_arm_registry import LearnedArmRegistry
from custom_motion_registry import RegistryError
from learned_fixture import build_library


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.manifest,self.labels,self.data=build_library(self.root)
        self.registry=LearnedArmRegistry(self.manifest,labels_path=self.labels,workspace=self.root)

    def test_fixture_resolves_with_all_provenance(self):
        binding,artifact=self.registry.load('HOIST_UP')
        self.assertEqual(binding['reference_id'],'2611280005_3')
        self.assertFalse(binding['label_assignment_confirmed'])
        self.assertTrue(binding['simulation_validated'])
        self.assertEqual(len(artifact['frames']),101)

    def test_live_label_gate_and_missing_motion(self):
        with self.assertRaisesRegex(RegistryError,'reference_labels_need_onsite_review'):
            self.registry.resolve('HOIST_UP',require_label_confirmation=True)
        self.assertEqual(self.registry.snapshot()['available_count'],1)

    def test_capture_checkpoint_and_targets_each_bound_to_hash(self):
        for key in ('source_archive_path','checkpoint_path','artifact_path','evaluation_report_path'):
            with self.subTest(key=key):
                path=self.root/self.data['motions'][0][key];original=path.read_bytes()
                path.write_bytes(original+b' ')
                with self.assertRaisesRegex(RegistryError,'artifact_hash_mismatch'):self.registry.resolve('HOIST_UP')
                path.write_bytes(original)

    def test_report_cannot_pass_a_different_target_array(self):
        item=self.data['motions'][0];path=self.root/item['evaluation_report_path']
        report=json.loads(path.read_text());report['targets_sha256']='0'*64
        raw=json.dumps(report).encode();path.write_bytes(raw)
        item['evaluation_report_sha256']=hashlib.sha256(raw).hexdigest()
        apath=self.root/item['artifact_path'];artifact=json.loads(apath.read_text())
        artifact['provenance']['evaluation_report_sha256']=item['evaluation_report_sha256']
        raw=json.dumps(artifact).encode();apath.write_bytes(raw);item['artifact_sha256']=hashlib.sha256(raw).hexdigest()
        self.manifest.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(RegistryError,'physics_report_targets_mismatch'):self.registry.resolve('HOIST_UP')

    def test_cannot_escape_workspace(self):
        self.data['motions'][0]['source_archive_path']='../outside.fixture'
        self.manifest.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(RegistryError,'artifact_outside_workspace'):self.registry.resolve('HOIST_UP')

    def test_polling_snapshot_never_reads_files_or_rehashes(self):
        with patch.object(Path,'open',side_effect=AssertionError('No disk IO while polling')), \
             patch.object(Path,'stat',side_effect=AssertionError('No stat while polling')), \
             patch.object(self.registry,'resolve',side_effect=AssertionError('No validation while polling')):
            for _ in range(100):
                snapshot=self.registry.snapshot()
                self.assertEqual(snapshot['available_count'],1)
                self.assertTrue(snapshot['cache_only'])
                self.assertTrue(snapshot['execution_revalidates_artifacts'])
            snapshot['bindings'].clear()
            self.assertTrue(self.registry.snapshot()['bindings'])

    def test_idle_refresh_is_explicit_but_execution_still_rechecks_every_time(self):
        original=self.registry.snapshot()
        path=self.root/self.data['motions'][0]['artifact_path']
        path.write_bytes(path.read_bytes()+b' ')
        self.assertEqual(self.registry.snapshot()['available_count'],1)
        with self.assertRaisesRegex(RegistryError,'artifact_hash_mismatch'):self.registry.load('HOIST_UP')
        with self.assertRaisesRegex(RegistryError,'registry_refresh_requires_idle'):self.registry.refresh_snapshot()
        with self.assertRaisesRegex(RegistryError,'registry_refresh_requires_idle'):self.registry.refresh_snapshot(idle_confirmed=1)
        refreshed=self.registry.refresh_snapshot(idle_confirmed=True)
        self.assertEqual(refreshed['available_count'],0)
        self.assertEqual(refreshed['cache_generation'],original['cache_generation']+1)

    def test_load_reads_artifact_and_report_exactly_once(self):
        entry=self.data['motions'][0]
        counted={self.root/entry['artifact_path']:0,self.root/entry['evaluation_report_path']:0}
        actual_open=Path.open
        def track(path,*args,**kwargs):
            if path in counted:counted[path]+=1
            return actual_open(path,*args,**kwargs)
        with patch.object(Path,'open',track):
            binding,artifact=self.registry.load('HOIST_UP')
        self.assertEqual(list(counted.values()),[1,1])
        self.assertEqual(binding['artifact_sha256'],entry['artifact_sha256'])
        self.assertEqual(len(artifact['frames']),101)
        artifact['frames'][0][0]=999
        self.assertNotEqual(self.registry.load('HOIST_UP')[1]['frames'][0][0],999)

    def test_mutation_after_read_does_not_replace_validated_payload(self):
        path=self.root/self.data['motions'][0]['artifact_path']
        validated=path.read_bytes()
        alternate=json.loads(validated);alternate['frames'][0][0]=999
        replacement=json.dumps(alternate).encode()
        actual_read=self.registry._hashed_object
        def mutate_after(path_value,sha):
            result=actual_read(path_value,sha)
            if result[0]==path:path.write_bytes(replacement)
            return result
        with patch.object(self.registry,'_hashed_object',mutate_after):
            _,artifact=self.registry.load('HOIST_UP')
        self.assertNotEqual(artifact['frames'][0][0],999)
        with self.assertRaisesRegex(RegistryError,'artifact_hash_mismatch'):self.registry.resolve('HOIST_UP')


if __name__=='__main__':unittest.main()
