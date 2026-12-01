"""Actual local child/JSONL tests; its audit hook forbids all sockets."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

from learned_arm_client import LearnedArmClient
from learned_arm_registry import LearnedArmRegistry
from learned_fixture import build_library

WORKSPACE=Path(__file__).resolve().parents[2]


class ProcessTests(unittest.TestCase):
    def setUp(self):
        runs=WORKSPACE/'gesture_lab/runs';runs.mkdir(exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='arm-fixture-',dir=runs)
        self.addCleanup(temporary.cleanup)
        manifest,labels,_=build_library(Path(temporary.name),workspace=WORKSPACE)
        self.registry=LearnedArmRegistry(manifest,labels_path=labels)
        self.binding=self.registry.resolve('HOIST_UP')
        self.client=LearnedArmClient(sys.executable,manifest=manifest,labels=labels,run_dir=temporary.name)
        self.client.start();self.addCleanup(self.client.close)
        time.sleep(.4)

    def wait(self,predicate,timeout=3.,heartbeat=False):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if heartbeat:self.client.heartbeat('test-session')
            if predicate():return
            time.sleep(.02)
        self.fail('Timed out: '+str(self.client.snapshot()))

    def request(self,operation,**payload):
        identity=self.client.submit(operation,'test-session',**payload)
        results=[]
        def complete():
            results.extend(self.client.poll())
            return any(r.get('request_id')==identity for r in results)
        self.wait(complete)
        return next(r for r in results if r.get('request_id')==identity)

    def prepare(self):
        reply=self.request('prepare',intent='HOIST_UP',artifact_sha256=self.binding['artifact_sha256'])
        self.assertTrue(reply['ok'],reply)

    def phase(self):
        return ((self.client.snapshot().get('status') or {}).get('controller') or {}).get('phase')

    def test_actual_child_completes_no_network_and_no_physical_claim(self):
        self.prepare()
        reply=self.request('start',artifact_sha256=self.binding['artifact_sha256'])
        self.assertTrue(reply['ok'],reply)
        self.wait(lambda:self.phase()=='completed_unverified',timeout=8.,heartbeat=True)
        status=self.client.snapshot()['status']
        self.assertGreater(status['published_packets'],100)
        self.assertFalse(status['physical_motion_completed'])
        self.assertEqual(status['source'],'mock_transport')
        self.assertEqual(status['controller']['weight'],0.)

    def test_lost_app_lease_returns_zero_weight(self):
        self.prepare()
        self.assertTrue(self.request('start',artifact_sha256=self.binding['artifact_sha256'])['ok'])
        self.wait(lambda:self.phase()=='cancelled_unverified',timeout=3.)
        status=self.client.snapshot()['status']['controller']
        self.assertEqual(status['weight'],0.)
        self.assertIn('lease expired',status['reason'])

    def test_arbitrary_targets_and_wrong_artifact_cannot_start(self):
        reply=self.request('prepare',intent='HOIST_UP',artifact_sha256='0'*64)
        self.assertFalse(reply['ok'])
        reply=self.request('start',artifact_sha256=self.binding['artifact_sha256'],targets=[0]*14)
        self.assertFalse(reply['ok'])
        self.assertEqual(self.client.snapshot()['status']['published_packets'],0)


if __name__=='__main__':unittest.main()
