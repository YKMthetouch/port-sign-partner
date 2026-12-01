"""Acquisition/release probe fault tests; fake clock/client, no DDS or robot."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import probe_arm_handoff as probe


class Registry:
    def __init__(self,*a,**k):pass
    def resolve(self,*a,**k):return {'intent':'STOP','artifact_sha256':'a'*64}


class FakeClient:
    def __init__(self,clock,scenario,**kwargs):
        self.clock=clock;self.scenario=scenario;self.profile=kwargs['profile'];self.mode=kwargs['mode']
        self.count=14 if self.profile=='g1_29_arms14' else 10
        self.closed=False;self.started_at=None;self.cancelled_at=None;self.cached=None
        self.pending=[];self.operations=[];self.heartbeats=[];self.prepares=0
        self.process=SimpleNamespace(poll=lambda:0 if self.closed else None)
    def start(self):return {'mode':self.mode,'profile':self.profile,'fixture':True}
    def status(self,force=False):
        at=self.clock[0]
        if not force and self.cached and at-self.cached['at']<.1:return deepcopy(self.cached)
        phase='idle'
        if self.started_at is not None:phase='acquiring'
        if self.cancelled_at is not None:phase='cancelled_unverified' if at-self.cancelled_at>=2.04 else 'releasing'
        if self.scenario=='tracking_zero' and self.started_at is not None:phase='tracking'
        if self.scenario=='early_release' and self.started_at is not None and at-self.started_at>.3:phase='releasing'
        tick=int(at*10000)
        if self.scenario=='repeat_post_tick' and phase=='cancelled_unverified':tick=42
        self.cached={'mode':self.mode,'at':at,'error':'synthetic error' if self.scenario=='worker_error' and phase=='cancelled_unverified' else None,
            'condition':{'verified':not (self.scenario=='condition_lost' and phase=='cancelled_unverified')},
            'controller':{'phase':phase,'frame':0,'weight':0. if phase=='cancelled_unverified' else .5,
                'reason':'cancel' if self.cancelled_at is not None else 'lease expired' if phase=='releasing' else None},
            'measured_arm':{'q':[0.]*self.count,'dq':[0.]*self.count,'tau_est':[0.]*self.count,
                'tick':tick,'received_at':at,'fresh':True,'source':'mock_fixture'}}
        return deepcopy(self.cached)
    def submit(self,operation,session,**payload):
        self.operations.append((operation,self.clock[0]));identity=str(len(self.operations));ok=True;error=None
        if operation=='prepare':
            self.prepares+=1
            if self.scenario=='startup_retry' and self.prepares==1:
                ok=False;error='ContractError: At least ten distinct lowstate samples required'
        if operation=='start':
            self.started_at=self.clock[0];self.heartbeats_before_start=len(self.heartbeats)
        if operation=='cancel':self.cancelled_at=self.clock[0]
        reply={'request_id':identity,'operation':operation,'ok':ok,'status':self.status(force=True)}
        if error:reply['error']=error
        delay=1.6 if self.scenario=='delayed_start_ack' and operation=='start' else 0.
        self.pending.append((self.clock[0]+delay,reply));return identity
    def heartbeat(self,session):self.heartbeats.append(self.clock[0])
    def poll(self):
        replies=[v for at,v in self.pending if self.clock[0]>=at]
        self.pending=[(at,v) for at,v in self.pending if self.clock[0]<at]
        return replies
    def snapshot(self):return {'error':None,'status':self.status()}
    def close(self):self.closed=True


class ProbeTests(unittest.TestCase):
    def exercise(self,scenario='normal',profile='g1_29_arms14'):
        clock=[100.];holder=[]
        def factory(*a,**kwargs):
            result=FakeClient(clock,scenario,**kwargs);holder.append(result);return result
        def sleep(seconds):clock[0]+=seconds
        runs=probe.ROOT/'gesture_lab/runs'
        with tempfile.TemporaryDirectory(prefix='probe_unit_',dir=runs) as folder:
            output=Path(folder)/'probe'
            self.assertTrue(output.resolve().is_relative_to(probe.ROOT))
            with patch.object(probe,'LearnedArmRegistry',Registry),patch.object(probe,'LearnedArmClient',factory),patch.object(probe,'now',lambda:clock[0]),patch.object(probe.time,'sleep',sleep):
                report=probe.run_probe(manifest='fixture',labels='fixture',profile=profile,output=output)
            self.assertTrue((output/'probe.json').is_file())
        return report,holder[0]

    def test_both_profiles_need_distinct_postrelease_samples_and_real_observation_span(self):
        for profile in ('g1_29_arms14','g1_23_arms10'):
            with self.subTest(profile=profile):
                report,client=self.exercise(profile=profile)
                self.assertTrue(report['passed_software_sequence'],report.get('error'))
                self.assertGreaterEqual(report['post_release_samples'],10)
                self.assertGreaterEqual(report['post_release_observation_span_seconds'],.9)
                ticks=[r['measurement']['tick'] for r in report['observations']]
                self.assertEqual(len(ticks),len(set(ticks)))
                self.assertFalse(report['physical_motion_completed'])
                self.assertFalse(report['firmware_handoff_verified'])
                self.assertTrue(client.closed)

    def test_initial_missing_ten_samples_can_retry_before_any_start(self):
        report,client=self.exercise('startup_retry')
        self.assertTrue(report['passed_software_sequence'],report.get('error'))
        self.assertEqual(report['prepare_attempts'],2)
        self.assertEqual([op for op,_ in client.operations][:3],['prepare','prepare','start'])

    def test_delayed_start_ack_does_not_renew_lease_or_get_classified_as_a_success(self):
        report,client=self.exercise('delayed_start_ack')
        self.assertFalse(report['passed_software_sequence'])
        self.assertRegex(report['error'],'stale|future')
        self.assertEqual(len(client.heartbeats),client.heartbeats_before_start)
        self.assertTrue(client.closed)

    def test_tracking_phase_at_frame_zero_is_already_too_late(self):
        report,client=self.exercise('tracking_zero')
        self.assertFalse(report['passed_software_sequence'])
        self.assertIn('entered a learned gesture',report['error'])
        self.assertTrue(client.closed)

    def test_unexpected_guard_release_is_not_misreported_as_the_planned_probe(self):
        report,client=self.exercise('early_release')
        self.assertFalse(report['passed_software_sequence'])
        self.assertIn('before the scheduled',report['error'])
        self.assertFalse(any(op=='cancel' for op,_ in client.operations))
        self.assertTrue(client.closed)

    def test_live_requires_explicit_enable_and_interface_before_client_creation(self):
        for fields in ({},{'enable_arm_output':True},{'interface_address':'fixture'}):
            with self.subTest(fields=fields),patch.object(probe,'LearnedArmClient') as client:
                with self.assertRaisesRegex(ValueError,'Live requires explicit'):
                    probe.run_probe(manifest='fixture',labels='fixture',profile='g1_29_arms14',output='unused',mode='live',**fields)
                client.assert_not_called()

    def test_repeated_lowstate_does_not_count_as_postrelease_observation(self):
        report,client=self.exercise('repeat_post_tick')
        self.assertFalse(report['passed_software_sequence'])
        self.assertIn('Distinct fresh post-release',report['error'])
        after=[r for r in report['observations'] if r['phase']=='cancelled_unverified']
        self.assertEqual(len(after),1)
        self.assertTrue(client.closed)

    def test_worker_error_and_lost_condition_cannot_pass_after_terminal_release(self):
        for scenario in ('worker_error','condition_lost'):
            with self.subTest(scenario=scenario):
                report,client=self.exercise(scenario)
                self.assertFalse(report['passed_software_sequence'])
                self.assertTrue(client.closed)

    def test_consumer_rechecks_sample_age_and_vectors(self):
        clock=[100.];client=FakeClient(clock,'normal',profile='g1_29_arms14',mode='mock')
        state=client.status();state['at']=100.15
        with self.assertRaisesRegex(RuntimeError,'stale at the consumer'):
            probe._checked_state(state,100.15,mode='mock',profile='g1_29_arms14')
        self.assertIsNone(probe._checked_state(state,100.15,mode='mock',profile='g1_29_arms14',require_measurement=False)[1])
        state=client.status(force=True);state['measured_arm']['q']=[float('nan')]*14
        with self.assertRaisesRegex(RuntimeError,'Invalid arm observation vector'):
            probe._checked_state(state,100.,mode='mock',profile='g1_29_arms14')


if __name__=='__main__':unittest.main()
