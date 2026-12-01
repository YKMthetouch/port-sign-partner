from copy import deepcopy
import unittest

from learned_motion_workflow import LearnedMotionWorkflow
from custom_motion_registry import RegistryError


class Clock:
    value=10.
    def __call__(self):return self.value


class Registry:
    def __init__(self):self.sha='a'*64
    def resolve(self,intent,**kwargs):
        return {'intent':intent,'artifact_sha256':self.sha,'reference_id':'capture','duration_seconds':4.4}


class Audio:
    def __init__(self):self.requests=[];self.responses=[]
    def snapshot(self):return {'ready':True,'busy':False,'mode':'mock','source':'mock_sdk'}
    def submit(self,request):
        self.requests.append(request)
        self.responses.append({**{k:request[k] for k in ('session_id','proposal_id','request_id','operation')},
            'version':1,'status':'ok','code':0,'source':'mock_sdk','api_called':False,
            'audio_duration_seconds':.1,'physical_motion_completed':False})
    def poll(self):
        values,self.responses=self.responses,[];return values


class Arm:
    mode='mock'
    def __init__(self,*args,**kwargs):
        self.commands=[];self.replies=[];self.phase='idle';self.ready=True;self.age=0.;self.error=None
        self.heartbeats=0;self.closed=False
    def start(self):return {'mode':'mock'}
    def submit(self,op,session_id,**payload):
        identity=str(len(self.commands)+1)
        self.commands.append({'operation':op,**payload})
        if op=='start':self.phase='tracking'
        if op=='cancel':self.phase='cancelled_unverified'
        self.replies.append({'request_id':identity,'operation':op,'ok':True})
        return identity
    def heartbeat(self,session_id):self.heartbeats+=1
    def snapshot(self):return {'ready':self.ready,'status_age_seconds':self.age,
        'status':{'controller':{'phase':self.phase},'error':self.error}}
    def poll(self):
        values,self.replies=self.replies,[];return values
    def close(self):self.closed=True


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.clock=Clock();self.registry=Registry();self.arm=Arm();self.audio=Audio();self.events=[]
        self.flow=LearnedMotionWorkflow(self.audio,self.registry,self.arm,self.events.append,self.clock)

    def start(self,source='text',**kwargs):
        return self.flow.start('HOIST_UP',source,'command','session',**kwargs)

    def begin_motion(self):
        self.start();self.flow.tick();self.flow.tick()
        self.clock.value+=.41;self.flow.tick();self.flow.tick()

    def test_three_modalities_share_audio_then_trained_arm_and_no_queue(self):
        for source in ('text','voice','camera'):
            with self.subTest(source=source):
                self.setUp();self.start(source,reference_id='capture' if source=='camera' else None)
                self.assertEqual(self.arm.commands[-1]['operation'],'prepare')
                self.flow.tick();self.flow.tick()
                self.assertEqual(self.flow.snapshot()['phase'],'echo_settling')
                self.assertEqual(len(self.arm.commands),1)
                self.clock.value+=.41;self.flow.tick();self.flow.tick()
                self.assertEqual(self.arm.commands[-1]['operation'],'start')
                self.assertEqual(self.flow.snapshot()['phase'],'motion_wait')
                rejected=self.flow.start('MOVE_LEFT','text','another','session')
                self.assertEqual(rejected['start_rejected'],'workflow_busy_or_stopped')
                self.arm.phase='completed_unverified';self.flow.tick();self.flow.tick()
                self.assertEqual(self.flow.snapshot()['phase'],'finished_unverified')
                self.assertFalse(self.flow.snapshot()['physical_motion_completed'])
                self.assertEqual(sum(e['kind']=='learned_motion_finished' for e in self.events),1)

    def test_stop_during_echo_never_starts_motion(self):
        self.start();self.flow.tick();self.flow.tick();self.flow.stop()
        self.clock.value+=1;self.flow.tick()
        self.assertNotIn('start',[c['operation'] for c in self.arm.commands])
        self.assertEqual(self.flow.snapshot()['phase'],'stopped_unverified')

    def test_camera_reference_mismatch_blocks(self):
        state=self.start('camera',reference_id='different')
        self.assertEqual(state['reason'],'camera_reference_binding_mismatch')
        self.assertFalse(self.arm.commands)

    def test_changed_artifact_after_echo_cannot_execute(self):
        self.start();self.flow.tick();self.flow.tick()
        self.registry.sha='b'*64;self.clock.value+=1;self.flow.tick()
        self.assertEqual(self.flow.snapshot()['phase'],'failed')
        self.assertNotIn('start',[c['operation'] for c in self.arm.commands])

    def test_dead_worker_has_bounded_release_wait_and_uncertain_status(self):
        self.begin_motion();self.arm.ready=False;self.flow.tick()
        self.assertEqual(self.flow.snapshot()['phase'],'releasing')
        self.clock.value+=4.6;self.flow.tick()
        self.assertEqual(self.flow.snapshot()['phase'],'failed')
        self.assertTrue(self.flow.snapshot()['requires_operator_check'])
        self.assertFalse(self.flow.snapshot()['owns_bridge'])

    def test_final_zero_write_error_cannot_be_reported_as_completed(self):
        self.begin_motion();self.arm.phase='completed_unverified';self.arm.error='write failed'
        self.flow.tick()
        self.assertNotEqual(self.flow.snapshot()['phase'],'finished_unverified')
        self.assertTrue(self.flow.snapshot()['requires_operator_check'])


if __name__=='__main__':unittest.main()
