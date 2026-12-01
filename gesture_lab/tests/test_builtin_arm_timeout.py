"""Action ACK deadlines and shutdown draining with fake clocks/SDK only."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from robot_bridge import RobotBridge
from desk_runtime import DeskRuntime


class Arm:
    def __init__(self,clock,delay=0.,code=0):
        self.clock=clock;self.delay=delay;self.code=code;self.timeouts=[];self.calls=[];self.timeout=None
    def SetTimeout(self,value):self.timeout=value;self.timeouts.append(value)
    def ExecuteAction(self,identity):
        self.calls.append((identity,self.timeout));self.clock[0]+=self.delay
        return self.code


class ArmTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.clock=[100.]
        p=patch('robot_bridge.time.monotonic',lambda:self.clock[0]);p.start();self.addCleanup(p.stop)
        self.bridge=object.__new__(RobotBridge)
        self.bridge.mode='live';self.bridge.source='live_sdk';self.bridge.audio_only=False
        self.bridge.require_builtin_actions=True;self.bridge.rpc_timeout=2.
        self.bridge.cache={};self.bridge.session_id=None;self.bridge.blocked_calls=[]
        self.bridge.arm=Arm(self.clock)
    def request(self,operation='gesture',lifetime=12.,identity='q1'):
        return {'version':1,'session_id':'s','proposal_id':'p','request_id':identity,
                'operation':operation,'payload':{'name':'x-ray'} if operation=='gesture' else {},
                'expires_at':self.clock[0]+lifetime}
    def test_delayed_action_and_release_ack_use_ten_seconds_then_restore_two(self):
        for operation in ('gesture','release'):
            self.bridge.arm.delay=8.5
            result=self.bridge.handle(self.request(operation,identity=operation))
            self.assertEqual(result['status'],'ok')
            self.assertEqual(result['arm_rpc_timeout_seconds'],10.)
            self.assertAlmostEqual(result['arm_rpc_elapsed_ms'],8500.)
            self.assertEqual(self.bridge.arm.timeout,2.)
            self.assertFalse(result['physical_motion_completed'])
        self.assertEqual(self.bridge.arm.calls,[(24,10.),(99,10.)])
    def test_deadline_caps_sdk_wait_and_late_ack_is_not_success_or_retried(self):
        self.bridge.arm.delay=3.6
        request=self.request(lifetime=3.5)
        result=self.bridge.handle(request)
        self.assertEqual(result['status'],'expired')
        self.assertEqual(result['code'],0)
        self.assertTrue(result['execution_uncertain'])
        self.assertEqual(self.bridge.arm.calls,[(24,3.5)])
        self.assertEqual(self.bridge.arm.timeout,2.)
        duplicate=self.bridge.handle(request)
        self.assertTrue(duplicate['duplicate']);self.assertEqual(len(self.bridge.arm.calls),1)
    def test_non_builtin_bridge_keeps_configured_budget_and_expired_calls_nothing(self):
        self.bridge.require_builtin_actions=False
        result=self.bridge.handle(self.request())
        self.assertEqual(result['arm_rpc_timeout_seconds'],2.)
        self.bridge.handle(self.request(lifetime=0.,identity='expired'))
        self.assertEqual(len(self.bridge.arm.calls),1)

    def test_builtin_shutdown_allows_pending_action_and_release_without_changing_other_backends(self):
        for backend,expected in (('builtin',20.),('registered',6.),('learned_arm',6.)):
            clock=[100.]
            class Flow:
                def snapshot(self):return {'owns_bridge':clock[0]<120.,'motion_dispatched':True}
                def stop(self,reason):pass
                def tick(self):pass
            runtime=object.__new__(DeskRuntime);runtime.motion_backend=backend
            runtime._custom_motion=Flow();runtime._session=SimpleNamespace(session_id='fixture')
            recorded=[];runtime._record=recorded.append
            def sleep(seconds):clock[0]+=seconds
            with patch('desk_runtime.time.monotonic',lambda:clock[0]),patch('desk_runtime.time.sleep',sleep):
                runtime._drain_custom_stop('test_shutdown')
            self.assertAlmostEqual(clock[0]-100.,expected,places=1)
            self.assertEqual(recorded[-1]['stop_status']['owns_bridge'],backend!='builtin')


if __name__=='__main__':unittest.main()
