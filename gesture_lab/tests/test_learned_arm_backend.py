"""Controller fault tests, with no SDK, network, or physical robot."""
from copy import deepcopy
import math
import unittest

from learned_arm_backend import LearnedArmController,validate_trajectory
from learned_arm_contract import ContractError,get_profile,WEIGHT_INDEX,validate_packet


def fixture(profile='g1_29_arms14'):
    p=get_profile(profile)
    neutral=[.3,.25,0,.97,.15,0,0,.3,-.25,0,.97,-.15,0,0]
    if len(p.sdk_indices)==10:neutral=neutral[:5]+neutral[7:12]
    frames=[]
    for i in range(101):
        row=neutral.copy()
        row[0]+=.03*(1-math.cos(2*math.pi*i/100))
        frames.append(row)
    return {'format':'learned_arm_motion/v1','profile':profile,'joint_names':list(p.joint_names),
        'fps':50,'controller':{'kp':60,'kd':1.5,'dq':0,'tau':0},'frames':frames}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.artifact=fixture()
        self.controller=LearnedArmController(self.artifact)
        self.now=1.
        self.tick=0
        for _ in range(10):
            self.now+=.02
            self.observe()

    def observe(self,*,q=None,dq=None,tilt=0.,tick=None):
        c=self.controller
        if q is None:q=[c.packet['motor_cmd'][i]['q'] for i in c.profile.sdk_indices] if c.packet else c.frames[0]
        self.tick+=1
        n=len(q)
        c.observe({'tick':self.tick if tick is None else tick,'mode_machine':3,'mode_pr':0,
            'motor_count':35,'q':list(q),'dq':dq or [0.]*n,'tau_est':[0.]*n,'crc_valid':True},
            self.now,imu_rpy=[tilt,0.,0.])

    def start(self):
        packet=self.controller.start(self.now,controller_condition_verified=True)
        self.controller.publication_accepted(packet,self.now)

    def cycle(self,*,observe=True,heartbeat=True,dt=.02):
        self.now+=dt
        if observe:self.observe()
        if heartbeat:self.controller.heartbeat(self.now)
        packet=self.controller.step(self.now)
        if packet is not None:self.controller.publication_accepted(packet,self.now)
        return packet

    def test_completes_and_only_arm_slots_have_gains(self):
        self.start()
        packets=[]
        for _ in range(400):
            packet=self.cycle()
            if packet:
                validate_packet(packet)
                packets.append(packet)
            if self.controller.phase=='completed_unverified':break
        self.assertEqual(self.controller.phase,'completed_unverified')
        self.assertEqual(packets[-1]['motor_cmd'][WEIGHT_INDEX]['q'],0.)
        self.assertFalse(self.controller.snapshot()['physical_motion_completed'])
        self.assertEqual(self.controller.snapshot()['frame'],100)

    def test_neutral_offset_eases_and_returns(self):
        q=[v+.04 for v in self.controller.frames[0]]
        self.observe(q=q)
        self.start()
        self.assertEqual([self.controller.packet['motor_cmd'][i]['q'] for i in self.controller.profile.sdk_indices],q)
        for _ in range(80):self.cycle()
        self.assertEqual(self.controller.phase,'tracking')

    def test_initial_error_and_unverified_controller_block_start(self):
        with self.assertRaises(ContractError):self.controller.start(self.now)
        q=list(self.controller.frames[0]);q[0]+=.06
        self.observe(q=q)
        with self.assertRaisesRegex(ContractError,'Initial arms'):self.start()
        self.assertEqual(self.controller.phase,'idle')

    def test_stale_state_freezes_target_then_zeroes_weight(self):
        self.start()
        for _ in range(90):self.cycle()
        for _ in range(8):self.cycle(observe=False)
        self.assertEqual(self.controller.phase,'releasing')
        last=self.controller.packet
        weights=[]
        for _ in range(125):
            packet=self.cycle(observe=False)
            if packet:
                weights.append(packet['motor_cmd'][29]['q'])
                for i in self.controller.profile.sdk_indices:
                    self.assertEqual(packet['motor_cmd'][i],last['motor_cmd'][i])
        self.assertEqual(weights[-1],0)
        self.assertEqual(weights,sorted(weights,reverse=True))
        self.assertEqual(self.controller.phase,'cancelled_unverified')

    def test_duplicate_state_does_not_keep_motion_alive(self):
        self.start()
        fixed=self.tick
        for _ in range(7):
            self.now+=.02;self.observe(tick=fixed);self.controller.heartbeat(self.now);self.controller.step(self.now)
        self.assertEqual(self.controller.phase,'releasing')

    def test_lost_parent_lease_releases_even_with_fresh_telemetry(self):
        self.start()
        for _ in range(17):self.cycle(heartbeat=False)
        self.assertEqual(self.controller.phase,'releasing')
        self.assertIn('lease expired',self.controller.reason)

    def test_scheduler_stall_does_not_jump_frames(self):
        self.start()
        for _ in range(80):self.cycle()
        before=self.controller.snapshot()['frame']
        self.cycle(dt=.2)
        self.assertEqual(self.controller.phase,'releasing')
        self.assertEqual(self.controller.snapshot()['frame'],before)

    def test_tilt_triggers_release(self):
        self.start();self.now+=.02;self.observe(tilt=.21)
        self.controller.heartbeat(self.now);self.controller.step(self.now)
        self.assertEqual(self.controller.phase,'releasing')
        self.assertIn('tilt',self.controller.reason)

    def test_cancel_mid_motion_holds_target_and_never_restarts(self):
        self.start()
        for _ in range(90):self.cycle()
        frame=self.controller.snapshot()['frame']
        self.controller.cancel('operator_stop',self.now)
        for _ in range(125):self.cycle()
        self.assertEqual(self.controller.phase,'cancelled_unverified')
        self.assertEqual(self.controller.snapshot()['frame'],frame)
        with self.assertRaises(ContractError):self.start()

    def test_contract_rejects_fast_target_wrong_order_and_nonfinite(self):
        bad=deepcopy(self.artifact);bad['frames'][2][0]+=.2
        with self.assertRaises(ContractError):validate_trajectory(bad)
        bad=deepcopy(self.artifact);bad['joint_names'].reverse()
        with self.assertRaises(ContractError):validate_trajectory(bad)
        bad=deepcopy(self.artifact);bad['frames'][2][0]=float('nan')
        with self.assertRaises(ContractError):validate_trajectory(bad)

    def test_ten_arm_variant_has_no_extra_wrist_slots(self):
        profile,_=validate_trajectory(fixture('g1_23_arms10'))
        self.assertEqual(len(profile.sdk_indices),10)
        self.assertTrue(set((20,21,27,28)).isdisjoint(profile.sdk_indices))

    def test_generated_zero_packet_is_not_completion_until_write_acceptance(self):
        self.start()
        for _ in range(80):self.cycle()
        self.controller.cancel('test',self.now)
        for _ in range(125):
            self.now+=.02;self.observe();self.controller.step(self.now)
        self.assertEqual(self.controller.phase,'releasing')
        self.assertEqual(self.controller.packet['motor_cmd'][29]['q'],0.)
        self.controller.publication_failed('synthetic write failure',self.now)
        self.assertNotEqual(self.controller.phase,'completed_unverified')


if __name__=='__main__':unittest.main()
