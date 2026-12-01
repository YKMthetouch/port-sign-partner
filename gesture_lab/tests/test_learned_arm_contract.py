"""Arm-only data contract tests; never create a robot transport."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import unittest
import xml.etree.ElementTree as ET

from learned_arm_contract import (CONTRACT, MOTOR_COUNT, TOPIC, WEIGHT_INDEX, ContractError,
    LowStateGuard, build_packet, build_release_packet, extract_low_state, get_profile,
    packet_crc, sdk_message_from_packet, validate_packet, validate_target_step)

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT/'humanoid_hackathon_env/.pixi/envs/default/python.exe'


def observation(profile, tick=10, **changes):
    count = len(profile.sdk_indices)
    state = dict(tick=tick, mode_machine=3, mode_pr=0, motor_count=35,
                 q=[0.0]*count, dq=[0.0]*count, tau_est=[0.0]*count, crc_valid=True)
    state.update(changes)
    return state


def packet(profile_name='g1_29_arms14', weight=.2):
    profile = get_profile(profile_name)
    guard = LowStateGuard(profile)
    guard.observe(observation(profile), 100.0)
    return build_packet(profile, [0.0]*len(profile.sdk_indices), weight,
                        guard.require_fresh(100.02), 100.02, controller_condition_verified=True)


class ProfileTests(unittest.TestCase):
    def test_explicit_profiles_and_official_model_limits(self):
        p29 = get_profile('g1_29_arms14')
        p23 = get_profile('g1_23_arms10')
        self.assertEqual(p29.sdk_indices, tuple(range(15,29)))
        self.assertEqual(p23.sdk_indices, (15,16,17,18,19,22,23,24,25,26))
        for profile, path in ((p29, ROOT/'integrations/motion_rl/models/unitree_g1/g1_29dof.xml'),
                              (p23, ROOT/'notes/custom_arm_api/reference/overnight/model_g1_23dof.xml')):
            root = ET.parse(path).getroot()
            joints = {j.attrib['name']:j.attrib for j in root.findall('.//joint') if 'range' in j.attrib and 'name' in j.attrib}
            for name, limits, torque in zip(profile.joint_names, profile.limits, profile.torque_limits):
                self.assertEqual(tuple(map(float,joints[name]['range'].split())), limits)
                self.assertEqual(float(joints[name]['actuatorfrcrange'].split()[1]), torque)
        for bad in (None, 'auto', 29, 'g1_29dof'):
            with self.assertRaises(ContractError): get_profile(bad)


class StateGuardTests(unittest.TestCase):
    def setUp(self): self.profile = get_profile('g1_29_arms14')

    def test_duplicate_tick_does_not_extend_freshness_and_rollover_is_forward(self):
        guard = LowStateGuard(self.profile)
        self.assertTrue(guard.observe(observation(self.profile, 0xFFFFFFFF),100))
        self.assertFalse(guard.observe(observation(self.profile, 0xFFFFFFFF),100.08))
        self.assertEqual(guard.sample.received_at,100)
        with self.assertRaises(ContractError): guard.require_fresh(100.101)
        self.assertTrue(guard.observe(observation(self.profile,0),100.11))
        self.assertEqual(guard.require_fresh(100.12).sequence,2)

    def test_backwards_tick_mode_change_and_bad_data_invalidate_without_reset(self):
        variants = [dict(tick=9), dict(mode_machine=4), dict(mode_pr=1), dict(crc_valid=False),
                    dict(crc_valid=1), dict(motor_count=29), dict(tick=True), dict(tick=2**32),
                    dict(q=[float('nan')]*14), dict(dq=[float('inf')]*14), dict(tau_est=[100]*14),
                    dict(q=[0]*10), dict(q=[10]*14), dict(dq=[13]*14)]
        for changes in variants:
            with self.subTest(changes=changes):
                guard=LowStateGuard(self.profile);guard.observe(observation(self.profile),100)
                candidate=observation(self.profile,11);candidate.update(changes)
                with self.assertRaises(ContractError):guard.observe(candidate,100.02)
                self.assertTrue(guard.invalidated)
                with self.assertRaises(ContractError):guard.require_fresh(100.03)
                with self.assertRaises(ContractError):guard.observe(observation(self.profile,12),100.04)

    def test_timestamp_and_snapshot_shape_validation(self):
        for timestamp in (-1, float('nan'), float('inf'), True):
            with self.subTest(timestamp=timestamp), self.assertRaises(ContractError):
                LowStateGuard(self.profile).observe(observation(self.profile),timestamp)
        guard=LowStateGuard(self.profile);guard.observe(observation(self.profile),100)
        with self.assertRaises(ContractError):guard.require_fresh(99.999)
        with self.assertRaises(ContractError):guard.observe(observation(self.profile,11),99)
        self.assertTrue(guard.invalidated)
        for age in (0,-1,True,.101):
            with self.assertRaises(ContractError):LowStateGuard(self.profile,age)

    def test_extraction_reads_active_joint_values_only_and_crc_explicit(self):
        profile=get_profile('g1_23_arms10')
        class Unused:
            def __getattr__(self,name):raise AssertionError('inactive joint read: '+name)
        motors=[Unused() for _ in range(35)]
        for i in profile.sdk_indices:motors[i]=SimpleNamespace(q=.1,dq=.2,tau_est=.3)
        message=SimpleNamespace(motor_state=motors,tick=5,mode_machine=7,mode_pr=0,crc=123)
        snapshot=extract_low_state(message,profile,crc_checker=lambda msg:123)
        self.assertTrue(snapshot['crc_valid']);self.assertEqual(snapshot['q'],[.1]*10)
        self.assertTrue(LowStateGuard(profile).observe(snapshot,100))
        snapshot=extract_low_state(message,profile,crc_checker=lambda msg:124)
        with self.assertRaises(ContractError):LowStateGuard(profile).observe(snapshot,100)


class PacketTests(unittest.TestCase):
    def test_exact_only_arms_and_weight_for_both_profiles(self):
        for name in ('g1_29_arms14','g1_23_arms10'):
            value=packet(name);profile=validate_packet(value)
            self.assertEqual(value['topic'],TOPIC);self.assertEqual(value['contract'],CONTRACT)
            self.assertEqual(value['mode_pr'],0);self.assertEqual(value['mode_machine'],3)
            active=set(profile.sdk_indices)|{WEIGHT_INDEX}
            for i,motor in enumerate(value['motor_cmd']):
                if i not in active:self.assertTrue(all(v==0 for v in motor.values()))
                self.assertEqual(motor['mode'],0)
            self.assertTrue(all(value['motor_cmd'][i]['kp']==60 for i in profile.sdk_indices))

    def test_verification_freshness_profile_limits_and_nonfinite_required(self):
        profile=get_profile('g1_29_arms14');guard=LowStateGuard(profile)
        guard.observe(observation(profile),100);state=guard.sample
        with self.assertRaises(ContractError):build_packet(profile,[0]*14,.1,state,100.01)
        build_packet(profile,[0]*14,0,state,100.01)
        for values,weight,now in (([10]*14,0,100.01),([float('nan')]*14,0,100.01),
                                  ([0]*14,float('nan'),100.01),([0]*14,1.01,100.01),
                                  ([0]*14,0,100.101),([0]*14,0,99)):
            with self.assertRaises(ContractError):build_packet(profile,values,weight,state,now,controller_condition_verified=True)
        with self.assertRaises(ContractError):build_packet(get_profile('g1_23_arms10'),[0]*10,0,state,100.01)

    def test_forbidden_writes_and_header_mutations_rejected(self):
        mutations=[lambda p:p.update(topic='rt/lowcmd'),lambda p:p.update(mode_pr=1),
                   lambda p:p.update(mode_machine=True),lambda p:p['reserve'].__setitem__(0,1),
                   lambda p:p['motor_cmd'][0].update(q=.1),lambda p:p['motor_cmd'][12].update(kp=60),
                   lambda p:p['motor_cmd'][15].update(tau=.01),lambda p:p['motor_cmd'][15].update(mode=1),
                   lambda p:p['motor_cmd'][15].update(dq=.01),lambda p:p['motor_cmd'][29].update(kp=1),
                   lambda p:p['motor_cmd'][34].update(reserve=1),lambda p:p.update(crc=1)]
        for mutate in mutations:
            value=packet();mutate(value)
            with self.assertRaises(ContractError):validate_packet(value)
        value=packet('g1_23_arms10');value['motor_cmd'][20]['q']=.01
        with self.assertRaises(ContractError):validate_packet(value)

    def test_release_keeps_targets_immutable_reaches_zero_and_never_increases(self):
        initial=packet(weight=1);previous=deepcopy(initial)
        for step in range(101):
            released=build_release_packet(previous,1-step/100)
            for i in range(35):
                if i!=WEIGHT_INDEX:self.assertEqual(released['motor_cmd'][i],initial['motor_cmd'][i])
            previous=released
        self.assertEqual(previous['motor_cmd'][29]['q'],0)
        self.assertEqual(initial['motor_cmd'][29]['q'],1)
        with self.assertRaises(ContractError):build_release_packet(previous,.01)
        with self.assertRaises(ContractError):build_release_packet(initial,float('nan'))

    def test_command_rate_rejects_not_clips(self):
        self.assertEqual(validate_target_step([0]*10,[.01]*10,.02),(.01,)*10)
        for target,dt in (([.011]*10,.02),([0]*10,0),([0]*10,.2)):
            with self.assertRaises(ContractError):validate_target_step([0]*10,target,dt)

    @unittest.skipUnless(SDK.is_file(),'SDK data library unavailable')
    def test_installed_sdk_crc_and_data_factory_with_no_transport(self):
        code='''
import json,sys
from unittest.mock import patch
def audit(event,args):
    if event in {'socket.__new__','socket.connect','socket.bind','socket.sendto','socket.getaddrinfo'}:
        raise AssertionError('network attempt '+event)
sys.addaudithook(audit)
import cyclonedds.domain,cyclonedds.pub,cyclonedds.sub
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_,unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from learned_arm_contract import *
crc=CRC()
records=[]
with patch.object(cyclonedds.domain.DomainParticipant,'__init__',side_effect=AssertionError('DDS forbidden')):
 for name in PROFILES:
  profile=get_profile(name);n=len(profile.sdk_indices)
  state=unitree_hg_msg_dds__LowState_();state.tick=1;state.mode_machine=3;state.crc=crc.Crc(state)
  guard=LowStateGuard(profile);guard.observe(extract_low_state(state,profile,crc_checker=crc.Crc),100)
  for weight in (0,.125,1):
   targets=[(-1)**i*.03*i for i in range(n)]
   packet=build_packet(profile,targets,weight,guard.require_fresh(100.01),100.01,controller_condition_verified=True)
   msg=sdk_message_from_packet(packet,message_factory=unitree_hg_msg_dds__LowCmd_,crc_calculator=crc.Crc)
   assert msg.crc==crc.Crc(msg)==packet_crc(packet)
   assert len(msg.motor_cmd)==35
   assert all(getattr(msg.motor_cmd[i],field)==0 for i in range(35) if i not in {*profile.sdk_indices,29} for field in ('mode','q','dq','tau','kp','kd','reserve'))
   records.append(msg.crc)
print(json.dumps({'passed':True,'cases':len(records),'crc':records,'network_used':False}))
'''
        result=subprocess.run([str(SDK),'-c',code],cwd=ROOT/'gesture_lab',capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['cases'],6)


if __name__=='__main__':unittest.main()
