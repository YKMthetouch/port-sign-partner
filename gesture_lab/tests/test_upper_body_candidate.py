"""Pure data tests: no SDK, robot, network or app integration."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import unittest
from unittest.mock import Mock
from learned_arm_contract import LowStateGuard,get_profile,ContractError,validate_packet,sdk_message_from_packet
from upper_body_candidate import measured_waist,build_upper_body_candidate,validate_upper_body_candidate,WAIST_LIMITS


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.guard=LowStateGuard(get_profile('g1_29_arms14'))
        self.guard.observe(dict(tick=1,mode_machine=5,mode_pr=0,motor_count=35,q=[0.]*14,dq=[0.]*14,tau_est=[0.]*14,crc_valid=True),100.)
        self.baseline=measured_waist('g1_29_arms14',[.1,-.02,.03],100.,5,100.01)

    def candidate(self,targets=None,**kwargs):
        return build_upper_body_candidate('g1_29_arms14',targets or [0.]*14,.2,self.guard.sample,100.02,
            waist_baseline=self.baseline,waist_observation=kwargs.pop('waist_observation',self.baseline),
            controller_condition_verified=True,**kwargs)

    def test_layout_and_fixed_waist_independent_of_arm_and_new_observation(self):
        first=self.candidate()
        second=self.candidate([.01]*14,waist_observation=measured_waist('g1_29_arms14',[.11,-.01,.04],100.01,5,100.02))
        motors=second['candidate_packet']['motor_cmd']
        self.assertEqual([motors[i]['q'] for i in (12,13,14)],list(self.baseline.q))
        self.assertEqual(first['candidate_packet']['motor_cmd'][12:15],motors[12:15])
        self.assertEqual([m['q'] for m in motors[15:29]],[.01]*14)
        self.assertTrue(all(m['kp']==60 and m['kd']==1.5 for m in motors[12:29]))
        self.assertTrue(all(all(v==0 for v in m.values()) for m in motors[:12]))
        self.assertEqual(motors[29]['q'],.2)
        self.assertEqual(second['arm_state_provenance']['tick'],1)
        self.assertEqual(second['arm_state_provenance']['received_at'],100.)
        self.assertEqual(second['arm_state_provenance']['q'],(0.,)*14)
        self.assertTrue(validate_upper_body_candidate(second))
        self.assertTrue(validate_upper_body_candidate(json.loads(json.dumps(second,allow_nan=False))))

    def test_bad_measurements_profile_and_live_arguments_rejected(self):
        for profile,q,at,mode in [('g1_23_arms10',[0]*3,100,5),('g1_29_arms14',[0]*2,100,5),('g1_29_arms14',[0,float('nan'),0],100,5),('g1_29_arms14',[0]*3,99,5),('g1_29_arms14',[0]*3,101,5),('g1_29_arms14',[0]*3,100,True)]:
            with self.assertRaises(ContractError):measured_waist(profile,q,at,mode,100.)
        with self.assertRaises(TypeError):self.candidate(enable_output=True)
        with self.assertRaises(ContractError):self.candidate([99.]*14)
        old=measured_waist('g1_29_arms14',[0]*3,99.,5,99.)
        with self.assertRaises(ContractError):self.candidate(waist_observation=old)

    def test_normal_live_contract_and_serializer_reject_both_envelope_and_payload(self):
        factory=Mock(side_effect=AssertionError('Factory must never be called'))
        candidate=self.candidate()
        for value in (candidate,candidate['candidate_packet']):
            with self.assertRaises(ContractError):validate_packet(value)
            with self.assertRaises(ContractError):sdk_message_from_packet(value,message_factory=factory,crc_calculator=Mock())
        factory.assert_not_called()

    def test_candidate_validation_rejects_waist_leg_and_arm_mutations(self):
        original=self.candidate()
        for slot,field,value in [(12,'q',0.),(13,'kp',0.),(0,'q',.1),(15,'q',99.),(29,'kp',1.)]:
            mutated=deepcopy(original);mutated['candidate_packet']['motor_cmd'][slot][field]=value
            with self.assertRaises(ContractError):validate_upper_body_candidate(mutated)
        mutated=deepcopy(original);mutated['arm_state_provenance']['received_at']=99.
        with self.assertRaises(ContractError):validate_upper_body_candidate(mutated)

    def test_explicit_hybrid_changes_only_waist_gains_and_stays_offline(self):
        standard=self.candidate()
        hybrid=self.candidate(waist_hold_variant='xr_waist_hybrid_300_3')
        self.assertIn('HYBRID',hybrid['waist_hold_variant_semantics'])
        normal=standard['candidate_packet']['motor_cmd']
        motors=hybrid['candidate_packet']['motor_cmd']
        for slot in range(35):
            if slot in (12,13,14):
                expected={**normal[slot],'kp':300.,'kd':3.}
                self.assertEqual(motors[slot],expected)
            else:self.assertEqual(motors[slot],normal[slot])
        self.assertTrue(validate_upper_body_candidate(json.loads(json.dumps(hybrid))))
        factory=Mock(side_effect=AssertionError('No SDK factory'))
        for value in (hybrid,hybrid['candidate_packet']):
            with self.assertRaises(ContractError):sdk_message_from_packet(value,message_factory=factory,crc_calculator=Mock())
        factory.assert_not_called()
        for value in (None,300.,'300/3','official_full_xr'):
            with self.assertRaises(ContractError):self.candidate(waist_hold_variant=value)
        with self.assertRaises(TypeError):self.candidate(waist_kp=300.)
        changed=deepcopy(hybrid);changed['candidate_packet']['motor_cmd'][12]['kp']=299.
        with self.assertRaises(ContractError):validate_upper_body_candidate(changed)

    def test_waist_limits_match_pinned_official_xml_and_reject_outside_measurements(self):
        root=Path(__file__).resolve().parents[2]
        xml=ET.parse(root/'integrations/motion_rl/models/unitree_g1/g1_29dof.xml')
        for axis,expected in zip(('yaw','roll','pitch'),WAIST_LIMITS):
            joint=xml.find('.//joint[@name="waist_'+axis+'_joint"]')
            self.assertEqual(tuple(map(float,joint.attrib['range'].split())),expected)
        for q in ([2.619,0,0],[0,.521,0],[0,0,-.521]):
            with self.assertRaises(ContractError):measured_waist('g1_29_arms14',q,100.,5,100.)


if __name__=='__main__':unittest.main()
