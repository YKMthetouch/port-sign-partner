from copy import deepcopy
import unittest
from capture_arm_rest import make_snapshot
from learned_arm_contract import ContractError


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for i in range(200):
            self.rows.append({'tick':i+1,'mode_machine':3,'mode_pr':0,'motor_count':35,
                'q':[.3,.25,0,.97,.15,0,0,.3,-.25,0,.97,-.15,0,0],'dq':[0]*14,'tau_est':[0]*14,
                'crc_valid':True,'received_at':10+i*.002,'imu_rpy':[0,0,0],'imu_gyro':[0,0,0],
                'lower_body_dq':[0]*12})
        self.condition={'verified':True,'fsm_id':501}

    def test_stationary_500hz_data_can_be_captured_readonly(self):
        value=make_snapshot('g1_29_arms14',self.rows,10.4,self.condition)
        self.assertEqual(len(value['samples']),200)
        self.assertFalse(value['motion_commands_sent'])
        self.assertFalse(value['arm_publisher_created'])

    def test_missing_stale_moving_or_nonfinite_data_rejected(self):
        cases=[]
        cases.append(self.rows[-50:])
        for key,index,value in (('lower_body_dq',7,float('nan')),('imu_gyro',0,.31),('q',0,.7),('dq',2,.16)):
            rows=deepcopy(self.rows);rows[-1][key][index]=value;cases.append(rows)
        rows=deepcopy(self.rows);rows[-1]['crc_valid']=False;cases.append(rows)
        for rows in cases:
            with self.assertRaises(ContractError):make_snapshot('g1_29_arms14',rows,10.4,self.condition)
        with self.assertRaises(ContractError):make_snapshot('g1_29_arms14',self.rows,11.,self.condition)

    def test_fsm_alone_does_not_authorize_rest_capture(self):
        with self.assertRaises(ContractError):make_snapshot('g1_29_arms14',self.rows,10.4,{'fsm_id':501,'verified':False})


if __name__=='__main__':unittest.main()
