"""Onsite read-only rest-pose capture. Never creates an arm publisher.

Run with the SDK Python after selecting the actual 23/29-DoF hardware profile.
This saves telemetry for offline transition simulation; it cannot move G1.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
import uuid

from learned_arm_contract import get_profile,LowStateGuard,ContractError
from arm_clock import now as monotonic,details as clock_details
from machine_profile_check import require_machine_profile

STATE_FIELDS=('tick','mode_machine','mode_pr','motor_count','q','dq','tau_est','crc_valid')


def make_snapshot(profile_name,samples,now,condition):
    profile=get_profile(profile_name)
    if not isinstance(condition,dict) or condition.get('verified') is not True or condition.get('fsm_id')!=501:
        raise ContractError('Read-only controller/stillness condition not verified')
    if not isinstance(samples,list):raise ContractError('Telemetry samples missing')
    recent=[deepcopy(s) for s in samples if isinstance(s,dict) and type(s.get('received_at')) in (int,float)
            and math.isfinite(s['received_at']) and 0<=now-s['received_at']<=.6]
    if len(recent)<10 or recent[-1]['received_at']-recent[0]['received_at']<.3:
        raise ContractError('At least .3 seconds of still telemetry required')
    guard=LowStateGuard(profile)
    accepted=[]
    for row in recent:
        observation={key:row.get(key) for key in STATE_FIELDS}
        if not guard.observe(observation,row['received_at']):continue
        machine_profile=require_machine_profile(profile.name,observation['mode_machine'])
        for key,count in (('imu_rpy',3),('imu_gyro',3),('lower_body_dq',12)):
            values=row.get(key)
            if (not isinstance(values,list) or len(values)!=count
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)):
                raise ContractError('Invalid '+key)
        if (max(abs(v) for v in row['imu_rpy'][:2])>=.20
                or max(abs(v) for v in row['imu_gyro'])>=.3
                or max(abs(v) for v in row['lower_body_dq'])>=.2
                or max(abs(v) for v in row['dq'])>.15
                or row['mode_pr']!=0):
            raise ContractError('Robot is not in the expected stationary condition')
        accepted.append(row)
    if len(accepted)<10 or accepted[-1]['received_at']-accepted[0]['received_at']<.3:
        raise ContractError('Too few distinct stationary telemetry samples')
    guard.require_fresh(now)
    for index in range(len(profile.sdk_indices)):
        values=[row['q'][index] for row in accepted]
        if max(values)-min(values)>.02:raise ContractError('Arms have not settled')
    return {'format':'g1_arm_rest_snapshot/v1','profile':profile.name,'joint_names':list(profile.joint_names),
        'source':'live_lowstate_readonly','session_id':str(uuid.uuid4()),
        'captured_at_utc':datetime.now(timezone.utc).isoformat(),'fsm_id':501,'samples':accepted,
        'clock':clock_details(),
        'machine_profile':machine_profile,
        'profile_selection':'explicit_operator_selection_not_inferred_from_mode_machine',
        'motion_commands_sent':False,'arm_publisher_created':False,
        'physical_motion_completed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),required=True)
    parser.add_argument('--interface-address',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=float,default=15.)
    args=parser.parse_args()
    if not 1<=args.timeout<=60:parser.error('Timeout must be 1..60 seconds')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    from learned_arm_worker import LiveTransport
    transport=None
    try:
        transport=LiveTransport(args.profile,args.interface_address,args.output.with_suffix('.dds.log'))
        deadline=monotonic()+args.timeout
        last_error='No telemetry received'
        while monotonic()<deadline:
            with transport.lock:samples=list(transport.rest_samples)
            now=monotonic()
            try:
                value=make_snapshot(args.profile,samples,now,transport.condition(now))
                if transport.publisher is not None:raise RuntimeError('Read-only invariant violated')
                args.output.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
                print(json.dumps({'passed':True,'output':str(args.output),'samples':len(value['samples']),
                    'motion_commands_sent':False,'arm_publisher_created':False}))
                return 0
            except ContractError as error:last_error=str(error)
            time.sleep(.05)
        raise RuntimeError(last_error)
    except Exception as error:
        report={'passed':False,'error':str(error),'motion_commands_sent':False,
            'arm_publisher_created':bool(transport is not None and transport.publisher is not None),'profile':args.profile}
        args.output.with_suffix('.failure.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        print(json.dumps(report,ensure_ascii=False));return 1
    finally:
        if transport is not None:transport.close()


if __name__=='__main__':raise SystemExit(main())
