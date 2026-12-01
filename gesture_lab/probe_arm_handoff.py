"""Guarded acquisition/release probe before the first complete learned gesture.

Default is mock. Live requires a separately validated measured-rest trial and
--enable-arm-output. Existing worker guards stay in force. This briefly takes
arm authority near the measured rest, then cancels BEFORE tracking starts.
Small corrective motion is possible. Numerical observations are not an
operator's physical clearance or manufacturer firmware certification.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
import uuid

from arm_clock import now
from learned_arm_client import LearnedArmClient
from learned_arm_registry import LearnedArmRegistry
from learned_arm_contract import get_profile

ROOT=Path(__file__).resolve().parents[1]
SDK_PYTHON=ROOT/'humanoid_hackathon_env/.pixi/envs/default/python.exe'


def _checked_state(state,at,*,mode,profile,require_measurement=True):
    """Recheck age at the consumer, not only the producer's fresh flag."""
    if not isinstance(state,dict) or state.get('mode')!=mode:raise RuntimeError('Probe worker mode/status mismatch')
    sent=state.get('at')
    if type(sent) not in (int,float) or not math.isfinite(sent) or not 0<=at-sent<=.2:
        raise RuntimeError('Probe status is missing, stale or future-dated')
    if state.get('error'):raise RuntimeError('Arm worker error: '+str(state['error']))
    condition=state.get('condition') or {}
    if condition.get('verified') is not True:raise RuntimeError('Balance/stillness condition is no longer verified')
    controller=state.get('controller') or {}
    frame=controller.get('frame')
    if type(frame) is not int or frame!=0 or controller.get('phase') in ('tracking','settling','completed_unverified'):
        raise RuntimeError('Probe unexpectedly entered a learned gesture; closing guarded worker')
    if controller.get('phase')=='failed_unverified':raise RuntimeError(controller.get('reason') or 'Arm controller failed')
    measurement=state.get('measured_arm')
    if measurement is None and not require_measurement:return controller,None
    if not isinstance(measurement,dict):raise RuntimeError('Fresh arm observation is missing')
    receipt=measurement.get('received_at');tick=measurement.get('tick')
    if (measurement.get('fresh') is not True or type(receipt) not in (int,float) or not math.isfinite(receipt)
            or not 0<=at-receipt or type(tick) is not int or not 0<=tick<=0xffffffff):
        raise RuntimeError('Arm observation is stale or has invalid identity')
    if at-receipt>.1:
        if not require_measurement:return controller,None
        raise RuntimeError('Arm observation is stale at the consumer')
    expected_source='mock_fixture' if mode=='mock' else 'received_lowstate'
    if measurement.get('source')!=expected_source:raise RuntimeError('Arm observation source mismatch')
    count=len(get_profile(profile).joint_names)
    for key in ('q','dq','tau_est'):
        value=measurement.get(key)
        if not isinstance(value,list) or len(value)!=count or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
            raise RuntimeError('Invalid arm observation vector: '+key)
    return controller,measurement


def run_probe(*,manifest,labels,profile,output,mode='mock',interface_address=None,enable_arm_output=False):
    if mode not in ('mock','live'):raise ValueError('Unknown mode')
    if mode=='live' and (not enable_arm_output or interface_address is None):
        raise ValueError('Live requires explicit output enable and local interface; no transport started')
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():raise ValueError('Use a new workspace output directory')
    registry=LearnedArmRegistry(manifest,profile=profile,labels_path=labels)
    binding=registry.resolve('STOP',require_label_confirmation=mode=='live')
    output.mkdir(parents=True)
    session=str(uuid.uuid4());client=None
    report={'format':'g1_arm_acquisition_release_probe/v1','mode':mode,'profile':profile,
        'started_at_utc':datetime.now(timezone.utc).isoformat(),'binding':binding,'passed_software_sequence':False,
        'complete_gesture_requested':False,'physical_motion_completed':False,'firmware_handoff_verified':False,
        'observations':[],'note':'Small rest-pose correction may occur. Observe the real arms and torso with staff.'}
    def request(operation,*,renew_lease=True,allow_prepare_retry=False,**payload):
        identity=client.submit(operation,session,**payload);deadline=now()+4.5
        while now()<deadline:
            # Once start may have occurred, a delayed ACK must not keep the
            # acquisition alive until it can enter tracking (at 1.5 seconds).
            if renew_lease:client.heartbeat(session)
            for reply in client.poll():
                if reply.get('request_id')==identity:
                    if reply.get('operation')!=operation:raise RuntimeError('Arm reply operation mismatch')
                    if not reply.get('ok'):
                        if allow_prepare_retry and reply.get('error')=='ContractError: At least ten distinct lowstate samples required':return reply
                        raise RuntimeError(str(reply))
                    return reply
            snapshot=client.snapshot()
            if snapshot['error']:raise RuntimeError(snapshot['error'])
            time.sleep(.01)
        raise TimeoutError('Arm request did not complete: '+operation)
    try:
        client=LearnedArmClient(SDK_PYTHON,mode=mode,profile=profile,manifest=manifest,labels=labels,
            interface_address=interface_address,enable_arm_output=enable_arm_output,run_dir=output/'worker')
        report['worker']=client.start()
        # No publication happens during prepare. Accumulate transport history
        # first; the worker still verifies ten distinct fresh observations.
        warmup_until=now()+.35
        while now()<warmup_until:
            client.heartbeat(session);time.sleep(.01)
        prepare_deadline=now()+3.;attempts=0
        while True:
            prepared=request('prepare',intent='STOP',artifact_sha256=binding['artifact_sha256'],allow_prepare_retry=True)
            attempts+=1
            if prepared.get('ok'):break
            if now()>=prepare_deadline:raise RuntimeError('Ten distinct fresh lowstate observations did not become available')
            time.sleep(.12)
        _,baseline=_checked_state(prepared.get('status'),now(),mode=mode,profile=profile)
        initial=list(baseline['q']);report.update(prepare_attempts=attempts,preflight_passed=True,
            preflight_distinct_lowstate_required=10,initial_measured_q=initial)
        started=request('start',artifact_sha256=binding['artifact_sha256'],renew_lease=False)
        start_state=started.get('status');controller,_=_checked_state(start_state,now(),mode=mode,profile=profile)
        if controller.get('phase')!='acquiring':raise RuntimeError('Acquisition was not acknowledged in its initial phase')
        began=start_state['at'];last_state=start_state;cancelled=False;terminal_at=None;seen_ticks=set();post_first_receipt=None
        while now()-began<9.:
            at=now();snapshot=client.snapshot();latest=snapshot.get('status') or {}
            if snapshot.get('error'):raise RuntimeError(snapshot['error'])
            if type(latest.get('at')) in (int,float) and latest['at']>last_state['at']:last_state=latest
            state=last_state
            controller,measurement=_checked_state(state,at,mode=mode,profile=profile,require_measurement=False)
            if not cancelled and controller.get('phase')!='acquiring':
                raise RuntimeError('Worker released before the scheduled probe cancellation')
            if cancelled and (controller.get('phase') not in ('releasing','cancelled_unverified') or controller.get('reason')!='cancel'):
                raise RuntimeError('Unexpected controller path after the probe cancellation')
            if measurement is not None and measurement['tick'] not in seen_ticks:
                seen_ticks.add(measurement['tick'])
                report['observations'].append({'elapsed':at-began,'phase':controller.get('phase'),
                    'frame':controller.get('frame'),'weight':controller.get('weight'),
                    'measurement':measurement,'condition':state.get('condition')})
            if not cancelled and at-began>=.7:
                report['cancel_requested_elapsed_seconds']=at-began
                reply=request('cancel',renew_lease=False);cancelled=True
                last_state=reply.get('status')
                cancel_controller,_=_checked_state(last_state,now(),mode=mode,profile=profile)
                if cancel_controller.get('phase') not in ('releasing','cancelled_unverified') or cancel_controller.get('reason')!='cancel':
                    raise RuntimeError('Cancel acknowledgement did not enter the intended release path')
            elif not cancelled:client.heartbeat(session)
            if controller.get('phase')=='cancelled_unverified':
                if terminal_at is None:terminal_at=now()
                if controller.get('weight')!=0:raise RuntimeError('Terminal controller did not report zero weight')
                if post_first_receipt is None and measurement is not None:post_first_receipt=measurement['received_at']
                after=[r for r in report['observations'] if r['phase']=='cancelled_unverified']
                if (measurement is not None and post_first_receipt is not None and now()-terminal_at>=1.
                        and len(after)>=10 and after[-1]['measurement']['received_at']-post_first_receipt>=.9):break
            time.sleep(.02)
        if not cancelled or terminal_at is None:raise RuntimeError('Bounded acquisition/release sequence incomplete')
        observations=report['observations']
        after=[r for r in observations if r['phase']=='cancelled_unverified']
        span=after[-1]['measurement']['received_at']-after[0]['measurement']['received_at'] if after else 0.
        if len(after)<10 or span<.9 or now()-terminal_at<1.:raise RuntimeError('Distinct fresh post-release observations over one second are missing')
        report.update(passed_software_sequence=True,post_release_samples=len(after),
            post_release_observation_span_seconds=span,
            maximum_recorded_joint_excursion_rad=max(abs(q-a) for r in observations for q,a in zip(r['measurement']['q'],initial)),
            maximum_recorded_speed_rad_s=max(abs(x) for r in observations for x in r['measurement']['dq']),
            final_measured_q=after[-1]['measurement']['q'],final_state=state)
    except Exception as error:
        report['error']=type(error).__name__+': '+str(error)
    finally:
        if client:
            try:client.close()
            except Exception as error:
                report['close_error']=type(error).__name__+': '+str(error)
                report['passed_software_sequence']=False
        report['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        report['worker_closed']=client is None or client.process is None or client.process.poll() is not None
        report['passed_software_sequence'] &= report['worker_closed']
        closing_error=client.snapshot().get('error') if client else None
        if closing_error:report['worker_close_error']=closing_error
        report['passed_software_sequence'] &= not bool(closing_error)
        (output/'probe.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('mock','live'),default='mock')
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--labels',type=Path,default=Path(__file__).parent/'config/crane_reference_labels.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--interface-address');parser.add_argument('--enable-arm-output',action='store_true')
    args=parser.parse_args()
    report=run_probe(manifest=args.manifest,labels=args.labels,profile=args.profile,output=args.output,
        mode=args.mode,interface_address=args.interface_address,enable_arm_output=args.enable_arm_output)
    print(json.dumps({k:report.get(k) for k in ('passed_software_sequence','mode','error','worker_closed','firmware_handoff_verified')}))
    return 0 if report['passed_software_sequence'] else 1


if __name__=='__main__':raise SystemExit(main())
