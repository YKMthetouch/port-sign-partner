"""Local JSONL arm worker. No DDS is initialized in its default mock mode.

Live mode preserves the installed motion controller. It subscribes to lowstate
and queries FSM only; the sole writer, created on an explicit start, is arm_sdk.
No mode-switching, locomotion, firmware, raw-capture or lowcmd API is used.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import deque
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from unittest.mock import patch

from learned_arm_backend import LearnedArmController
from learned_arm_contract import (get_profile,extract_low_state,sdk_message_from_packet,
    TOPIC,STATE_TOPIC,ContractError)
from learned_arm_registry import LearnedArmRegistry
from arm_telemetry import ArmTelemetryRecorder
from precision_timer import PrecisionSleeper
from arm_clock import now as monotonic,details as clock_details
from machine_profile_check import require_machine_profile
from hg_crc import HGCRC

MAX_LINE=16384
TERMINAL={'idle','completed_unverified','cancelled_unverified','failed_unverified'}
OUTPUT=sys.stdout
EMITTER=None
_SOURCE_ROOT=Path(__file__).resolve().parent
_CONTROL_SOURCES=('learned_arm_worker.py','learned_arm_backend.py','learned_arm_contract.py',
    'learned_arm_registry.py','onsite_trial_contract.py','machine_profile_check.py',
    'arm_clock.py','precision_timer.py','arm_telemetry.py','robot_bridge.py','hg_crc.py')
_CONTROL_SOURCE_SHA={name:hashlib.sha256((_SOURCE_ROOT/name).read_bytes()).hexdigest() for name in _CONTROL_SOURCES}


def assert_runtime_sources_unchanged():
    for name,expected in _CONTROL_SOURCE_SHA.items():
        if hashlib.sha256((_SOURCE_ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Arm runtime code changed; start a new session: '+name)


def emit(value):
    if EMITTER is not None:
        EMITTER.submit({'version':1,**value})
    else:
        print(json.dumps({'version':1,**value},ensure_ascii=False,allow_nan=False),file=OUTPUT,flush=True)


class AsyncEmitter:
    """A blocked/closed parent pipe cannot block the arm control loop."""
    def __init__(self,fd):
        self.fd=fd;self.lock=threading.Lock();self.acks=queue.Queue(maxsize=32)
        self.latest=None;self.error=None;self.busy_since=None
        self.thread=threading.Thread(target=self._write,daemon=True,name='ArmStatusWriter')
        self.thread.start()

    def submit(self,value):
        if value.get('type')=='status':
            with self.lock:self.latest=value
        else:
            try:self.acks.put_nowait(value)
            except queue.Full:self.error='Arm output queue overflow'

    def _write(self):
        try:
            while True:
                try:value=self.acks.get(timeout=.02)
                except queue.Empty:
                    with self.lock:value,self.latest=self.latest,None
                if value is None:continue
                data=(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
                self.busy_since=monotonic()
                while data:
                    written=os.write(self.fd,data)
                    if written<=0:raise OSError('Arm output pipe closed')
                    data=data[written:]
                self.busy_since=None
        except Exception as error:self.error=type(error).__name__+': '+str(error)

    def failure(self,now):
        return self.error or ('Arm output pipe stalled' if self.busy_since is not None and now-self.busy_since>.5 else None)


class MockTransport:
    """Deterministic transport fixture, explicitly not a physics simulator."""
    def __init__(self,profile):
        self.profile=get_profile(profile)
        base=[.3,.25,0,.97,.15,0,0,.3,-.25,0,.97,-.15,0,0]
        self.q=base if len(self.profile.sdk_indices)==14 else base[:5]+base[7:12]
        self.tick=0
        self.samples=deque(maxlen=64)
        self.last=0.
        self.packet_count=0

    def poll(self,now):
        if now-self.last>=.01:
            self.tick+=1;self.last=now;n=len(self.q)
            self.samples.append(({'tick':self.tick,'mode_machine':3 if len(self.q)==14 else 1,'mode_pr':0,'motor_count':35,
                'q':list(self.q),'dq':[0.]*n,'tau_est':[0.]*n,'crc_valid':True},now,[0.,0.,0.]))
        return list(self.samples)

    def condition(self,now):
        return {'verified':True,'source':'mock_fixture','fsm_id':501,'lower_body_stationary':True}

    def body_observation(self):
        return {'imu_rpy':[0.,0.,0.],'imu_gyro':[0.,0.,0.],'lower_body_dq':[0.]*12,
                'body_state_received_at':self.last,'body_observation_source':'mock_fixture'}

    def publish(self,packet):
        self.q=[packet['motor_cmd'][i]['q'] for i in self.profile.sdk_indices]
        self.packet_count+=1

    def prepare_output(self):pass

    def close(self):pass


class LiveTransport:
    def __init__(self,profile,interface_address,trace_path,supported_test=False):
        self.profile=get_profile(profile)
        self.supported_test=supported_test is True
        self.lock=threading.RLock()
        # Keep a bounded history covering the required .3-second stillness
        # window. Incoming HG telemetry can be 500 Hz; validation is capped
        # at 50 Hz so it cannot starve the separate readonly FSM responses.
        self.samples=deque(maxlen=512)
        self.body=deque(maxlen=512)
        self.rest_samples=deque(maxlen=512)
        self._last_received_processed=None
        self.error=None
        self.publisher=None
        self.packet_count=0
        self.fsm=None;self.fsm_at=None;self.fsm_code=None
        self.quit=threading.Event()
        from unitree_sdk2py.core import channel
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_,LowCmd_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from robot_bridge import live_channel_config
        self.channel,self.command_type=channel,LowCmd_
        self.factory,self.crc=unitree_hg_msg_dds__LowCmd_,HGCRC(CRC())
        config=live_channel_config(channel.ChannelConfigHasInterface,
            interface_address=interface_address,trace_path=trace_path)
        with redirect_stdout(sys.stderr),patch.object(channel,'ChannelConfigHasInterface',config):
            channel.ChannelFactoryInitialize(0,'explicit-network-selection')
            self.subscriber=channel.ChannelSubscriber(STATE_TOPIC,LowState_)
            self.subscriber.Init(self._receive,1)
            self.loco=LocoClient();self.loco.SetTimeout(.3);self.loco.Init()
        self.thread=threading.Thread(target=self._fsm_loop,daemon=True,name='ArmReadonlyFsm')
        self.thread.start()

    def _receive(self,message):
        receipt=monotonic()
        # Discard excess input before packing/CRC. A skipped callback must not
        # renew any accepted telemetry timestamp, tick, or safety evidence.
        if (self._last_received_processed is not None
                and receipt-self._last_received_processed<.02):return
        self._last_received_processed=receipt
        try:
            sample=extract_low_state(message,self.profile,crc_checker=self.crc.Crc)
            rpy=list(message.imu_state.rpy)
            gyro=list(message.imu_state.gyroscope)
            leg_velocities=[float(message.motor_state[i].dq) for i in range(12)]
            if any(not math.isfinite(v) for v in [*rpy,*gyro,*leg_velocities]):
                raise ContractError('Nonfinite torso/lower-body observation')
            leg_speed=max(abs(v) for v in leg_velocities)
            with self.lock:
                self.samples.append((sample,receipt,rpy))
                self.body.append((receipt,leg_speed,max(abs(v) for v in gyro),sample['tick']))
                self.rest_samples.append({**sample,'received_at':receipt,'imu_rpy':rpy,
                    'imu_gyro':gyro,'lower_body_dq':leg_velocities})
        except Exception as error:
            with self.lock:self.error=type(error).__name__+': '+str(error)

    def _fsm_loop(self):
        while not self.quit.is_set():
            try:
                with redirect_stdout(sys.stderr):code,fsm=self.loco.GetFsmId()
                with self.lock:self.fsm_code,self.fsm,self.fsm_at=code,fsm,monotonic()
            except Exception:
                with self.lock:self.fsm_code,self.fsm,self.fsm_at=-1,None,monotonic()
            self.quit.wait(.25)

    def poll(self,now):
        with self.lock:return list(self.samples)

    def condition(self,now,allow_transient=False):
        with self.lock:
            recent=[row for row in self.body if 0<=now-row[0]<=.6]
            stationary=(len({r[3] for r in recent})>=10 and recent[-1][0]-recent[0][0]>=.3
                and now-recent[-1][0]<=.1 and all(r[1]<.2 and r[2]<.3 for r in recent)) if recent else False
            strict_stationary=stationary
            transient_cap=.35 if self.supported_test else .25
            transient_peak=None;transient_duration=None;tolerated=False
            spikes={r[3] for r in recent if r[1]>=.2}
            if allow_transient and len(spikes)==1:
                spike_tick=next(iter(spikes))
                # Use the first retained receipt of this tick, including rows
                # outside the .6 s window; duplicate ticks cannot renew grace.
                first=min(r[0] for r in self.body if r[3]==spike_tick)
                recovered=next((r[0] for r in self.body
                    if r[0]>first and r[3]!=spike_tick and r[1]<.2),None)
                transient_peak=max(r[1] for r in recent if r[3]==spike_tick)
                transient_duration=(recovered if recovered is not None else now)-first
                tolerated=(transient_peak<transient_cap and 0<=transient_duration<=.04
                    and len({r[3] for r in recent})>=10
                    and recent[-1][0]-recent[0][0]>=.3 and now-recent[-1][0]<=.1
                    and all(r[2]<.3 for r in recent))
                stationary=stationary or tolerated
            supported_screen=bool(allow_transient and self.supported_test)
            if supported_screen:
                # Explicit harness-supported bench screening only; this is
                # not a standing/walking or manufacturer-certified limit.
                stationary=bool(recent and len({r[3] for r in recent})>=10
                    and recent[-1][0]-recent[0][0]>=.3 and now-recent[-1][0]<=.1
                    and all(r[1]<.5 and r[2]<.3 for r in recent))
            fsm_ok=(self.fsm_code==0 and type(self.fsm) is int and self.fsm==501
                and self.fsm_at is not None and 0<=now-self.fsm_at<=.8)
            return {'verified':bool(fsm_ok and stationary and self.error is None),
                'source':'live_readonly','fsm_id':self.fsm,'fsm_code':self.fsm_code,
                'lower_body_stationary':stationary,'telemetry_error':self.error,
                'strict_lower_body_stationary':strict_stationary,
                'supported_test':self.supported_test,'transient_speed_cap':transient_cap,
                'supported_body_screen_used':supported_screen,
                'supported_body_speed_cap':.5 if supported_screen else None,
                'tolerated_transient':bool(tolerated and fsm_ok and self.error is None),
                'transient_peak':transient_peak,'transient_duration':transient_duration,
                'recent_unique_samples':len({r[3] for r in recent}),
                'window_span':recent[-1][0]-recent[0][0] if recent else None,
                'latest_age':now-self.body[-1][0] if self.body else None,
                'max_lower_body_speed':max(r[1] for r in recent) if recent else None,
                'max_imu_gyro':max(r[2] for r in recent) if recent else None,
                'fsm_age':now-self.fsm_at if self.fsm_at is not None else None,
                'note':'FSM 501 and stillness are screening conditions; onsite setup remains required.'}

    def prepare_output(self):
        # SDK Publisher.Init sleeps for discovery. Finish that before starting
        # the timed controller; no target packet is sent here.
        if self.publisher is None:
            with redirect_stdout(sys.stderr):
                self.publisher=self.channel.ChannelPublisher(TOPIC,self.command_type)
                self.publisher.Init()

    def body_observation(self):
        with self.lock:
            if not self.rest_samples:return {}
            sample=self.rest_samples[-1]
            return {**{key:list(sample[key]) for key in ('imu_rpy','imu_gyro','lower_body_dq')},
                'body_state_received_at':sample['received_at'],'body_observation_source':'live_lowstate_readonly'}

    def publish(self,packet):
        if self.publisher is None:raise RuntimeError('Output transport was not prepared')
        message=sdk_message_from_packet(packet,message_factory=self.factory,crc_calculator=self.crc.Crc)
        with redirect_stdout(sys.stderr):result=self.publisher.Write(message)
        if result is False:raise RuntimeError('arm_sdk writer rejected the packet')
        self.packet_count+=1

    def close(self):
        self.quit.set();self.thread.join(1.)
        for device in (self.subscriber,self.publisher):
            if device is not None and hasattr(device,'Close'):
                with redirect_stdout(sys.stderr):device.Close()


class Worker:
    def __init__(self,args,transport=None):
        self.args=args
        self.registry=LearnedArmRegistry(args.manifest,profile=args.profile,labels_path=args.labels)
        self.transport=transport or (MockTransport(args.profile) if args.mode=='mock' else
            LiveTransport(args.profile,args.interface_address,args.trace_path,
                supported_test=getattr(args,'supported_test',False)))
        self.controller=None;self.binding=None;self.session=None
        self.last_observation=None;self.closing=False
        self.seen=set();self.error=None;self._last_status=0.
        self.output_fault=False
        telemetry_path=getattr(args,'telemetry_path',None)
        self.telemetry=ArmTelemetryRecorder(telemetry_path,mode=args.mode,profile=args.profile) if telemetry_path else None

    def active(self):
        return self.controller is not None and self.controller.phase not in TERMINAL

    def _condition(self,now):
        # Preparation/start/capture call the transport's strict default. Only
        # this running controller may use the bounded single-tick tolerance.
        if isinstance(self.transport,LiveTransport):
            return self.transport.condition(now,allow_transient=self.active())
        return self.transport.condition(now)

    def status(self,now):
        sample=self.controller.guard.sample if self.controller else None
        measured=None
        if sample is not None:
            age=now-sample.received_at
            measured={'q':list(sample.q),'dq':list(sample.dq),'tau_est':list(sample.tau_est),
                'tick':sample.tick,'received_at':sample.received_at,'age_seconds':age,
                'fresh':0<=age<=.1,'source':'mock_fixture' if self.args.mode=='mock' else 'received_lowstate'}
        return {'type':'status','mode':self.args.mode,'source':'mock_transport' if self.args.mode=='mock' else 'live_arm_sdk',
            'prepared':self.binding,'controller':self.controller.snapshot() if self.controller else None,
            'condition':self._condition(now),'error':self.error,'measured_arm':measured,
            'output_enabled':bool(self.args.enable_arm_output or self.args.mode=='mock'),
            'published_packets':self.transport.packet_count,'physical_motion_completed':False,
            'telemetry_recording':self.telemetry.snapshot() if self.telemetry else None,
            'simulation_is_transport_fixture':self.args.mode=='mock','at':now}

    def _observe(self,now):
        samples=self.transport.poll(now)
        if self.controller is None:return
        for sample,receipt,rpy in samples:
            if self.last_observation is None or receipt>self.last_observation:
                self.controller.observe(sample,receipt,imu_rpy=rpy)
                self.last_observation=receipt

    def handle(self,value,now):
        if not isinstance(value,dict) or value.get('version')!=1:raise ValueError('Invalid request version')
        operation=value.get('operation')
        if operation not in {'heartbeat','prepare','start','cancel','close'}:raise ValueError('Invalid operation')
        if operation in {'prepare','start'}:assert_runtime_sources_unchanged()
        if self.closing and operation not in {'cancel','close','heartbeat'}:raise ValueError('Worker is closing')
        expected={'version','operation','expires_at','session_id'}
        if operation!='heartbeat':expected.add('request_id')
        if operation=='prepare':expected|={'intent','artifact_sha256'}
        if operation=='start':expected.add('artifact_sha256')
        if set(value)!=expected:raise ValueError('Unexpected request fields; arbitrary targets are not accepted')
        expiry=value.get('expires_at')
        if type(expiry) not in (int,float) or not math.isfinite(expiry) or not 0<expiry-now<=5:
            raise ValueError('Expired request')
        if operation=='heartbeat':
            if self.controller and value.get('session_id')==self.session:self.controller.heartbeat(now)
            return
        identity=value.get('request_id')
        if not isinstance(identity,str) or not 1<=len(identity)<=128:raise ValueError('Invalid request identity')
        if identity in self.seen:return
        if len(self.seen)>4096:raise ValueError('Worker request limit reached')
        self.seen.add(identity)
        session=value.get('session_id')
        if not isinstance(session,str) or not 1<=len(session)<=128:raise ValueError('Invalid session')
        if self.session is not None and self.session!=session:raise ValueError('Worker belongs to a different session')
        self.session=session
        if operation=='prepare':
            if self.output_fault:raise ValueError('Output fault requires a new onsite session')
            if self.active():raise ValueError('Motion is active; no execution queue exists')
            binding,artifact=self.registry.load(value.get('intent'),require_label_confirmation=self.args.mode=='live')
            if value.get('artifact_sha256')!=binding['artifact_sha256']:raise ValueError('Artifact identity changed')
            self.binding=binding;self.controller=LearnedArmController(artifact,mode=self.args.mode)
            self.last_observation=None;self.error=None
            now=monotonic()
            self._observe(now)
            now=monotonic()
            self.controller.preflight(now)
            if self.args.mode=='live':require_machine_profile(self.args.profile,self.controller.guard.sample.mode_machine)
            if self.args.mode=='live' and self.controller.guard.sample.mode_machine!=binding.get('rest_mode_machine'):
                raise ValueError('Current controller mode differs from the measured-rest trial')
            if not self.transport.condition(now)['verified']:raise ValueError('Balance/stillness condition not ready')
            # Discover the writer before the announcement/start interval. Init
            # sends no target packets; readonly preparation must never create it.
            if self.args.mode=='live' and self.args.enable_arm_output:
                self.transport.prepare_output()
        elif operation=='start':
            if not self.binding or not self.controller:raise ValueError('Prepare a trained motion first')
            if self.args.mode=='live' and not self.args.enable_arm_output:raise ValueError('Read-only worker cannot start arms')
            if value.get('artifact_sha256')!=self.binding['artifact_sha256']:raise ValueError('Prepared artifact mismatch')
            checked=self.registry.resolve(self.binding['intent'],require_label_confirmation=self.args.mode=='live')
            if checked!=self.binding:raise ValueError('Binding changed after preparation')
            self.transport.prepare_output()
            # Hash reads and publisher discovery may take time. Refresh the
            # clock, request deadline, telemetry and condition before starting.
            now=monotonic();self._observe(now);now=monotonic()
            if now>=expiry:raise ValueError('Start expired during output preparation')
            packet=self.controller.start(now,controller_condition_verified=self.transport.condition(now)['verified'])
            self._publish(packet)
        else:
            if self.controller:self.controller.cancel(operation,now)
            if operation=='close':self.closing=True
        emit({'type':'ack','request_id':identity,'operation':operation,'ok':True,'status':self.status(monotonic())})

    def _publish(self,packet):
        try:
            if self.transport.publish(packet) is False:raise RuntimeError('Output rejected')
        except Exception as error:
            self.output_fault=True
            self.error=type(error).__name__+': '+str(error)
            self.controller.publication_failed(self.error,monotonic())
            raise
        else:
            now=monotonic()
            self.controller.publication_accepted(packet,now)
            if self.telemetry:
                sample=self.controller.guard.sample
                self.telemetry.record({'type':'accepted_output','at':now,'mode':self.args.mode,
                    'reference_id':self.binding.get('reference_id') if self.binding else None,
                    'artifact_sha256':self.binding.get('artifact_sha256') if self.binding else None,
                    'phase':self.controller.phase,'frame':self.controller.snapshot()['frame'],
                    'weight':packet['motor_cmd'][29]['q'],
                    'target_q':[packet['motor_cmd'][i]['q'] for i in self.controller.profile.sdk_indices],
                    'state_tick':sample.tick if sample else None,'state_received_at':sample.received_at if sample else None,
                    'q':sample.q if sample else None,'dq':sample.dq if sample else None,'tau_est':sample.tau_est if sample else None,
                    **self.transport.body_observation(),
                    'condition':self._condition(now),
                    'physical_motion_completed':False})

    def step(self,now):
        try:
            self._observe(now)
            now=monotonic()
            if self.active():
                if not self._condition(now)['verified']:
                    self.controller.cancel('Balance/stillness condition lost',now)
                packet=self.controller.step(now)
                if packet is not None:self._publish(packet)
        except Exception as error:
            now=monotonic()
            self.error=type(error).__name__+': '+str(error)
            if self.controller:
                self.controller.cancel(self.error,now)
                # Subsequent iterations still attempt a bounded zero-weight release.
                if self.controller.phase=='releasing':
                    try:
                        packet=self.controller.step(now)
                        if packet is not None:self._publish(packet)
                    except Exception:pass
        if now-self._last_status>=.1:
            emit(self.status(now));self._last_status=now


def main():
    global EMITTER
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('mock','live'),default='mock')
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),required=True)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--interface-address')
    parser.add_argument('--trace-path',type=Path,default=Path(__file__).parent/'runs/arm-dds.log')
    parser.add_argument('--enable-arm-output',action='store_true')
    parser.add_argument('--supported-test',action='store_true',
        default=os.environ.get('G1_ARM_SUPPORTED_TEST')=='1',
        help='Explicit harness-supported bench test: active leg speed screen below .5 rad/s; strict start unchanged')
    parser.add_argument('--telemetry-path',type=Path)
    args=parser.parse_args()
    EMITTER=AsyncEmitter(OUTPUT.fileno())
    if args.mode=='live' and not args.interface_address:parser.error('Explicit wired IPv4 required')
    if args.mode=='mock':
        def audit(event,values):
            if event.startswith('socket.'):raise RuntimeError('Mock arm worker forbids network access')
        sys.addaudithook(audit)
    incoming=queue.Queue(maxsize=32)
    closed=threading.Event()
    def read():
        # Raw OS reads avoid a daemon holding Python's BufferedReader lock at
        # interpreter shutdown when a failed stdout pipe leaves stdin open.
        pending=bytearray()
        try:
            while True:
                chunk=os.read(sys.stdin.fileno(),4096)
                if not chunk:break
                pending.extend(chunk)
                while b'\n' in pending:
                    line,_,tail=pending.partition(b'\n');pending=bytearray(tail)
                    if len(line)>MAX_LINE:raise ValueError('Request too large')
                    incoming.put_nowait(json.loads(line))
                if len(pending)>MAX_LINE:raise ValueError('Request too large')
        finally:closed.set()
    reader=threading.Thread(target=read,name='ArmCommandReader',daemon=True)
    reader.start()
    worker=sleeper=None
    try:
        sleeper=PrecisionSleeper()
        worker=Worker(args)
        emit({'type':'ready','mode':args.mode,'profile':args.profile,'output_enabled':args.enable_arm_output,
            'timer':sleeper.kind,'clock':clock_details(),'control_source_sha256':_CONTROL_SOURCE_SHA})
        while True:
            now=monotonic()
            # Bound request processing so command traffic cannot starve control.
            for _ in range(8):
                try:value=incoming.get_nowait()
                except queue.Empty:break
                try:worker.handle(value,monotonic())
                except Exception as error:
                    emit({'type':'ack','request_id':value.get('request_id') if isinstance(value,dict) else None,
                        'operation':value.get('operation') if isinstance(value,dict) else None,
                        'ok':False,'error':type(error).__name__+': '+str(error)})
            now=monotonic()
            output_failure=EMITTER.failure(now)
            if (closed.is_set() or output_failure) and not worker.closing:
                worker.closing=True
                if worker.controller:worker.controller.cancel(output_failure or 'Parent input closed',now)
            worker.step(now)
            if worker.closing and not worker.active():break
            sleeper.sleep(.002)
    finally:
        if worker:
            worker.transport.close()
            if worker.telemetry:worker.telemetry.close()
        if sleeper:sleeper.close()


if __name__=='__main__':main()
