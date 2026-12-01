"""Bounded, language-only G1 locomotion over the official high-level API.

No SDK is imported in mock mode. Distances/angles are nominal velocity-time
requests: there is no odometry or physical-completion claim. The process never
changes FSM, balance, stance, speed mode or joint control. Official API source:
https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/loco/g1_loco_client.py
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import redirect_stdout
from copy import deepcopy
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

from arm_clock import now as monotonic, CLOCK_ID

VERSION = 1
LINE_LIMIT = 4096
LINEAR_SPEED = .10
YAW_SPEED = .15
REMOTE_LEASE_SECONDS = .35
OWNER_LEASE_SECONDS = .30
REFRESH_SECONDS = .10
RPC_TIMEOUT_SECONDS = .15
MAX_DURATION_SECONDS = 4.
DIRECTIONS = {'forward': (1.,0.,0.), 'backward': (-1.,0.,0.),
              'left': (0.,1.,0.), 'right': (0.,-1.,0.),
              'turn_left': (0.,0.,1.), 'turn_right': (0.,0.,-1.)}
TERMINAL_PHASES = frozenset({'idle','finished_unverified','stopped_unverified','error'})


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def token(value):
    return isinstance(value,str) and 0 < len(value) <= 128 and all(c.isalnum() or c in '-_:' for c in value)


def motion_plan(direction, *, distance_m=None, angle_degrees=None, source='text'):
    if source not in ('text','voice'):
        raise ValueError('Locomotion accepts language input only')
    if not isinstance(direction,str) or direction not in DIRECTIONS:
        raise ValueError('Unknown fixed locomotion direction')
    turn = direction.startswith('turn_')
    if turn:
        angle_degrees = 15. if angle_degrees is None else angle_degrees
        if distance_m is not None or not finite(angle_degrees) or not 5. <= angle_degrees <= 30.:
            raise ValueError('Rotation must be between 5 and 30 degrees')
        duration = math.radians(angle_degrees)/YAW_SPEED
    else:
        distance_m = .10 if distance_m is None else distance_m
        if angle_degrees is not None or not finite(distance_m) or not .05 <= distance_m <= .30:
            raise ValueError('Translation must be between 0.05 and 0.30 m')
        duration = distance_m/LINEAR_SPEED
    if duration < .10 or duration > MAX_DURATION_SECONDS:
        raise ValueError('Nominal motion duration must be between 0.10 and 4 seconds')
    axes = DIRECTIONS[direction]
    return {'direction':direction, 'source':source,
            'velocity':[axes[0]*LINEAR_SPEED,axes[1]*LINEAR_SPEED,axes[2]*YAW_SPEED],
            'distance_m':distance_m,'angle_degrees':angle_degrees,
            'nominal_duration_seconds':duration,'approximate':True,'odometry_available':False}


class MockLocoTransport:
    """Offline stand-in: deliberately imports neither SDK nor socket modules."""
    source = 'simulated_locomotion'

    def __init__(self):
        self.calls=[]

    def GetFsmId(self):
        self.calls.append(('GetFsmId',))
        return 0,501

    def SetVelocity(self,vx,vy,omega,duration):
        self.calls.append(('SetVelocity',vx,vy,omega,duration))
        return 0


class LiveLocoTransport:
    source = 'live_loco_sdk'

    def __init__(self,interface_address,trace_path,*,enable_locomotion_output=False):
        # Reject before importing/initializing any DDS object.
        if enable_locomotion_output is not True:
            raise ValueError('Live locomotion output is explicitly disabled')
        from robot_bridge import live_channel_config
        from unitree_sdk2py.core import channel
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unittest.mock import patch
        config=live_channel_config(channel.ChannelConfigHasInterface,
            interface_address=interface_address,trace_path=trace_path)
        with redirect_stdout(sys.stderr),patch.object(channel,'ChannelConfigHasInterface',config):
            channel.ChannelFactoryInitialize(0,'explicit-network-selection')
            self.client=LocoClient()
            # Pinned SDK spells both declaration and call _SetApiVerson. Adapt
            # locally only if a later SDK fixes the declaration alone.
            if not hasattr(self.client,'_SetApiVerson') and hasattr(self.client,'_SetApiVersion'):
                self.client._SetApiVerson=self.client._SetApiVersion
            self.client.SetTimeout(RPC_TIMEOUT_SECONDS)
            self.client.Init()
        time.sleep(6.)  # discovery only, no actuator request

    def GetFsmId(self):
        return self.client.GetFsmId()

    def SetVelocity(self,vx,vy,omega,duration):
        # Move/StopMove wrappers discard response codes; do not use them.
        return self.client.SetVelocity(vx,vy,omega,duration)


class LocomotionWorker:
    """Single SDK caller; stdin reader may only set the cancellation event."""
    def __init__(self,transport,*,mode='mock',enable_locomotion_output=False,
                 clock=monotonic,emit=None,cancel_event=None):
        if mode not in ('mock','live'):raise ValueError('Invalid worker mode')
        self.transport,self.mode,self.enabled=transport,mode,enable_locomotion_output
        self.clock,self.emit=clock,emit or (lambda value:None)
        self.cancel=cancel_event or threading.Event()
        self.phase='idle';self.reason=None;self.active=None;self.context=None
        self.requires_operator_check=False;self.last_code=None;self.last_stop_code=None
        self.fsm_id=None;self.fsm_code=None;self.output_count=0;self.nonzero_count=0
        self._seen={};self._owner_deadline=None;self._next_send=None
        self._deadline=None;self._nonzero_possible=False;self._closed=False

    def snapshot(self):
        return {'type':'status','version':VERSION,'format':'g1_locomotion_status/v1',
            'mode':self.mode,'source':self.transport.source,'at':self.clock(),
            'phase':self.phase,'busy':self.active is not None,'reason':self.reason,
            'context':deepcopy(self.context),'request_id':self.context.get('request_id') if self.context else None,
            'session_id':self.context.get('session_id') if self.context else None,
            'has_pending':self.active is not None,'requires_operator_check':self.requires_operator_check,
            'fsm_id':self.fsm_id,'fsm_code':self.fsm_code,
            'last_code':self.last_code,'last_stop_code':self.last_stop_code,
            'output_count':self.output_count,'nonzero_count':self.nonzero_count,
            'remote_lease_seconds':REMOTE_LEASE_SECONDS,'owner_lease_seconds':OWNER_LEASE_SECONDS,
            'physical_motion_completed':False,'odometry_available':False,'approximate':True,
            'live_output_enabled':self.mode=='live' and self.enabled,
            'robot_emergency_stop_executed':False,'command_queue_length':0}

    def _ack(self,request,status,*,code=None,reason=None):
        response={'type':'ack','version':VERSION,'mode':self.mode,'source':self.transport.source,
            'operation':request.get('operation'),'request_id':request.get('request_id'),
            'session_id':request.get('session_id'),'status':status,'code':code,'reason':reason,
            'phase':self.phase,'at':self.clock(),'physical_motion_completed':False,
            'finished_unverified':status=='finished_unverified',
            'requires_operator_check':self.requires_operator_check,
            'last_stop_code':self.last_stop_code,'nonzero_count':self.nonzero_count}
        if token(request.get('request_id')):self._seen[request['request_id']]=deepcopy(response)
        self.emit(response)
        return response

    def _validate(self,value):
        if not isinstance(value,dict) or value.get('version')!=VERSION or type(value.get('version')) is not int:
            raise ValueError('Invalid locomotion protocol')
        if value.get('operation') not in ('move','stop','heartbeat'):
            raise ValueError('Unknown locomotion operation')
        if not token(value.get('request_id')) or not token(value.get('session_id')):
            raise ValueError('Invalid request/session identity')
        expiry=value.get('expires_at');now=self.clock()
        if not finite(expiry) or not now < expiry <= now+.6:
            raise ValueError('Expired or excessive locomotion request deadline')

    def handle(self,value):
        try:self._validate(value)
        except ValueError as error:
            if self.active:self._finish('error','invalid_control_request',uncertain=False)
            return self._ack(value if isinstance(value,dict) else {},'rejected',reason=str(error))
        operation=value['operation']
        if operation=='heartbeat':
            if (self.active and value['request_id']==self.active['request_id']
                    and value['session_id']==self.active['session_id']
                    and value['expires_at']<=self.clock()+OWNER_LEASE_SECONDS+.01):
                self._owner_deadline=value['expires_at']
            return None
        if value['request_id'] in self._seen:
            result=deepcopy(self._seen[value['request_id']]);result['duplicate']=True
            self.emit(result);return result
        if self._closed or len(self._seen)>=1024:
            return self._ack(value,'rejected',reason='worker_closed_or_request_limit')
        if operation=='stop':
            if self.active:
                self._finish('stopped_unverified',str(value.get('reason','operator_stop'))[:120])
            elif self.mode!='live' or self.enabled:
                self._zero()
                self.phase='stopped_unverified' if self.last_stop_code==0 else 'error';self.reason='operator_stop'
            self.cancel.clear()
            return self._ack(value,'error' if self.last_stop_code!=0 else 'stopped_unverified',
                             code=self.last_stop_code,reason=self.reason)
        if self.active or self.cancel.is_set():
            return self._ack(value,'rejected',reason='motion_busy_or_cancelled')
        if self.requires_operator_check:
            return self._ack(value,'rejected',reason='physical_state_requires_operator_check')
        if self.mode=='live' and not self.enabled:
            return self._ack(value,'rejected',reason='live_locomotion_output_disabled')
        allowed={'version','operation','request_id','session_id','expires_at','direction','distance_m','angle_degrees','source'}
        try:
            if set(value)-allowed:raise ValueError('Unexpected movement parameters')
            plan=motion_plan(value.get('direction'),distance_m=value.get('distance_m'),
                             angle_degrees=value.get('angle_degrees'),source=value.get('source'))
        except ValueError as error:return self._ack(value,'rejected',reason=str(error))
        self.active=deepcopy(value);self.context={**plan,'request_id':value['request_id'],'session_id':value['session_id']}
        self.phase='starting';self.reason=None;self.last_code=None;self.last_stop_code=None;self._nonzero_possible=False
        # Initial permission is not extended by time spent inside the RPC.
        start=self.clock();self._owner_deadline=min(start+OWNER_LEASE_SECONDS,value['expires_at'])
        try:self.fsm_code,self.fsm_id=self.transport.GetFsmId()
        except Exception as error:
            self.fsm_code,self.fsm_id=None,None
            self._finish('error','fsm_read_failed:'+type(error).__name__)
            return None
        if type(self.fsm_code) is not int or self.fsm_code!=0 or type(self.fsm_id) is not int or self.fsm_id!=501:
            self._finish('error','fsm_501_not_verified');return None
        now=self.clock()
        if self.cancel.is_set() or now>=value['expires_at'] or now>=self._owner_deadline:
            self._finish('stopped_unverified','cancelled_or_expired_before_first_output');return None
        self._deadline=min(now+plan['nominal_duration_seconds'],start+MAX_DURATION_SECONDS)
        self._next_send=now;self.phase='moving'
        return self._ack(value,'accepted',code=self.fsm_code)

    def _zero(self):
        try:
            self.output_count+=1
            self.last_stop_code=self.transport.SetVelocity(0.,0.,0.,REMOTE_LEASE_SECONDS)
            if type(self.last_stop_code) is not int:self.last_stop_code=None
        except Exception:self.last_stop_code=None
        if self.last_stop_code!=0:self.requires_operator_check=True

    def _finish(self,phase,reason,*,uncertain=False):
        request=self.active
        if request is None:return
        if self._nonzero_possible:self._zero()
        if uncertain:self.requires_operator_check=True
        if self._nonzero_possible and self.last_stop_code!=0:phase='error'
        self.phase,self.reason=phase,reason
        self.active=None;self._owner_deadline=None;self._next_send=None
        self._ack(request,phase,code=self.last_code,reason=reason)

    def step(self):
        if self.active is None:return self.snapshot()
        now=self.clock()
        if self.cancel.is_set():self._finish('stopped_unverified','cancel_requested')
        elif now>=self._owner_deadline:self._finish('stopped_unverified','owner_lease_expired')
        elif now>=self._deadline:self._finish('finished_unverified','nominal_duration_elapsed')
        elif now>=self._next_send:
            # The remote lease is also capped by both independently expiring
            # deadlines. A frozen process cannot keep refreshing velocity.
            lease=min(REMOTE_LEASE_SECONDS,self._deadline-now,self._owner_deadline-now)
            try:
                self._nonzero_possible=True;self.output_count+=1;self.nonzero_count+=1
                self.last_code=self.transport.SetVelocity(*self.context['velocity'],lease)
                if type(self.last_code) is not int:self.last_code=None
            except Exception:self.last_code=None
            if self.last_code!=0:self._finish('error','velocity_rpc_failed',uncertain=True)
            elif self.cancel.is_set():self._finish('stopped_unverified','cancel_requested')
            elif self.clock()>=self._owner_deadline:self._finish('stopped_unverified','owner_lease_expired')
            elif self.clock()>=self._deadline:self._finish('finished_unverified','nominal_duration_elapsed')
            self._next_send=now+REFRESH_SECONDS if self.active else None
        return self.snapshot()

    def close(self,reason='stdin_closed'):
        self.cancel.set()
        if self.active:self._finish('stopped_unverified',reason)
        self._closed=True


class InputMailbox:
    """Bounded stdin control mailbox; no SDK calls on the input thread."""
    def __init__(self,cancel_event):
        self.cancel=cancel_event;self.lock=threading.Lock();self.commands=deque()
        self.heartbeat=None;self.closed=False;self.error=None

    def read(self,stream):
        try:
            while True:
                line=stream.readline(LINE_LIMIT+1)
                if not line:break
                if len(line)>LINE_LIMIT:raise ValueError('Oversized locomotion request')
                value=json.loads(line)
                if not isinstance(value,dict):raise ValueError('Locomotion request must be an object')
                with self.lock:
                    if value.get('operation')=='stop':
                        self.cancel.set();self.commands.clear();self.heartbeat=None
                        self.commands.appendleft(value)
                    elif value.get('operation')=='heartbeat':self.heartbeat=value
                    else:
                        if len(self.commands)>=2:raise ValueError('Locomotion commands are not queued')
                        self.commands.append(value)
        except Exception as error:self.error=type(error).__name__+': '+str(error)
        finally:self.closed=True;self.cancel.set()

    def take(self):
        with self.lock:
            values=list(self.commands);self.commands.clear()
            if self.heartbeat is not None:values.append(self.heartbeat);self.heartbeat=None
            return values


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('mock','live'),default='mock')
    parser.add_argument('--interface-address')
    parser.add_argument('--enable-locomotion-output',action='store_true')
    parser.add_argument('--trace-path',type=Path,default=Path('locomotion-dds.log'))
    args=parser.parse_args(argv)
    if args.mode=='live' and (not args.enable_locomotion_output or not args.interface_address):
        parser.error('Live locomotion requires explicit output enable and wired IPv4')
    def emit(value):print(json.dumps(value,allow_nan=False,ensure_ascii=True),flush=True)
    transport=(MockLocoTransport() if args.mode=='mock' else
        LiveLocoTransport(args.interface_address,args.trace_path,enable_locomotion_output=args.enable_locomotion_output))
    worker=LocomotionWorker(transport,mode=args.mode,enable_locomotion_output=args.enable_locomotion_output,emit=emit)
    mailbox=InputMailbox(worker.cancel)
    def interrupted(*unused):mailbox.closed=True;worker.cancel.set()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
    thread=threading.Thread(target=mailbox.read,args=(sys.stdin,),daemon=True,name='LocomotionInput')
    thread.start()
    emit({'type':'ready','version':VERSION,'mode':args.mode,'source':transport.source,'clock':{'id':CLOCK_ID},
          'live_output_enabled':args.mode=='live' and args.enable_locomotion_output,
          'physical_motion_completed':False,'odometry_available':False})
    next_status=0.
    try:
        while not mailbox.closed:
            for value in mailbox.take():
                if mailbox.closed:break
                worker.handle(value)
            worker.step()
            if monotonic()>=next_status:emit(worker.snapshot());next_status=monotonic()+.10
            time.sleep(.01)
    finally:
        worker.close('input_error' if mailbox.error else 'stdin_closed')
        emit(worker.snapshot())
        if mailbox.error:print(mailbox.error,file=sys.stderr,flush=True)
    return 1 if mailbox.error else 0


if __name__=='__main__':raise SystemExit(main())
