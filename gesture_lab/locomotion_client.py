"""Nonblocking, separately leased language locomotion client.

Only tick() in the owning application loop produces fresh permission. Reader
and writer threads cannot renew a stalled owner's lease. Construction does not
start a process, initialize DDS or access the robot.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import uuid

from arm_clock import now as monotonic, CLOCK_ID
from locomotion_worker import motion_plan, OWNER_LEASE_SECONDS, TERMINAL_PHASES, finite, token


class LocomotionClient:
    def __init__(self,python_executable,*,mode='mock',interface_address=None,
                 enable_locomotion_output=False,run_dir=None):
        if mode not in ('mock','live'):raise ValueError('Invalid locomotion mode')
        if type(enable_locomotion_output) is not bool:raise ValueError('Explicit boolean output flag required')
        self.python=str(python_executable);self.mode=mode;self.interface_address=interface_address
        self.enable_locomotion_output=enable_locomotion_output
        self.run_dir=Path(run_dir or Path(__file__).parent/'runs/locomotion')
        self.process=None;self._lock=threading.RLock();self._ready=threading.Event()
        self._ready_details=None;self._status=None;self._received_at=None;self._error=None
        self._commands=deque();self._heartbeat=None;self._acks=queue.Queue(maxsize=64)
        self._closing=False;self._threads=[];self._stderr=deque(maxlen=12)
        self._move_request=None;self._stop_request=None;self._session=None
        self._stop_latched=False

    def start(self,timeout=10.):
        if self.process is not None:raise RuntimeError('Locomotion worker already started')
        if self.mode=='live' and (not self.enable_locomotion_output or not self.interface_address):
            raise ValueError('Live locomotion requires explicit output enable and wired IPv4')
        self.run_dir.mkdir(parents=True,exist_ok=True)
        command=[self.python,'-u',str(Path(__file__).with_name('locomotion_worker.py')),
            '--mode',self.mode,'--trace-path',str(self.run_dir/'dds.log')]
        if self.interface_address:command.extend(('--interface-address',str(self.interface_address)))
        if self.enable_locomotion_output:command.append('--enable-locomotion-output')
        env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            env=env,bufsize=0,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self._threads=[threading.Thread(target=target,daemon=True,name='Locomotion-'+name)
            for name,target in (('reader',self._read),('writer',self._write),('stderr',self._read_stderr))]
        for thread in self._threads:thread.start()
        self._ready.wait(timeout)
        if not self._ready_details or self._error:
            self.close();raise RuntimeError(self._error or 'Locomotion worker startup timed out')
        return deepcopy(self._ready_details)

    def _accept_response(self,value):
        if (not isinstance(value,dict) or value.get('version')!=1 or value.get('mode')!=self.mode
                or value.get('physical_motion_completed') is not False):
            raise ValueError('Invalid locomotion worker identity/evidence')
        kind=value.get('type')
        if kind=='ready':
            if (value.get('clock') or {}).get('id')!=CLOCK_ID:raise ValueError('Locomotion clock mismatch')
            if value.get('live_output_enabled') is not (self.mode=='live' and self.enable_locomotion_output):
                raise ValueError('Locomotion output flag mismatch')
            self._ready_details=deepcopy(value);self._ready.set()
        elif kind=='status':
            sent=value.get('at');now=monotonic()
            if (not finite(sent) or not -.05<=now-sent<=.75
                    or (self._status is not None and sent<=self._status['at'])):
                raise ValueError('Stale or reordered locomotion status')
            self._status=deepcopy(value);self._received_at=sent
        elif kind=='ack':
            identity=value.get('request_id');operation=value.get('operation')
            if operation not in ('move','stop') or not token(identity):
                raise ValueError('Invalid locomotion acknowledgement')
            # Never adopt a response as a new command identity.
            if value.get('session_id')!=self._session:return
            if operation=='move' and identity!=self._move_request:return
            if operation=='stop' and identity!=self._stop_request:return
            if value.get('status')!='accepted':
                if operation=='move':self._move_request=None;self._heartbeat=None
                else:
                    self._move_request=None;self._stop_request=None;self._heartbeat=None
            self._acks.put_nowait(deepcopy(value))
        else:raise ValueError('Unexpected locomotion response')

    def _read(self):
        try:
            while True:
                line=self.process.stdout.readline(16385)
                if not line:break
                if len(line)>16384:raise ValueError('Oversized locomotion response')
                value=json.loads(line)
                with self._lock:self._accept_response(value)
        except Exception as error:
            with self._lock:self._error=type(error).__name__+': '+str(error);self._heartbeat=None
        finally:
            with self._lock:
                if not self._closing:self._error=self._error or 'Locomotion worker exited unexpectedly'
                self._heartbeat=None
            self._ready.set()

    def _read_stderr(self):
        for line in iter(self.process.stderr.readline,b''):
            with self._lock:self._stderr.append(line.decode('utf-8',errors='replace').strip()[-500:])

    def _next_write(self):
        with self._lock:
            if self._closing:return None
            while self._commands:
                value=self._commands.popleft()
                if value['operation']=='stop':return value
                if not self._error and not self._stop_latched and value['request_id']==self._move_request:
                    return value
            if self._error or self._stop_latched:self._heartbeat=None
            value,self._heartbeat=self._heartbeat,None
            return value

    def _write(self):
        import time
        while not self._closing:
            value=self._next_write()
            if value is None:time.sleep(.01);continue
            if monotonic()>=value['expires_at']:
                with self._lock:
                    if value['operation']=='move':
                        self._error='Movement expired before local dispatch';self._move_request=None;self._heartbeat=None
                continue
            try:
                data=(json.dumps(value,allow_nan=False)+'\n').encode('utf-8')
                # Cancellation may have superseded a request since dequeueing.
                # Already-written bytes cannot be retracted; the worker's stop
                # reader and finite remote lease cover that in-transit case.
                if not self._still_current(value):continue
                self.process.stdin.write(data)
                self.process.stdin.flush()
            except (OSError,ValueError) as error:
                with self._lock:self._error='Locomotion writer failed: '+str(error);self._heartbeat=None
                return

    def _still_current(self,value):
        with self._lock:
            if self._closing or monotonic()>=value['expires_at']:return False
            if value['operation']=='stop':return value['request_id']==self._stop_request
            return (not self._error and not self._stop_latched
                    and value['request_id']==self._move_request and value['session_id']==self._session)

    def _available(self):
        return (not self._closing and self.process is not None and self.process.poll() is None
                and self._ready_details is not None and not self._error)

    def move(self,direction,session_id,*,distance_m=None,angle_degrees=None,source='text',request_id=None):
        motion_plan(direction,distance_m=distance_m,angle_degrees=angle_degrees,source=source)
        identity=request_id or str(uuid.uuid4())
        if not token(identity) or not token(session_id):raise ValueError('Invalid locomotion identity')
        with self._lock:
            if not self._available():raise RuntimeError('Locomotion worker unavailable')
            state=self._status or {}
            if self._move_request or self._stop_request or state.get('busy'):
                raise RuntimeError('Locomotion commands cannot be queued')
            if state.get('requires_operator_check'):raise RuntimeError('Physical state requires operator check')
            self._move_request=identity;self._session=session_id;self._stop_latched=False
            self._commands.append({'version':1,'operation':'move','request_id':identity,'session_id':session_id,
                'expires_at':monotonic()+.5,'direction':direction,'distance_m':distance_m,
                'angle_degrees':angle_degrees,'source':source})
            self.tick()
            return identity

    def stop(self,session_id,reason='operator_stop'):
        if not token(session_id):raise ValueError('Invalid locomotion session')
        with self._lock:
            self._heartbeat=None;self._commands.clear();self._stop_latched=True
            if not self._available():return None
            if self._stop_request:return self._stop_request
            identity=str(uuid.uuid4());self._stop_request=identity;self._session=session_id
            self._commands.appendleft({'version':1,'operation':'stop','request_id':identity,'session_id':session_id,
                'expires_at':monotonic()+.5,'reason':str(reason)[:120]})
            return identity

    def tick(self):
        with self._lock:
            if not self._available() or self._stop_latched or not self._move_request:return
            if self._received_at is not None and monotonic()-self._received_at>.5:
                self._error='Locomotion status lost';self._heartbeat=None
                # Existing worker independently expires the previous lease.
                return
            self._heartbeat={'version':1,'operation':'heartbeat','request_id':self._move_request,
                'session_id':self._session,'expires_at':monotonic()+OWNER_LEASE_SECONDS}

    def poll(self):
        values=[]
        while True:
            try:values.append(self._acks.get_nowait())
            except queue.Empty:return values

    def snapshot(self):
        with self._lock:
            status=deepcopy(self._status)
            busy=bool(self._move_request or self._stop_request or (status or {}).get('busy'))
            return {'ready':self._available(),'mode':self.mode,'busy':busy,'has_pending':bool(self._move_request or self._stop_request),
                'stop_pending':bool(self._stop_request),
                'status':status,'ready_details':deepcopy(self._ready_details),'error':self._error,
                'requires_operator_check':bool((status or {}).get('requires_operator_check') or (busy and self._error)),
                'status_age_seconds':monotonic()-self._received_at if self._received_at is not None else None,
                'physical_motion_completed':False,'stderr_tail':list(self._stderr)}

    def close(self,timeout=1.2):
        process=self.process
        if process is None:return
        with self._lock:self._closing=True;self._heartbeat=None;self._commands.clear()
        try:
            if process.stdin:process.stdin.close()
        except OSError:pass
        try:process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=.5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=.5)
            self._error='Worker did not acknowledge shutdown; finite remote lease only, physical state unverified'
        for thread in self._threads:thread.join(.2)
        for pipe in (process.stdout,process.stderr):
            if pipe:pipe.close()

