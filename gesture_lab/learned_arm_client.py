"""Nonblocking local client for the independently timed arm worker.

Only the owning app loop may refresh the command lease. Reader/writer threads
never renew it themselves, so a frozen app cannot keep a movement running.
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
import time
import uuid
from arm_clock import now as monotonic,CLOCK_ID


class LearnedArmClient:
    def __init__(self,python_executable,*,mode='mock',profile='g1_29_arms14',manifest=None,
                 labels=None,interface_address=None,enable_arm_output=False,run_dir=None):
        self.python=str(python_executable);self.mode=mode;self.profile=profile
        self.manifest,self.labels=manifest,labels
        self.interface_address=interface_address;self.enable_arm_output=enable_arm_output
        self.run_dir=Path(run_dir or Path(__file__).parent/'runs/learned_arm')
        self.process=None;self._lock=threading.RLock();self._ready=threading.Event()
        self._commands=queue.Queue(maxsize=8);self._acks=queue.Queue(maxsize=32)
        self._heartbeat=None;self._status=None;self._error=None;self._ready_details=None
        self._closing=False;self._threads=[];self._stderr=deque(maxlen=20)
        self._received_at=None;self._session=None

    def start(self,timeout=10.):
        if self.process is not None:raise RuntimeError('Worker already started')
        self.run_dir.mkdir(parents=True,exist_ok=True)
        command=[self.python,'-u',str(Path(__file__).with_name('learned_arm_worker.py')),
            '--mode',self.mode,'--profile',self.profile,'--trace-path',str(self.run_dir/'dds.log'),
            '--telemetry-path',str(self.run_dir/'telemetry.jsonl')]
        for flag,value in (('--manifest',self.manifest),('--labels',self.labels),('--interface-address',self.interface_address)):
            if value is not None:command.extend((flag,str(value)))
        if self.enable_arm_output:command.append('--enable-arm-output')
        env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            env=env,bufsize=0,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self._threads=[threading.Thread(target=target,daemon=True,name='LearnedArm-'+name)
            for name,target in (('reader',self._read),('writer',self._write),('stderr',self._read_stderr))]
        for thread in self._threads:thread.start()
        self._ready.wait(timeout)
        if not self._ready_details:
            self.close()
            raise RuntimeError(self._error or 'Arm worker startup timed out')
        return deepcopy(self._ready_details)

    def _read(self):
        try:
            while True:
                line=self.process.stdout.readline(65537)
                if not line:break
                if len(line)>65536:raise ValueError('Oversized arm response')
                value=json.loads(line)
                if not isinstance(value,dict) or value.get('version')!=1:raise ValueError('Invalid arm response')
                with self._lock:
                    kind=value.get('type')
                    if kind=='ready':
                        if value.get('mode')!=self.mode or value.get('profile')!=self.profile:
                            raise ValueError('Worker identity mismatch')
                        if (value.get('clock') or {}).get('id')!=CLOCK_ID:
                            raise ValueError('Worker clock domain mismatch')
                        self._ready_details=value;self._ready.set()
                    elif kind=='status':
                        if value.get('mode')!=self.mode:raise ValueError('Worker mode changed')
                        sent=value.get('at');received=monotonic()
                        if (type(sent) not in (int,float) or not 0<=received-sent<=.5
                                or (self._status is not None and sent<=self._status['at'])):
                            raise ValueError('Stale or out-of-order arm status')
                        self._status=value;self._received_at=sent
                    elif kind=='ack':self._acks.put_nowait(value)
                    else:raise ValueError('Unexpected arm response')
        except Exception as error:
            with self._lock:self._error=type(error).__name__+': '+str(error)
        finally:
            if not self._closing:
                with self._lock:self._error=self._error or 'Arm worker exited unexpectedly'
            self._ready.set()

    def _read_stderr(self):
        for line in iter(self.process.stderr.readline,b''):
            with self._lock:self._stderr.append(line.decode('utf-8',errors='replace').strip()[-1000:])

    def _write(self):
        while not self._closing:
            try:value=self._commands.get(timeout=.02)
            except queue.Empty:
                with self._lock:value,self._heartbeat=self._heartbeat,None
            if value is None:continue
            # A delayed heartbeat must never become fresh permission to move.
            if monotonic()>=value['expires_at']:continue
            try:
                data=(json.dumps(value,allow_nan=False)+'\n').encode('utf-8')
                self.process.stdin.write(data);self.process.stdin.flush()
            except (OSError,ValueError) as error:
                with self._lock:self._error='Arm writer failed: '+str(error)
                return

    def submit(self,operation,session_id,**payload):
        with self._lock:
            if self._closing or self.process is None or self.process.poll() is not None:
                raise RuntimeError('Arm worker unavailable')
            self._session=session_id
            identity=str(uuid.uuid4())
            self._commands.put_nowait({'version':1,'operation':operation,'request_id':identity,
                'session_id':session_id,'expires_at':monotonic()+4.,**payload})
            return identity

    def heartbeat(self,session_id):
        with self._lock:
            if not self._closing:
                self._heartbeat={'version':1,'operation':'heartbeat','session_id':session_id,
                    'expires_at':monotonic()+.2}

    def poll(self):
        replies=[]
        while True:
            try:replies.append(self._acks.get_nowait())
            except queue.Empty:return replies

    def snapshot(self):
        with self._lock:
            now=monotonic()
            return {'ready':bool(self._ready_details and self.process and self.process.poll() is None and not self._error),
                'mode':self.mode,'profile':self.profile,'status':deepcopy(self._status),
                'ready_details':deepcopy(self._ready_details),
                'status_age_seconds':now-self._received_at if self._received_at is not None else None,
                'error':self._error,'stderr_tail':list(self._stderr),'physical_motion_completed':False}

    def close(self,timeout=4.5):
        process=self.process
        if process is None:return
        # Closing stdin requests an immediate, bounded ownership fade. The
        # process is not terminated before it has had time to publish weight 0.
        self._closing=True
        try:
            if process.stdin:process.stdin.close()
        except OSError:pass
        try:process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=1.)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=1.)
            self._error='Worker did not exit after release window; physical state unverified'
        for thread in self._threads:thread.join(.5)
        for pipe in (process.stdout,process.stderr):
            if pipe:pipe.close()
