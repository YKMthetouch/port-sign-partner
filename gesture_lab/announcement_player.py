"""Audio-only notification transport, with one bounded pending announcement."""
from __future__ import annotations
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import threading
import time
import uuid
from bridge_client import BridgeClient
from command_audio import COMMAND_AUDIO_CLIPS

ROOT=Path(__file__).resolve().parent

class AnnouncementPlayer:
    def __init__(self, sdk_python, *, mode='mock', interface=None, interface_address=None, run_dir=None, bridge_factory=BridgeClient):
        if mode not in ('mock','live'):
            raise ValueError('Invalid mode')
        self.mode=mode; self.sdk_python=sdk_python; self.interface=interface; self.interface_address=interface_address
        self.run_dir=Path(run_dir or ROOT/'runs/announcements');self.run_dir.mkdir(parents=True,exist_ok=True)
        self._factory=bridge_factory;self._lock=threading.RLock();self._quit=threading.Event()
        self._thread=None;self._bridge=None;self._pending=None;self._seen=deque(maxlen=512)
        self._session=str(uuid.uuid4())
        self._state={'state':'idle','source':'g1' if mode=='live' else 'sdk_mock','motion_commands_sent':False,
                     'audio_playback_completed':False,'last_response':None,'error':None}

    def submit(self, clip, event_id):
        if clip not in COMMAND_AUDIO_CLIPS or not isinstance(event_id,str) or not event_id or len(event_id)>128:
            raise ValueError('Unsupported announcement')
        with self._lock:
            if self._quit.is_set() or self._state['state'] in ('error','stopped'):
                return False
            if event_id in self._seen:
                return False
            self._seen.append(event_id)
            self._pending={'clip':clip,'event_id':event_id,'expires':time.monotonic()+15}
            self._state.update(state='pending',clip=clip,event_id=event_id)
            if self._thread is None:
                self._thread=threading.Thread(target=self._run,name='CraneAnnouncements',daemon=True);self._thread.start()
        return True

    def warmup(self):
        """Discover the speaker ahead of time, without sending any audio."""
        with self._lock:
            if self._thread is None and not self._quit.is_set():
                self._thread=threading.Thread(target=self._run,name='CraneAnnouncements',daemon=True)
                self._thread.start()

    def _record(self, event):
        with (self.run_dir/'events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'at':time.monotonic(),'mode':self.mode,'motion_commands_sent':False,**event},ensure_ascii=False)+'\n')

    def _run(self):
        bridge=None
        try:
            bridge=self._factory(self.sdk_python,mode=self.mode,interface=self.interface,interface_address=self.interface_address,
                                 dds_trace_path=self.run_dir/'dds.log',audio_only=True)
            with self._lock:self._bridge=bridge
            bridge.start()
            while not self._quit.is_set():
                with self._lock:
                    pending=self._pending;self._pending=None
                if pending is None:
                    self._quit.wait(.05);continue
                dispatch_at=time.monotonic()
                if pending['expires']<=dispatch_at:
                    self._record({'kind':'expired_before_dispatch','event_id':pending['event_id']});continue
                request={'version':1,'session_id':self._session,'proposal_id':str(uuid.uuid4()),'request_id':str(uuid.uuid4()),
                         'operation':'play_audio','payload':{'clip':pending['clip']},
                         'expires_at':min(dispatch_at+8,pending['expires'])}
                self._record({'kind':'audio_requested','request':request,'event_id':pending['event_id']})
                if self._quit.is_set():break
                # Logging/scheduling cannot extend the original pending deadline.
                if time.monotonic()>=request['expires_at']:
                    self._record({'kind':'expired_before_dispatch','event_id':pending['event_id']});continue
                bridge.submit(request)
                with self._lock:self._state.update(state='sending',clip=pending['clip'],event_id=pending['event_id'])
                response=None
                while not self._quit.is_set() and time.monotonic()<request['expires_at']:
                    for item in bridge.poll():
                        if all(item.get(k)==request[k] for k in ('session_id','proposal_id','request_id')):
                            response=item
                    if response is not None:break
                    self._quit.wait(.03)
                if self._quit.is_set():break
                if (response is None or time.monotonic()>=request['expires_at']
                        or response.get('code')!=0 or response.get('status')!='ok'):
                    raise RuntimeError('音声APIの応答がありません。自動再送はしません。')
                self._record({'kind':'audio_acknowledged','response':response,'event_id':pending['event_id']})
                with self._lock:self._state.update(state='acknowledged',last_response=deepcopy(response))
                # Avoid overlapping speech; this wait is cancellable, not an acoustic completion claim.
                self._quit.wait(min(10,max(0,float(response.get('audio_duration_seconds',0)))))
                with self._lock:
                    if not self._quit.is_set():self._state['state']='pending' if self._pending else 'idle'
        except Exception as error:
            with self._lock:self._state.update(state='error',error=str(error))
        finally:
            if bridge is not None:bridge.close()
            with self._lock:
                self._pending=None
                if self._state['state']!='error':self._state['state']='stopped'

    def snapshot(self):
        with self._lock:
            return {**deepcopy(self._state),'thread_alive':bool(self._thread and self._thread.is_alive()),
                    'pending_count':int(self._pending is not None),
                    'busy':self._state['state'] in {'pending','sending','acknowledged'}}

    def stop(self, timeout=2):
        self._quit.set()
        with self._lock:self._pending=None
        if self._thread is not None and self._thread is not threading.current_thread():self._thread.join(timeout)
        return self.snapshot()
