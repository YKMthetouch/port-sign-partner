"""Bounded asynchronous PC telemetry recording; never blocks arm control."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import threading
import time
from arm_clock import now as monotonic,details as clock_details


class ArmTelemetryRecorder:
    def __init__(self,path,*,mode,profile):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.fd=os.open(str(self.path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        self.mode,self.profile=mode,profile
        self.queue=queue.Queue(maxsize=512);self.dropped=0;self.written=0;self.error=None
        self.closed=False;self.stop=threading.Event()
        self.thread=threading.Thread(target=self._write,name='ArmTelemetryFile',daemon=True)
        self.thread.start()
        self.record({'type':'header','format':'g1_arm_telemetry/v1','mode':mode,'profile':profile,
            'clock':clock_details(),
            'physical_motion_completed':False,'note':'Transport acceptance is not robot receipt; measurements come from the selected source.'})

    def record(self,value):
        if self.closed:return
        try:self.queue.put_nowait(value)
        except queue.Full:self.dropped+=1

    def _write(self):
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:value=self.queue.get(timeout=.05)
                except queue.Empty:continue
                raw=(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
                while raw:
                    count=os.write(self.fd,raw)
                    if count<=0:raise OSError('Telemetry write failed')
                    raw=raw[count:]
                self.written+=1
        except Exception as error:self.error=type(error).__name__+': '+str(error)
        finally:os.close(self.fd)

    def snapshot(self):
        return {'path':str(self.path),'written_records':self.written,'dropped_records':self.dropped,
            'pending_records':self.queue.qsize(),'error':self.error,'thread_alive':self.thread.is_alive()}

    def close(self):
        if not self.closed:
            self.record({'type':'footer','at':monotonic(),'dropped_records':self.dropped})
            self.closed=True;self.stop.set();self.thread.join(1.)
        return self.snapshot()
