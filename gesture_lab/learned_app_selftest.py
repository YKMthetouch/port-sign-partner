"""Real local app/HTTP/SDK-mock/arm-worker test using actual trained artifacts.

Camera landmarks and optional voice are documented synthetic test inputs. The
arm worker is a transport fixture, not physical simulation; training/replay
evidence is separately hash-bound by the manifest. No devices are opened.
"""
from __future__ import annotations
import argparse
import base64
from copy import deepcopy
from datetime import datetime,timezone
from http.client import HTTPConnection
import json
import hashlib
from pathlib import Path
import sys
import threading
import time
import wave

from crane_vision import CraneRecognizer
from desk import DeskServer
from desk_runtime import DeskRuntime
from intent_commands import COMMAND_CATALOG

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from capture_pose_fixture import load_preview,sample_preview


def source_snapshot():
    paths=sorted(ROOT.glob('*.py'))
    return {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


class ProjectedCaptureCamera:
    def __init__(self):
        self._lock=threading.Lock();self._quit=threading.Event();self._thread=None
        self.recognizer=CraneRecognizer(profile='provided_recordings_v1')
        data=load_preview(ROOT.parent/'motion_training/runs/capsules_20261128_v2/2611280005_3/body_preview.json')
        self.frames=list(sample_preview(data,fps=30))
        self.value={'running':False,'state':'stopped','at':None,'error':None,'sequence':0,
            'label':'UNKNOWN','confidence':0.,'people':1,'inference_ms':0.,'recognition_scheme':'crane',
            'source':'synthetic_capture_projection','thread_alive':False}

    def start(self,**options):
        self.started=time.monotonic();self.value.update(running=True,state='running',thread_alive=True)
        self._thread=threading.Thread(target=self._run,daemon=True);self._thread.start()

    def _run(self):
        while not self._quit.is_set():
            now=time.monotonic();index=min(int((now-self.started)*30),len(self.frames)-1)
            _,_,pose=self.frames[index]
            result=self.recognizer.update(pose,now)
            with self._lock:self.value.update(at=now,sequence=self.value['sequence']+1,crane_result=result)
            self._quit.wait(1/30)

    def stop(self,timeout=2.):
        self._quit.set()
        if self._thread:self._thread.join(timeout)
        with self._lock:self.value.update(running=False,state='stopped',thread_alive=False)
        return self.snapshot()

    def snapshot(self):
        with self._lock:return deepcopy(self.value)

    def frame(self):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--profile',default='g1_29_arms14',choices=('g1_29_arms14','g1_23_arms10'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sources',choices=('text','all'),default='all')
    parser.add_argument('--intents',nargs='+',choices=tuple(COMMAND_CATALOG),default=list(COMMAND_CATALOG))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    report={'started_at_utc':datetime.now(timezone.utc).isoformat(),'manifest':str(args.manifest.resolve()),
        'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'source_sha256_at_start':source_snapshot(),
        'mode':'mock','profile':args.profile,'robot_commands_sent':False,'devices_opened':False,
        'camera_input':'conditional robot FK projection, not human-camera accuracy',
        'voice_input':'synthetic Haruka recording, not live microphone accuracy',
        'arm_execution':'transport fixture; physics replay is separate manifest evidence','cases':[],'passed':False}
    runtime=server=None;thread=keeper=None;quit_keeper=threading.Event();keeper_errors=[]
    def save():
        (args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    try:
        runtime=DeskRuntime(mode='mock',motion_backend='learned_arm',arm_profile=args.profile,
            learned_manifest=args.manifest,run_dir=args.output/'runtime',camera_factory=ProjectedCaptureCamera,
            confirmation_mode='handsign',view_timeout=3.)
        server=DeskServer(runtime,0)
        thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.05},daemon=True);thread.start()
        def request(method,path,payload=None,timeout=30):
            connection=HTTPConnection('127.0.0.1',server.server_port,timeout=timeout)
            try:
                body=json.dumps(payload,ensure_ascii=False).encode('utf8') if payload is not None else None
                connection.request(method,path,body,headers={'Content-Type':'application/json','Origin':server.origin,
                    'X-Desk-Token':server.token})
                response=connection.getresponse();value=json.loads(response.read())
                if response.status!=200:raise RuntimeError(f'HTTP {response.status}: {value}')
                return value
            finally:connection.close()
        def keep_view():
            while not quit_keeper.wait(.15):
                try:request('GET','/api/state',timeout=5)
                except Exception as error:keeper_errors.append(str(error));return
        keeper=threading.Thread(target=keep_view,daemon=True);keeper.start()
        cases=[('text',intent) for intent in args.intents]
        if args.sources=='all':cases.extend((('camera','HOIST_UP'),('voice','HOIST_UP')))
        for number,(source,intent) in enumerate(cases):
            state=request('GET','/api/state')
            if number:
                state=request('POST','/api/action',{'action':'restart','session_id':state['session_id'],
                    'persona':('standard','gentle','kansai')[number%3],
                    'voice':('haruka','metan','zundamon')[number%3],'speech_rate':'normal'})
            session=state['session_id'];identity=f'selftest-{number}'
            binding=runtime._custom_registry.resolve(intent)
            case={'source':source,'intent':intent,'artifact_sha256':binding['artifact_sha256'],
                'reference_id':binding['reference_id'],'phases':[],'passed':False}
            report['cases'].append(case);began=time.monotonic()
            time.sleep(.4)
            if source=='camera':
                request('POST','/api/action',{'action':'camera_start','session_id':session,'recognition_scheme':'crane'})
            else:
                text=COMMAND_CATALOG[intent]['example_utterance']
                if source=='voice':
                    with wave.open(str(ROOT/'runs/multimodal_prep/speech_selftest_v2/hoist_up.wav'),'rb') as audio:
                        pcm=audio.readframes(audio.getnframes())
                    transcription=request('POST','/api/transcribe',{'session_id':session,'utterance_id':identity,
                        'sample_rate':16000,'pcm_base64':base64.b64encode(pcm).decode('ascii')},timeout=60)
                    text=transcription['text'];case['transcript']=text
                request('POST','/api/action',{'action':'command_submit','session_id':session,
                    'source':source,'text':text,'utterance_id':identity})
            deadline=began+binding['duration_seconds']*1.3+30
            while time.monotonic()<deadline:
                state=request('GET','/api/state');flow=state['desk']['custom_motion']['workflow']
                phase=flow['phase']
                if not case['phases'] or case['phases'][-1]['phase']!=phase:
                    case['phases'].append({'phase':phase,'seconds':round(time.monotonic()-began,3)})
                    save()
                if phase=='finished_unverified':
                    if flow['context']['intent']!=intent:raise AssertionError('Wrong intent executed')
                    if flow['binding']['artifact_sha256']!=binding['artifact_sha256']:raise AssertionError('Wrong artifact executed')
                    if flow['physical_motion_completed'] or flow['builtin_fallback_used']:raise AssertionError('Invalid completion/fallback claim')
                    case.update(passed=True,elapsed_seconds=time.monotonic()-began,final=flow)
                    case['arm_worker']=runtime._arm_client.snapshot()
                    break
                if phase in ('failed','unavailable','stopped_unverified') or keeper_errors:
                    case['final']=flow;raise AssertionError({'phase':phase,'reason':flow['reason'],'view_errors':keeper_errors})
                time.sleep(.05)
            else:raise TimeoutError('App motion workflow exceeded test duration')
            print(json.dumps({'source':source,'intent':intent,'passed':True,'elapsed_seconds':case['elapsed_seconds']}),flush=True)
            save()
        report['passed']=all(case['passed'] for case in report['cases']) and not keeper_errors
    except Exception as error:report['error']=type(error).__name__+': '+str(error)
    finally:
        quit_keeper.set()
        if keeper:keeper.join(6)
        if server:server.shutdown();server.server_close()
        if thread:thread.join(2)
        if runtime:runtime.close()
        report['finished_at_utc']=datetime.now(timezone.utc).isoformat();report['view_errors']=keeper_errors;save()
        report['source_sha256_at_finish']=source_snapshot()
        report['source_unchanged']=report['source_sha256_at_start']==report['source_sha256_at_finish']
        report['manifest_unchanged']=report['manifest_sha256']==hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        report['passed'] &= report['source_unchanged'] and report['manifest_unchanged']
        save()
    print(json.dumps({'passed':report['passed'],'report':str(args.output/'result.json'),'error':report.get('error')},ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
