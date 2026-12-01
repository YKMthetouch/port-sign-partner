"""Shared camera/text/voice path: trained artifact, audible echo, arm worker.

No arm values enter from the UI. A separate worker owns the timed controller;
this workflow renews its lease only while the app is running and attached.
"""
from __future__ import annotations
from copy import deepcopy
import math
import time
import uuid

from command_audio import command_clip,announcement_text
from custom_motion_registry import RegistryError


class LearnedMotionWorkflow:
    def __init__(self,bridge,registry,arm,event_sink=None,clock=time.monotonic):
        self.bridge,self.registry,self.arm=bridge,registry,arm
        self.event_sink,self.clock=event_sink,clock
        self._phase='idle';self._reason=None;self._context=None;self._binding=None
        self._audio=None;self._arm_request=None;self._settle_at=None
        self._execute_sent=False;self._stop_requested=False;self._uncertain=False
        self._seen={};self._last_now=None;self._arm_status=None
        self._start_ack=False
        self._release_deadline=None

    def _now(self):
        now=self.clock()
        if type(now) not in (int,float) or not math.isfinite(now) or (self._last_now is not None and now<self._last_now):
            raise ValueError('Invalid workflow clock')
        self._last_now=now;return now

    def _emit(self,kind,**details):
        if self.event_sink:self.event_sink({'kind':kind,'session_id':self._context['session_id'] if self._context else None,
            'physical_motion_completed':False,'raw_capture_executed':False,'backend':'learned_arm',**details})

    def _arm_submit(self,operation,now,**payload):
        identity=self.arm.submit(operation,self._context['session_id'],**payload)
        self._arm_request={'request_id':identity,'operation':operation,'expires_at':now+5.}
        self._emit('learned_arm_request',operation=operation,request_id=identity,
            proposal_id=self._context['request_id'],artifact_sha256=self._binding['artifact_sha256'] if self._binding else None)

    def start(self,intent,source,request_id,session_id,persona='standard',voice='haruka',rate='normal',reference_id=None,
              announcement_intent=None):
        now=self._now()
        if source not in ('camera','text','voice'):raise ValueError('Invalid command source')
        # The trusted static-camera adapter may name the both-arms motion
        # "stop" aloud. It cannot use this field to select another motion.
        if announcement_intent is not None and (source,intent,announcement_intent)!=('camera','EMERGENCY_STOP','STOP'):
            raise ValueError('Unsupported camera announcement override')
        spoken_intent=intent if announcement_intent is None else announcement_intent
        fingerprint=(intent,source,session_id,persona,voice,rate,reference_id,spoken_intent)
        if request_id in self._seen:
            if self._seen[request_id]!=fingerprint:raise ValueError('Reused command identity')
            return self.snapshot()
        if len(self._seen)>=4096:raise ValueError('Command limit reached')
        self._seen[request_id]=fingerprint
        if self._phase not in ('idle','finished_unverified','unavailable') or self._audio or self._arm_request or self._stop_requested:
            return {**self.snapshot(),'start_rejected':'workflow_busy_or_stopped'}
        self._context={'intent':intent,'source':source,'request_id':request_id,'session_id':session_id,
            'clip':command_clip(spoken_intent,persona,voice,rate),'echo_text':announcement_text(spoken_intent,persona),
            'announcement_intent':spoken_intent,
            'reference_id':reference_id}
        self._reason=None;self._execute_sent=False;self._start_ack=False
        try:
            self._binding=self.registry.resolve(intent,require_label_confirmation=self.arm.mode=='live')
            if reference_id is not None and reference_id!=self._binding['reference_id']:
                raise RegistryError('camera_reference_binding_mismatch')
            self._arm_submit('prepare',now,intent=intent,artifact_sha256=self._binding['artifact_sha256'])
            self._phase='prepare_pending'
        except RegistryError as error:
            self._phase,self._reason,self._binding='unavailable',error.code,None
        except Exception as error:
            self._phase,self._reason='failed','arm_prepare_failed: '+str(error)
        return self.snapshot()

    def _play_audio(self,now):
        state=self.bridge.snapshot()
        if not state.get('ready') or state.get('busy'):raise RuntimeError('Audio bridge unavailable')
        request={'version':1,'session_id':self._context['session_id'],'proposal_id':self._context['request_id'],
            'request_id':str(uuid.uuid4()),'operation':'play_audio','payload':{'clip':self._context['clip']},
            'expires_at':now+8.}
        self._emit('custom_motion_rpc_requested',request=request)
        self.bridge.submit(request)
        self._audio={'request':request,'timed_out':False};self._phase='play_audio_pending'

    def _fail(self,reason,now):
        self._reason=str(reason)[:200]
        self._uncertain|=self._execute_sent
        self._settle_at=None
        if self._execute_sent:
            try:
                self._arm_submit('cancel',now)
                self._phase='releasing';self._stop_requested=True
                self._release_deadline=now+4.5
            except Exception:
                self._phase='failed';self._stop_requested=True
        else:self._phase='failed'

    def _poll_audio(self,now):
        if not self._audio:return
        request=self._audio['request']
        if now>=request['expires_at']:
            self._audio['timed_out']=True
            self._fail('audio_timeout',now)
        for response in self.bridge.poll():
            if any(response.get(key)!=request[key] for key in ('session_id','proposal_id','request_id')):continue
            timed_out=self._audio['timed_out'];self._audio=None
            if self._stop_requested:return
            duration=response.get('audio_duration_seconds')
            if (timed_out or response.get('operation')!='play_audio' or response.get('status')!='ok'
                    or response.get('code')!=0 or response.get('source')!=self.bridge.snapshot().get('source')
                    or response.get('physical_motion_completed') is not False
                    or type(duration) not in (int,float) or not math.isfinite(duration) or not 0<duration<=10):
                self._fail('audio_failed_or_invalid',now);return
            self._emit('custom_motion_audio_acknowledged',request_id=request['request_id'],
                proposal_id=request['proposal_id'],clip=self._context['clip'],source=response['source'])
            self._phase,self._settle_at='echo_settling',now+duration+.3

    def _poll_arm(self,now):
        for reply in self.arm.poll():
            pending=self._arm_request
            if not pending or reply.get('request_id')!=pending['request_id'] or reply.get('operation')!=pending['operation']:continue
            self._arm_request=None
            if reply.get('ok') is not True or now>=pending['expires_at']:
                self._fail(reply.get('error','arm_request_failed'),now);continue
            operation=pending['operation']
            if self._stop_requested and operation!='cancel':continue
            if operation=='prepare':self._play_audio(now)
            elif operation=='start':self._phase='motion_wait';self._start_ack=True
            elif operation=='cancel':self._phase='releasing'
        if self._arm_request and now>=self._arm_request['expires_at']:
            self._arm_request=None;self._fail('arm_request_timeout',now)
        arm_state=self.arm.snapshot();self._arm_status=arm_state.get('status')
        if self._execute_sent and self._phase in ('motion_wait','start_pending','releasing'):
            if (self._arm_status or {}).get('error'):
                self._uncertain=True
                if self._phase!='releasing':self._fail('arm_output_error: '+str(self._arm_status['error']),now)
            age=arm_state.get('status_age_seconds')
            if not arm_state.get('ready') or type(age) not in (int,float) or not 0<=age<=.5:
                if self._phase!='releasing':self._fail('arm_worker_status_lost',now)
                return
            status=(self._arm_status or {}).get('controller') or {}
            phase=status.get('phase')
            if phase=='completed_unverified' and self._start_ack and not self._stop_requested:
                self._phase='finished_unverified'
                self._emit('learned_motion_finished',proposal_id=self._context['request_id'],arm_status=status)
            elif phase=='completed_unverified' and self._stop_requested and not self._arm_status.get('error'):
                self._phase='stopped_unverified'
            elif phase in ('cancelled_unverified','failed_unverified'):
                self._phase='stopped_unverified' if self._stop_requested else 'failed'
                self._reason=self._reason or status.get('reason') or 'arm_motion_cancelled'
                self._uncertain|=self.arm.mode=='live'
            elif phase=='releasing' and not self._stop_requested and status.get('reason'):
                self._reason=status['reason'];self._stop_requested=True;self._phase='releasing'

    def tick(self):
        now=self._now()
        if self._context and self._phase in ('prepare_pending','play_audio_pending','echo_settling','start_pending','motion_wait'):
            self.arm.heartbeat(self._context['session_id'])
        try:
            self._poll_audio(now);self._poll_arm(now)
            if self._phase=='echo_settling' and not self._stop_requested and now>=self._settle_at:
                binding=self.registry.resolve(self._context['intent'],require_label_confirmation=self.arm.mode=='live')
                if binding!=self._binding:raise RegistryError('binding_changed')
                self._arm_submit('start',now,artifact_sha256=binding['artifact_sha256'])
                self._execute_sent=True;self._phase='start_pending'
            if self._stop_requested and not self._execute_sent and not self._audio:
                self._phase='stopped_unverified'
            if self._phase=='releasing' and self._release_deadline is not None and now>=self._release_deadline:
                self._phase='failed';self._reason='release_status_timeout'
                self._arm_request=None;self._uncertain|=self._execute_sent
        except Exception as error:self._fail(str(error),now)
        return self.snapshot()

    def stop(self,reason='operator_stop'):
        now=self._now();self._stop_requested=True;self._settle_at=None;self._reason=str(reason)[:200]
        self._release_deadline=now+4.5
        if self._context:
            try:self._arm_submit('cancel',now);self._phase='releasing'
            except Exception:self._phase='failed';self._uncertain|=self._execute_sent
        else:self._phase='stopped_unverified'
        return self.snapshot()

    def snapshot(self):
        active=self._phase in ('prepare_pending','play_audio_pending','echo_settling','start_pending','motion_wait','releasing')
        return deepcopy({'format':'custom_motion_workflow/v1','backend':'learned_arm','phase':self._phase,
            'reason':self._reason,'context':self._context,'binding':self._binding,'inflight':self._audio,
            'owns_bridge':bool(active or self._audio or self._arm_request),
            'speaker_busy':bool(self._audio or self._phase=='echo_settling'),
            'stop_requested':self._stop_requested,'motion_dispatched':self._execute_sent,
            'requires_operator_check':self._uncertain,'physical_motion_completed':False,
            'robot_emergency_stop_executed':False,'raw_capture_executed':False,'builtin_fallback_used':False,
            'command_queue_length':0,'arm':self._arm_status,'timing_note':'Worker state is not an onsite motion observation.'})
