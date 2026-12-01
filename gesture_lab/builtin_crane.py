"""Fixed high-level receipt gestures, not matching crane-direction motions.

Pure workflow only: the injected bridge owns transport. No SDK imports,
arbitrary action IDs, learned targets, custom actions, retries, or motion queue.
"""
from copy import deepcopy
import math
import time

from command_audio import command_clip, announcement_text
from custom_motion_registry import RegistryError
from custom_motion_workflow import CustomMotionWorkflow, IDENTIFIER
from intent_commands import COMMAND_CATALOG

_MAPPING = {
    'MOVE_LEFT': ('x-ray',24), 'MOVE_RIGHT': ('right hand up',23),
    'HOIST_UP': ('high wave',26), 'HOIST_DOWN': ('clap',17),
    'STOP': ('hands up',15), 'EMERGENCY_STOP': ('reject',22),
    'WORK_COMPLETE': ('high five',18),
}
NOTE = '既存動作による受付の合図です。クレーンの方向や標準合図を再現する動作ではありません。動作の応答を待ち、約2秒保持して腕を戻します。'


class BuiltinCraneRegistry:
    def resolve(self,intent):
        if not isinstance(intent,str) or intent not in _MAPPING:
            raise RegistryError('unsupported_intent')
        name,identity=_MAPPING[intent]
        return {'intent':intent,'robot_action_name':name,'robot_action_id':identity,
                'duration_seconds':2.,'builtin_substitution':True,'substitution_note':NOTE}

    def snapshot(self):
        return {'format':'builtin_crane_registry/v1','builtin_substitution':True,
                'bindings':[{'intent':intent,'available':True,'reason':None,'binding':self.resolve(intent)}
                            for intent in COMMAND_CATALOG],
                'raw_capture_execution_allowed':False,'builtin_fallback_available':True,
                'substitution_note':NOTE}


class BuiltinCraneWorkflow(CustomMotionWorkflow):
    """Reuse clock/audit helpers; own all RPC routing and lifecycle explicitly."""
    def __init__(self,bridge,registry=None,event_sink=None,clock=time.monotonic,rpc_timeout=12.,**kwargs):
        if kwargs and kwargs!={'signal_stop_motions':True}:
            raise ValueError('Unsupported builtin workflow options')
        super().__init__(bridge,registry or BuiltinCraneRegistry(),event_sink,clock,rpc_timeout,
                         signal_stop_motions=True)
        self._release_due=False

    def _send(self,operation,payload,now):
        if operation not in ('play_audio','gesture','release'):
            raise ValueError('Builtin workflow permits only audio, fixed gesture and release')
        if operation=='gesture':
            expected=BuiltinCraneRegistry().resolve(self._context['intent'])
            if payload!={'name':expected['robot_action_name']} or self._stop_requested:
                raise ValueError('Unreviewed or cancelled builtin gesture')
            self._execute_sent=True
        if operation=='release':
            if self._stop_sent:return False
            self._stop_sent=True;self._release_due=False
        ok=super()._send(operation,payload,now)
        if not ok and operation in ('gesture','release'):
            self._uncertain=True
            if operation=='gesture':self._release_due=True
        return ok

    def start(self,intent,source,request_id,session_id,persona='standard',voice='haruka',rate='normal',announcement_intent=None):
        now=self._now()
        binding=BuiltinCraneRegistry().resolve(intent)
        if source not in ('text','voice','camera') or any(type(v) is not str or not IDENTIFIER.fullmatch(v) for v in (request_id,session_id)):
            raise ValueError('invalid command identity or source')
        if announcement_intent is not None and (source,intent,announcement_intent)!=('camera','EMERGENCY_STOP','STOP'):
            raise ValueError('Unsupported camera announcement override')
        spoken=intent if announcement_intent is None else announcement_intent
        fingerprint=(intent,source,session_id,persona,voice,rate,spoken)
        if request_id in self._seen:
            if self._seen[request_id]!=fingerprint:raise ValueError('request identity reused')
            return self.snapshot()
        if len(self._seen)>=4096:raise ValueError('new session required')
        if self._context and self._context['session_id']!=session_id:raise ValueError('stale session')
        if intent in ('STOP','EMERGENCY_STOP') and self.snapshot()['owns_bridge']:
            self._seen[request_id]=fingerprint
            return self.stop(intent.lower())
        if self._inflight or self._phase not in ('idle','finished_unverified','unavailable') or self._stop_requested or self._uncertain:
            return {**self.snapshot(),'start_rejected':'workflow_busy_or_stopped'}
        clip=command_clip(spoken,persona,voice,rate)
        self._seen[request_id]=fingerprint
        self._context={'intent':intent,'source':source,'request_id':request_id,'session_id':session_id,
            'clip':clip,'echo_text':announcement_text(spoken,persona),'announcement_intent':spoken}
        self._binding=binding
        self._reason=None;self._execute_sent=False;self._stop_sent=False;self._release_due=False
        self._send('play_audio',{'clip':clip},now)
        return self.snapshot()

    def _response(self,response,now):
        if not isinstance(response,dict) or self._inflight is None:return
        request=self._inflight['request']
        if any(response.get(key)!=request[key] for key in ('session_id','proposal_id','request_id')):return
        operation=request['operation'];self._inflight=None
        self._last_response={key:response.get(key) for key in ('operation','status','code','source')}
        # Preserve the original gesture failure before a cleanup release ACK
        # replaces last_response. Record only bounded protocol scalars, not a
        # response dump, SDK trace, audio payload, or arbitrary nested fields.
        scalar_text=lambda key,limit: response[key][:limit] if isinstance(response.get(key),str) else None
        scalar_number=lambda key: response[key] if type(response.get(key)) in (int,float) and math.isfinite(response[key]) else None
        try:
            self._emit('builtin_motion_rpc_response',request_id=request['request_id'],
                proposal_id=request['proposal_id'],operation=operation,
                response_operation=scalar_text('operation',40),status=scalar_text('status',40),
                code=response.get('code') if type(response.get('code')) is int else None,
                source=scalar_text('source',40),message=scalar_text('message',400),
                api_called=response.get('api_called') if type(response.get('api_called')) is bool else None,
                arm_rpc_timeout_seconds=scalar_number('arm_rpc_timeout_seconds'),
                arm_rpc_elapsed_ms=scalar_number('arm_rpc_elapsed_ms'),
                execution_uncertain=response.get('execution_uncertain') if type(response.get('execution_uncertain')) is bool else None)
        except Exception:
            self._fail('audit_unavailable',uncertain=operation in ('gesture','release') or self._execute_sent)
            if operation!='release' and (self._execute_sent or self._stop_requested):self._release_due=True
            return
        backend=self.bridge.snapshot()
        valid=(type(response.get('version')) is int and response['version']==1
            and response.get('operation')==operation and response.get('status')=='ok'
            and type(response.get('code')) is int and response['code']==0
            and response.get('physical_motion_completed') is False
            and response.get('source') in ('mock_sdk','live_sdk') and response['source']==backend.get('source')
            and type(response.get('api_called')) is bool
            and (backend.get('mode')!='mock' or response['api_called'] is False))
        if now>=request['expires_at'] or not valid:
            self._fail('rpc_timeout' if now>=request['expires_at'] else 'rpc_failed_or_malformed',
                       uncertain=operation in ('gesture','release') or self._execute_sent)
            if operation!='release' and (self._execute_sent or self._stop_requested):self._release_due=True
            return
        if operation=='release':
            self._phase='stopped_unverified' if self._stop_requested else ('failed' if self._uncertain else 'finished_unverified')
            return
        if self._stop_requested:return
        if operation=='play_audio':
            duration=response.get('audio_duration_seconds')
            if type(duration) not in (int,float) or not math.isfinite(duration) or not 0<=duration<=60:
                self._fail('invalid_audio_duration');return
            try:self._emit('custom_motion_audio_acknowledged',request_id=request['request_id'],
                proposal_id=request['proposal_id'],clip=self._context['clip'],source=response['source'])
            except Exception:self._fail('audit_unavailable');return
            # Playback continues on G1 after the stream upload ACK. Start the
            # fixed receipt gesture now; do not add the whole WAV duration as
            # another delay. Stop/view checks still run before this tick.
            self._phase='echo_settling';self._settle_at=now
        elif operation=='gesture':
            self._phase='motion_wait';self._finish_at=now+2.

    def _release_when_available(self,now):
        if self._release_due and not self._stop_sent and self._inflight is None:
            backend=self.bridge.snapshot()
            if backend.get('ready') and not backend.get('busy'):
                self._send('release',{},now)

    def tick(self):
        now=self._now()
        if self._inflight and now>=self._inflight['request']['expires_at']:
            operation=self._inflight['request']['operation'];self._inflight=None
            self._fail('rpc_timeout',uncertain=self._execute_sent or operation=='release')
            if operation!='release' and (self._execute_sent or self._stop_requested):self._release_due=True
        try:
            for response in self.bridge.poll() if self._inflight is not None or self._release_due else ():
                self._response(response,now)
        except Exception:
            self._fail('bridge_poll_failed',uncertain=self._execute_sent)
            if self._execute_sent and not self._stop_sent:self._release_due=True
        if self._stop_requested:
            self._release_when_available(now);return self.snapshot()
        if self._phase=='echo_settling' and now>=self._settle_at:
            try:
                if self.registry.resolve(self._context['intent'])!=self._binding:
                    raise RegistryError('binding_changed')
            except RegistryError as error:self._fail(error.code)
            else:self._send('gesture',{'name':self._binding['robot_action_name']},now)
        elif self._phase=='motion_wait' and now>=self._finish_at:
            self._release_due=True
        self._release_when_available(now)
        return self.snapshot()

    def stop(self,reason='operator_stop'):
        # A completed gesture retains motion_dispatched as history. Changing
        # input or losing the viewer after its release must not latch a stop
        # onto that history and reject the next newly observed command.
        if (self._phase=='finished_unverified' and self._inflight is None
                and not self._release_due and not self._uncertain and not self._stop_requested
                and self._last_response is not None
                and self._last_response.get('operation')=='release'
                and self._last_response.get('status')=='ok'
                and type(self._last_response.get('code')) is int and self._last_response['code']==0):
            return self.snapshot()
        now=self._now();self._stop_requested=True
        self._settle_at=self._finish_at=None;self._reason=str(reason)[:100]
        if self._context and not self._stop_sent:self._release_due=True
        self._phase='stop_waiting_for_inflight' if self._inflight else 'stopped_unverified'
        self._release_when_available(now)
        return self.snapshot()

    def snapshot(self):
        binding=self._binding or {}
        return deepcopy({'format':'builtin_crane_workflow/v1','phase':self._phase,'reason':self._reason,
            'context':self._context,'binding':self._binding,'inflight':self._inflight,
            'owns_bridge':bool(self._inflight or self._release_due or self._phase in ('echo_settling','motion_wait')),
            'stop_requested':self._stop_requested,'motion_dispatched':self._execute_sent,
            'requires_operator_check':self._uncertain,'physical_motion_completed':False,
            'robot_emergency_stop_executed':False,'raw_capture_executed':False,
            'builtin_fallback_used':True,'builtin_substitution':True,'command_queue_length':0,
            'registered_action_name':binding.get('robot_action_name'),'registered_action_id':binding.get('robot_action_id'),
            'substitution_note':NOTE,'last_response':self._last_response,
            'timing_note':'Two-second dwell and API acknowledgements do not establish physical completion.'})
