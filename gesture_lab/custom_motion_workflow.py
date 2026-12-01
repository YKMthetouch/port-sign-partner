"""Single-inflight custom-motion RPC workflow; injected transport only.

No SDK import, process creation, retry queue, built-in action fallback, policy
streaming or raw-capture execution. The owner must grant exclusive bridge use.
"""
from __future__ import annotations
from copy import deepcopy
import math
import re
import time
import uuid

from command_audio import command_clip, announcement_text
from custom_motion_registry import RegistryError
from intent_commands import STOP_INTENTS

IDENTIFIER = re.compile(r'[A-Za-z0-9_.:-]{1,128}\Z')


class CustomMotionWorkflow:
    def __init__(self, bridge, registry, event_sink=None, clock=time.monotonic, rpc_timeout=5.0,
                 signal_stop_motions=False):
        if type(rpc_timeout) not in (int, float) or not math.isfinite(rpc_timeout) or rpc_timeout <= 0:
            raise ValueError('invalid rpc timeout')
        self.bridge, self.registry, self.event_sink, self.clock = bridge, registry, event_sink, clock
        self.rpc_timeout = rpc_timeout
        self.signal_stop_motions = bool(signal_stop_motions)
        self._phase = 'idle'
        self._reason = None
        self._context = self._binding = self._inflight = None
        self._settle_at = self._finish_at = None
        self._stop_requested = self._stop_sent = self._execute_sent = False
        self._uncertain = False
        self._seen = {}
        self._last_now = None
        self._last_response = None

    def _now(self):
        now = self.clock()
        if type(now) not in (int, float) or not math.isfinite(now) or (self._last_now is not None and now < self._last_now):
            raise ValueError('invalid monotonic clock')
        self._last_now = now
        return now

    def _emit(self, kind, **details):
        if self.event_sink:
            self.event_sink({'kind': kind, 'session_id': self._context['session_id'] if self._context else None,
                'physical_motion_completed': False, 'raw_capture_executed': False, **details})

    def _fail(self, reason, *, uncertain=False):
        self._phase, self._reason = 'failed', reason
        self._settle_at = self._finish_at = None
        self._uncertain |= uncertain

    def _send(self, operation, payload, now):
        if self._inflight is not None:
            return False
        backend = self.bridge.snapshot()
        if not backend.get('ready') or backend.get('busy'):
            self._fail('bridge_unavailable', uncertain=self._execute_sent)
            return False
        request = {'version': 1, 'session_id': self._context['session_id'],
            'proposal_id': self._context['request_id'], 'request_id': str(uuid.uuid4()),
            'operation': operation, 'payload': payload, 'expires_at': now+self.rpc_timeout}
        try:
            self._emit('custom_motion_rpc_requested', request=deepcopy(request))
        except Exception:
            self._fail('audit_unavailable', uncertain=self._execute_sent)
            return False
        self._inflight = {'request': request, 'timed_out': False}
        self._phase = operation+'_pending'
        if operation == 'custom_execute':
            self._execute_sent = True
        if operation == 'custom_stop':
            self._stop_sent = True
        try:
            if self.bridge.submit(deepcopy(request)) is False:
                raise RuntimeError('submission rejected')
        except Exception:
            self._inflight = None
            self._fail('bridge_submit_failed', uncertain=operation in ('custom_execute','custom_stop'))
            return False
        return True

    def start(self, intent, source, request_id, session_id, persona='standard', voice='haruka', rate='normal',
              announcement_intent=None):
        now = self._now()
        if source not in ('text','voice','camera') or any(type(v) is not str or not IDENTIFIER.fullmatch(v) for v in (request_id,session_id)):
            raise ValueError('invalid command identity or source')
        if announcement_intent is not None and (source,intent,announcement_intent)!=('camera','EMERGENCY_STOP','STOP'):
            raise ValueError('Unsupported camera announcement override')
        spoken_intent = intent if announcement_intent is None else announcement_intent
        fingerprint = (intent, source, session_id, persona, voice, rate, spoken_intent)
        if request_id in self._seen:
            if self._seen[request_id] != fingerprint:
                raise ValueError('request identity reused')
            return self.snapshot()
        if len(self._seen) >= 4096:
            raise ValueError('new session required')
        if intent in STOP_INTENTS and not self.signal_stop_motions:
            if self._context is None:
                self._context = {'intent':intent,'source':source,'request_id':request_id,'session_id':session_id}
            elif self._context['session_id'] != session_id:
                raise ValueError('stale session')
            self._seen[request_id] = fingerprint
            return self.stop(reason=intent.lower())
        if self._inflight or self._phase not in ('idle','finished_unverified','unavailable') or self._stop_requested:
            return {**self.snapshot(), 'start_rejected': 'workflow_busy_or_stopped'}
        clip = command_clip(spoken_intent, persona, voice, rate)
        self._seen[request_id] = fingerprint
        self._context = {'intent':intent,'source':source,'request_id':request_id,'session_id':session_id,
                         'clip':clip,'echo_text':announcement_text(spoken_intent,persona),
                         'announcement_intent':spoken_intent}
        self._reason = None
        self._execute_sent = False
        try:
            self._binding = self.registry.resolve(intent)
        except RegistryError as error:
            self._phase, self._reason, self._binding = 'unavailable', error.code, None
            return self.snapshot()
        self._send('custom_list', {}, now)
        return self.snapshot()

    def _response(self, response, now):
        if not isinstance(response,dict) or self._inflight is None:
            return
        request = self._inflight['request']
        if any(response.get(key) != request[key] for key in ('session_id','proposal_id','request_id')):
            return
        timed_out = self._inflight['timed_out'] or now >= request['expires_at']
        self._inflight = None
        operation = request['operation']
        self._last_response = {key:response.get(key) for key in ('operation','status','code','source')}
        valid = (type(response.get('version')) is int and response['version'] == 1 and response.get('operation') == operation
            and response.get('status') == 'ok' and type(response.get('code')) is int and response['code'] == 0
            and response.get('physical_motion_completed') is False
            and response.get('source') in ('mock_sdk','live_sdk')
            and response.get('source') == self.bridge.snapshot().get('source')
            and type(response.get('api_called')) is bool)
        if self.bridge.snapshot().get('mode') == 'mock' and response.get('api_called') is not False:
            valid = False
        if timed_out or not valid:
            self._fail('rpc_timeout' if timed_out else 'rpc_failed_or_malformed', uncertain=operation in ('custom_execute','custom_stop'))
            return
        if self._stop_requested and operation != 'custom_stop':
            return
        if operation == 'custom_list':
            actions = response.get('custom_actions')
            matches = [a for a in actions if isinstance(a,dict) and a.get('name') == self._binding['robot_action_name']] if isinstance(actions,list) else []
            if len(matches) != 1:
                self._phase, self._reason = 'unavailable','robot_motion_not_registered'
                return
            duration = matches[0].get('duration_seconds')
            if (type(duration) not in (int,float) or not math.isfinite(duration) or not 0 < duration <= 300
                    or abs(duration-self._binding['duration_seconds']) > .1):
                self._phase, self._reason = 'unavailable','registered_duration_mismatch'
                return
            self._send('play_audio', {'clip':self._context['clip']}, now)
        elif operation == 'play_audio':
            duration = response.get('audio_duration_seconds')
            if type(duration) not in (int,float) or not math.isfinite(duration) or not 0 <= duration <= 60:
                self._fail('invalid_audio_duration')
                return
            try:
                self._emit('custom_motion_audio_acknowledged', request_id=request['request_id'],
                    proposal_id=request['proposal_id'], clip=self._context['clip'], source=response['source'])
            except Exception:
                self._fail('audit_unavailable')
                return
            self._phase, self._settle_at = 'echo_settling', now+max(.3,duration)
        elif operation == 'custom_execute':
            self._phase, self._finish_at = 'motion_wait', now+self._binding['duration_seconds']
        elif operation == 'custom_stop':
            self._phase, self._reason = 'stopped_unverified', 'application_stop_api_acknowledged'

    def tick(self):
        now = self._now()
        if self._inflight and now >= self._inflight['request']['expires_at']:
            self._inflight['timed_out'] = True
            self._fail('rpc_timeout', uncertain=self._execute_sent)
        try:
            # Do not consume responses owned by the legacy workflow when idle.
            for response in self.bridge.poll() if self._inflight is not None else ():
                self._response(response,now)
        except Exception:
            self._fail('bridge_poll_failed', uncertain=self._execute_sent)
            return self.snapshot()
        if self._stop_requested:
            if not self._stop_sent and self._inflight is None and self._context:
                self._send('custom_stop', {}, now)
            return self.snapshot()
        if self._phase == 'echo_settling' and now >= self._settle_at:
            try:
                # Recheck source and trained-artifact hashes immediately before execution.
                current = self.registry.resolve(self._context['intent'])
                if current != self._binding:
                    raise RegistryError('binding_changed')
            except RegistryError as error:
                self._phase, self._reason = 'unavailable',error.code
                return self.snapshot()
            self._send('custom_execute', {'name':self._binding['robot_action_name']}, now)
        elif self._phase == 'motion_wait' and now >= self._finish_at:
            self._phase = 'finished_unverified'
        return self.snapshot()

    def stop(self, reason='operator_stop'):
        now = self._now()
        self._stop_requested = True
        self._settle_at = self._finish_at = None
        self._reason = str(reason)[:100]
        if self._context and self._inflight is None and not self._stop_sent:
            self._send('custom_stop', {}, now)
        elif self._inflight:
            self._phase = 'stop_waiting_for_inflight'
        else:
            self._phase = 'stopped_unverified'
        return self.snapshot()

    def snapshot(self):
        return deepcopy({'format':'custom_motion_workflow/v1','phase':self._phase,'reason':self._reason,
            'context':self._context,'binding':self._binding,'inflight':self._inflight,
            'owns_bridge':bool(self._inflight or self._phase in ('echo_settling','motion_wait')),
            'stop_requested':self._stop_requested,'motion_dispatched':self._execute_sent,
            'requires_operator_check':self._uncertain,'physical_motion_completed':False,
            'robot_emergency_stop_executed':False,'raw_capture_executed':False,
            'builtin_fallback_used':False,'command_queue_length':0,
            'last_response':self._last_response,
            'timing_note':'Duration wait is application pacing, not physical completion sensing.'})
