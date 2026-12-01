"""Front-view static crane poses requested by the operator.

This observer emits retained candidate events, never robot commands. The image
plane is aspect-corrected and never uses MediaPipe's uncertain image-depth z.
Artifact/reference bindings are shared with the existing seven trained motions.
"""
from collections import deque
from collections.abc import Mapping
import math
import uuid

from crane_vision import INTENTS, REFERENCE_INTENTS, _finite, _normalize, _distance


STATIC_PROFILE_ID = 'camera_static_poses_v1'
_SIDES = ('left', 'right')


class StaticCraneRecognizer:
    def __init__(self, *, reference_intents=None, labels_confirmed=False,
                 both_arms_up_intent='EMERGENCY_STOP', max_gap_seconds=.30):
        if reference_intents is not None and not isinstance(reference_intents, Mapping):
            raise ValueError('Invalid static-pose reference mapping')
        self.reference_intents = dict(REFERENCE_INTENTS if reference_intents is None else reference_intents)
        if (set(self.reference_intents) != set(REFERENCE_INTENTS) or
                any(not isinstance(v,str) for v in self.reference_intents.values()) or
                set(self.reference_intents.values()) != INTENTS or type(labels_confirmed) is not bool):
            raise ValueError('Invalid static-pose reference mapping')
        if both_arms_up_intent not in ('STOP', 'EMERGENCY_STOP'):
            raise ValueError('Invalid both-arms-up assignment')
        self.labels_confirmed = labels_confirmed
        self.both_arms_up_intent = both_arms_up_intent
        self.max_gap_seconds = _finite(max_gap_seconds)
        if self.max_gap_seconds is None or not .05 <= self.max_gap_seconds <= 1:
            raise ValueError('Invalid observation gap')
        self._reference_for_intent = {v:k for k,v in self.reference_intents.items()}
        self.profile = {'id':STATIC_PROFILE_ID, 'camera_view_scope':'front_view_only',
                        'gesture_type':'static_pose', 'both_arms_up_intent':both_arms_up_intent,
                        'validated_on_real_recordings':False}
        self._run_id = str(uuid.uuid4())
        self._sequence = 0
        self._last_published = None
        self._latest_event = None
        self.event_retention_seconds = .6
        self._geometry = None
        self.reset('initial_neutral_required')

    def reset(self, reason='manual_reset'):
        self._history = deque(maxlen=90)
        self._last_timestamp = None
        self._last_valid_frame = None
        self._invalid_since = None
        self._candidate = None
        self._candidate_since = None
        self._candidate_frames = 0
        self._neutral_since = None
        self._neutral_frames = 0
        self._armed = False
        self._event_available = False
        self._latest_event = None
        self._arming_reason = 'initial_neutral_required' if reason == 'initial_neutral_required' else 'neutral_required_after_tracking_loss'
        return self._result('dropped', reasons=[reason])

    @staticmethod
    def _waist(frame, side):
        arm = frame['arms'][side]
        wrist, elbow = arm['wrist'], arm['elbow']
        hip = frame['points'][23 if side == 'left' else 24]
        direction = -1 if side == 'left' else 1
        # A hand on the waist is close to the hip with a bent/outward elbow.
        # A naturally hanging, straight arm must not count as the waist anchor.
        bent = arm['extension'] <= .90 or direction*(elbow[0]-wrist[0]) >= .05
        return (wrist[1] >= .3 and abs(wrist[0]-hip[0]) <= .70
                and -.85 <= wrist[1]-hip[1] <= .45 and bent)

    @staticmethod
    def _down_outward(frame, side):
        arm = frame['arms'][side]
        shoulder, elbow, wrist = arm['shoulder'], arm['elbow'], arm['wrist']
        direction = -1 if side == 'left' else 1
        outward = direction*(wrist[0]-shoulder[0])
        downward = wrist[1]-shoulder[1]
        # Both arms form a downward, outward "ha" shape. The slope accepts
        # ordinary 13–55 degree opening with margin, while hanging arms and
        # horizontal arms are distinct. Each arm is checked independently.
        return (downward >= .65 and outward >= .22
                and .22*downward <= outward <= 1.5*downward
                and elbow[1] >= shoulder[1]+.10
                and wrist[1] >= elbow[1]+.15)

    def _classify(self, frame):
        arms = frame['arms']
        left, right = arms['left']['wrist'], arms['right']['wrist']
        le, re = arms['left']['elbow'], arms['right']['elbow']
        gap = abs(right[0]-left[0])
        # The overhead circle needs converged hands and visibly outward elbows.
        circle = (left[1] <= -.50 and right[1] <= -.50 and gap <= .85
                  and re[0]-le[0] >= .8 and le[0] <= left[0]-.12
                  and re[0] >= right[0]+.12 and max(le[1],re[1]) <= .20
                  and left[1] <= le[1]-.10 and right[1] <= re[1]-.10)
        if circle:
            return 'WORK_COMPLETE', 'overhead_circle'
        raised = (left[1] <= -.45 and right[1] <= -.45 and gap >= .75
                  and left[1] <= le[1]-.10 and right[1] <= re[1]-.10)
        if raised:
            return self.both_arms_up_intent, 'both_arms_raised_apart'
        if all(self._down_outward(frame,side) for side in _SIDES):
            return 'HOIST_DOWN', 'both_arms_down_outward'
        if self._waist(frame,'left'):
            shoulder = arms['right']['shoulder']
            dx,dy = right[0]-shoulder[0], right[1]-shoulder[1]
            if dx >= .45 and abs(dy) <= max(.60,.80*dx):
                return 'MOVE_RIGHT', 'left_hand_waist_right_arm_right'
            if dy <= -.50 and abs(dx) <= .85:
                return 'HOIST_UP', 'left_hand_waist_right_arm_up'
        if self._waist(frame,'right'):
            shoulder = arms['left']['shoulder']
            dx,dy = left[0]-shoulder[0], left[1]-shoulder[1]
            if dx <= -.45 and abs(dy) <= max(.60,.80*abs(dx)):
                return 'MOVE_LEFT', 'right_hand_waist_left_arm_left'
        return None, None

    def _result(self, status, candidate=None, *, timestamp=None, quality=0., feature=None,
                reasons=(), stable=False, event=False, repeated=False):
        valid = bool(self._event_available and self._latest_event is not None and timestamp is not None
                     and 0 <= timestamp-self._latest_event['observed_at'] <= self.event_retention_seconds)
        reference = self._reference_for_intent.get(candidate)
        needs_neutral = (not self._armed and self._last_published is not None
                         and candidate in (None, self._last_published))
        evidence = {**self.profile, 'profile':STATIC_PROFILE_ID, 'feature':feature,
                    'reference_id':reference, 'geometry_mode':'camera_image_plane',
                    'image_aspect_height_over_width':self._geometry,
                    'samples':len(self._history), 'window_seconds':round(self._history[-1]['t']-self._history[0]['t'],4) if self._history else 0,
                    'palm_orientation_verified':False, 'label_assignment_confirmed':self.labels_confirmed}
        return {'intent':'UNKNOWN','candidate':candidate,'confidence':quality,
                'confidence_kind':'landmark_quality_not_recognition_probability',
                'status':status,'reasons':list(reasons),'evidence':evidence,
                'recognition_profile':STATIC_PROFILE_ID,'requires_hand_landmarks':False,
                'stable_candidate':stable,'candidate_event':event,'reference_id':reference,
                'label_assignment_confirmed':self.labels_confirmed,'repeated_candidate':repeated,
                'candidate_sequence':self._sequence,'recognizer_run_id':self._run_id,
                'event_sequence':self._sequence,'latest_event':dict(self._latest_event) if self._latest_event else None,
                'event_valid':valid,'event_retention_seconds':self.event_retention_seconds,
                'armed':self._armed,'needs_neutral':needs_neutral,
                'arming_reason':self._arming_reason if needs_neutral else 'fresh_distinct_pose_allowed',
                'neutral':status=='neutral','dropped':status=='dropped',
                'execution_allowed':False,'robot_action':None,'calibration_required':True}

    def update(self, pose_landmarks, timestamp, people=1, *, hand_landmarks=None,
               image_aspect=1., image_plane=True):
        timestamp, image_aspect = _finite(timestamp), _finite(image_aspect)
        if timestamp is None:
            return self.reset('invalid_timestamp')
        if type(people) is not int or people != 1:
            return self.reset('subject_count_must_be_exactly_one')
        if image_aspect is None or not .1 <= image_aspect <= 10 or image_plane is not True:
            return self.reset('invalid_image_geometry')
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return self.reset('non_increasing_timestamp')
        if self._last_timestamp is not None and timestamp-self._last_timestamp > self.max_gap_seconds:
            self.reset('observation_gap')
            self._last_timestamp = timestamp
            return self._result('dropped',reasons=['observation_gap'])
        if self._geometry is not None and self._geometry != image_aspect:
            self.reset('image_geometry_changed')
        self._geometry = image_aspect
        frame = _normalize(pose_landmarks,timestamp,require_nose=False,image_aspect=image_aspect,
                           image_plane=True,min_confidence=.4)
        if frame is None:
            # A brief occlusion may preserve an already armed latch, but never
            # evidence, a pending candidate, or an event from before the loss.
            if self._invalid_since is None:
                self._invalid_since = timestamp
            invalid_since = self._invalid_since
            if timestamp-invalid_since > .8:
                self.reset('invalid_or_occluded_pose')
                self._invalid_since = invalid_since
            self._last_timestamp = timestamp
            self._history.clear()
            self._candidate,self._candidate_since,self._candidate_frames = None,None,0
            self._neutral_since,self._neutral_frames = None,0
            self._latest_event,self._event_available = None,False
            return self._result('dropped',reasons=['invalid_or_occluded_pose'])
        if self._invalid_since is not None and timestamp-self._invalid_since > .8:
            self.reset('invalid_or_occluded_pose')
        self._invalid_since = None
        if self._last_valid_frame is not None:
            previous = self._last_valid_frame
            if (_distance(previous['center'],frame['center'])/previous['scale'] > .40
                    or not .75 <= frame['scale']/previous['scale'] <= 1.33
                    or sum(a*b for a,b in zip(previous['axis'],frame['axis'])) < .8):
                self.reset('subject_or_geometry_discontinuity')
                self._last_timestamp = timestamp
                return self._result('dropped',reasons=['subject_or_geometry_discontinuity'])
        self._last_timestamp = timestamp
        self._last_valid_frame = frame
        self._history.append(frame)
        while self._history and timestamp-self._history[0]['t'] > 1.2:
            self._history.popleft()
        candidate,feature = self._classify(frame)
        if candidate:
            self._neutral_since,self._neutral_frames = None,0
            if candidate != self._candidate:
                self._candidate,self._candidate_since,self._candidate_frames = candidate,timestamp,1
            else:
                self._candidate_frames += 1
            hold = .45 if feature == 'both_arms_raised_apart' else .20
            stable = self._candidate_frames >= 3 and timestamp-self._candidate_since >= hold
            if stable and feature == 'both_arms_raised_apart':
                recent = [f for f in self._history if f['t'] >= timestamp-.35]
                stable = bool(recent and all(max(f['arms'][s]['wrist'][a] for f in recent)-min(f['arms'][s]['wrist'][a] for f in recent) <= .30 for s in _SIDES for a in (0,1)))
            event,repeated = False,False
            # A fresh first/different sign needs no neutral interlude. Retain
            # last_published across tracking resets to prevent a held sign from
            # repeating after occlusion or a camera observation gap.
            if stable and (self._armed or candidate != self._last_published):
                self._sequence += 1
                event,repeated = True,candidate==self._last_published
                self._last_published = candidate
                self._armed = False
                self._arming_reason = 'neutral_required_after_event'
                self._event_available = True
                self._latest_event = {'sequence':self._sequence,'intent':candidate,'observed_at':timestamp,
                                      'confidence':frame['quality'],'reference_id':self._reference_for_intent[candidate]}
            return self._result('candidate_unverified',candidate,timestamp=timestamp,quality=frame['quality'],
                                feature=feature,stable=stable,event=event,repeated=repeated,
                                reasons=['static_pose_candidate_requires_onsite_validation'])
        self._candidate,self._candidate_since,self._candidate_frames = None,None,0
        if all(frame['arms'][s]['resting'] for s in _SIDES):
            if self._neutral_since is None:
                self._neutral_since,self._neutral_frames = timestamp,1
            else:
                self._neutral_frames += 1
            if self._neutral_frames >= 5 and timestamp-self._neutral_since >= .25:
                self._armed = True
                self._arming_reason = 'ready'
                self._event_available = False
                return self._result('neutral',timestamp=timestamp,quality=frame['quality'])
        else:
            self._neutral_since,self._neutral_frames = None,0
        return self._result('collecting',timestamp=timestamp,quality=frame['quality'],
                            reasons=['static_pose_not_matched'])
