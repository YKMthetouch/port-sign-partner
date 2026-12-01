"""Recognition ergonomics regression checks; synthetic poses, no devices."""
import copy
import math
import unittest

from crane_vision import CraneRecognizer, PROFILE, _normalize, _oscillation
from test_crane_vision import frame


def point(pose, index, x, y, z=0.):
    pose[index].x, pose[index].y, pose[index].z = .5-.25*x, .45+.25*y, z


def natural_rest():
    pose = frame('neutral')
    for e, w, sign in ((13, 15, -1), (14, 16, 1)):
        point(pose, e, sign*.70, .32)
        point(pose, w, sign*1.05, .72, .14)
    return pose


def sign_pose(kind, t=0., natural_other=False):
    pose = frame('neutral')
    wave = math.sin(2*math.pi*1.25*t)
    if natural_other:
        other = natural_rest()
        for i in (13, 15):
            pose[i] = other[i]
    if kind in ('left', 'right', 'ambiguous_horizontal'):
        center = {'left':.65, 'right':1.25, 'ambiguous_horizontal':.975}[kind]
        point(pose, 14, .80, .10)
        point(pose, 16, center+.16*wave, .30)
    elif kind == 'up':
        point(pose, 14, .70, -.15)
        point(pose, 16, .95, -.30+.16*wave)
    elif kind == 'down':
        point(pose, 14, .70, .25)
        point(pose, 16, .95, .62+.18*wave)
    elif kind == 'stop':
        point(pose, 14, .70, -.25)
        point(pose, 16, .95, -.65)
    elif kind == 'emergency':
        for e, w, sign in ((13, 15, -1), (14, 16, 1)):
            point(pose, e, sign*.70, -.08)
            point(pose, w, sign*1.00, -.30+.18*wave)
    elif kind == 'complete':
        x = 1.10-.55*min(1.,max(0.,t)/.6)
        for e, w, sign in ((13, 15, -1), (14, 16, 1)):
            point(pose, e, sign*.72, -.25)
            point(pose, w, sign*x, -.75)
    return pose


def feed(recognizer, pose, start=0., seconds=.35, fps=30):
    return [recognizer.update(copy.deepcopy(pose),start+i/fps)
            for i in range(round(seconds*fps)+1)]


def recognize(kind, *, seconds=1.6, natural_other=False):
    r=CraneRecognizer()
    feed(r,natural_rest() if natural_other else frame('neutral'))
    states=[r.update(sign_pose(kind,i/30,natural_other),.5+i/30)
            for i in range(round(seconds*30)+1)]
    return states


class CraneErgonomicsTests(unittest.TestCase):
    def test_face_is_optional_only_for_recording_profile(self):
        for variant in ('missing','hidden','nonfinite','outside'):
            pose=frame('neutral')
            if variant=='missing':pose[0]=None
            elif variant=='hidden':pose[0].visibility=.1
            elif variant=='nonfinite':pose[0].x=math.nan
            else:pose[0].y=1.1
            with self.subTest(variant=variant):
                states=feed(CraneRecognizer(),pose)
                self.assertTrue(states[-1]['armed'])
                self.assertFalse(any(s['candidate_event'] for s in states))
                old=feed(CraneRecognizer(profile=PROFILE['id']),pose,seconds=.8)
                self.assertFalse(old[-1]['armed'])
                self.assertEqual(old[-1]['reasons'],['invalid_or_occluded_pose'])

    def test_relaxed_side_open_bent_arms_and_forward_hands_prepare_quickly(self):
        pose=natural_rest()
        normalized=_normalize(pose,0,require_nose=False)
        self.assertTrue(all(normalized['arms'][s]['resting'] for s in ('left','right')))
        self.assertTrue(any(not normalized['arms'][s]['down'] for s in ('left','right')))
        states=feed(CraneRecognizer(),pose)
        first=next(i/30 for i,s in enumerate(states) if s['armed'])
        self.assertGreaterEqual(first,.25)
        self.assertLessEqual(first,.30)
        self.assertTrue(all(not s['candidate_event'] and not s['execution_allowed'] for s in states))

    def test_at_least_five_valid_frames_and_quarter_second_are_required(self):
        r=CraneRecognizer()
        self.assertFalse(any(r.update(frame('neutral'),t)['armed'] for t in (0.,.1,.2,.3)))
        self.assertTrue(r.update(frame('neutral'),.4)['armed'])
        r=CraneRecognizer()
        self.assertFalse(feed(r,frame('neutral'),seconds=.20)[-1]['armed'])

    def test_lowering_arms_uses_recent_consecutive_rest_not_old_raised_window(self):
        r=CraneRecognizer()
        feed(r,frame('hands_up'),seconds=.4)
        states=feed(r,natural_rest(),start=.5,seconds=.35)
        first=next(.5+i/30 for i,s in enumerate(states) if s['armed'])
        self.assertLessEqual(first,.80)

    def test_invalid_hand_or_hip_cannot_prepare_or_publish(self):
        for index in (11,12,13,14,15,16,23,24):
            for fault in ('missing','visibility','clipped'):
                pose=natural_rest()
                if fault=='missing':pose[index]=None
                elif fault=='visibility':pose[index].visibility=.59
                else:pose[index].x=1.0
                states=feed(CraneRecognizer(),pose,seconds=1.)
                self.assertFalse(any(s['armed'] or s['candidate_event'] for s in states),(index,fault))

    def test_raised_horizontal_and_crossed_arms_do_not_prepare(self):
        for kind in ('hands_up','t_pose','complete'):
            states=feed(CraneRecognizer(),frame(kind),seconds=1.5)
            self.assertFalse(any(s['armed'] or s['candidate_event'] for s in states),kind)

    def test_diagram_profile_keeps_original_neutral_timing(self):
        r=CraneRecognizer(profile=PROFILE['id'])
        self.assertFalse(feed(r,frame('neutral'),seconds=.35)[-1]['armed'])
        states=feed(r,frame('neutral'),start=.4,seconds=.4)
        self.assertTrue(states[-1]['armed'])

    def test_one_invalid_frame_revokes_ready_and_cannot_restore_old_event(self):
        r=CraneRecognizer();feed(r,frame('neutral'))
        states=feed(r,sign_pose('stop'),start=.5,seconds=1.2)
        self.assertEqual(sum(s['candidate_event'] for s in states),1)
        lost=r.update(None,1.75)
        self.assertFalse(lost['armed']);self.assertFalse(lost['event_valid'])
        states=feed(r,sign_pose('stop'),start=1.8,seconds=1.)
        self.assertFalse(any(s['candidate_event'] or s['event_valid'] for s in states))

    def test_all_seven_signs_accept_smaller_motion_and_natural_other_arm(self):
        expected={'left':'MOVE_LEFT','right':'MOVE_RIGHT','up':'HOIST_UP','down':'HOIST_DOWN',
                  'stop':'STOP','emergency':'EMERGENCY_STOP','complete':'WORK_COMPLETE'}
        for kind,intent in expected.items():
            with self.subTest(kind=kind):
                states=recognize(kind,natural_other=kind not in ('emergency','complete'))
                self.assertEqual([s['candidate'] for s in states if s['candidate_event']],[intent])

    def test_ambiguous_direction_and_single_stroke_remain_unassigned(self):
        states=recognize('ambiguous_horizontal')
        self.assertFalse(any(s['candidate_event'] for s in states))
        values=[.2+i*.01 for i in range(40)]
        times=[i/30 for i in range(40)]
        self.assertFalse(_oscillation(values,times,.10,minimum_turns=2,minimum_range=.24)['valid'])

    def test_two_reversals_suffice_only_for_recording_oscillation_parameters(self):
        times=[i/30 for i in range(33)]
        values=[.16*math.sin(2*math.pi*1.25*t) for t in times]
        self.assertTrue(_oscillation(values,times,.10,minimum_turns=2,minimum_range=.24)['valid'])
        self.assertFalse(_oscillation(values,times)['valid'])

    def test_static_raised_hands_and_static_together_pose_do_not_fake_two_arm_signs(self):
        for pose in (sign_pose('emergency',0),sign_pose('complete',1)):
            r=CraneRecognizer();feed(r,frame('neutral'))
            states=feed(r,pose,start=.5,seconds=1.5)
            self.assertFalse(any(s['candidate_event'] for s in states))

    def test_continuous_smaller_gesture_does_not_rearm_between_repetitions(self):
        for kind in ('left','right','up','down','emergency','complete'):
            states=recognize(kind,seconds=6,natural_other=kind not in ('emergency','complete'))
            self.assertEqual(sum(s['candidate_event'] for s in states),1,kind)


if __name__=='__main__':
    unittest.main()
