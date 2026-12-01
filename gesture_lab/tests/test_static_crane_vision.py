"""Static front-view camera poses; no camera, audio or robot transport."""
from copy import deepcopy
from types import SimpleNamespace
import math
import unittest

from static_crane_vision import StaticCraneRecognizer, STATIC_PROFILE_ID
from crane_vision import REFERENCE_IDS, _normalize


def pose(kind='neutral', *, aspect=.75):
    xy = {11:(-.44,0),12:(.44,0),23:(-.40,1.12),24:(.40,1.12),
          13:(-.50,.45),14:(.50,.45),15:(-.52,.90),16:(.52,.90)}
    if kind in ('right','up','old_down'):
        xy.update({13:(-.95,.65),15:(-.42,1.)})
        if kind == 'right': xy.update({14:(.95,.05),16:(1.70,.0)})
        if kind == 'up': xy.update({14:(.55,-.50),16:(.50,-1.25)})
        if kind == 'old_down': xy.update({14:(.55,.75),16:(.50,1.65)})
    elif kind == 'down':
        xy.update({13:(-.78,.50),14:(.78,.50),15:(-1.15,1.),16:(1.15,1.)})
    elif kind == 'left':
        xy.update({14:(.95,.65),16:(.42,1.),13:(-.95,.05),15:(-1.70,0)})
    elif kind == 'raised':
        xy.update({13:(-.65,-.60),14:(.65,-.60),15:(-.65,-1.5),16:(.65,-1.5)})
    elif kind == 'circle':
        xy.update({13:(-.80,-.40),14:(.80,-.40),15:(-.18,-1.),16:(.18,-1.)})
    elif kind == 'horizontal_without_waist':
        xy.update({14:(.95,.05),16:(1.70,0)})
    elif kind == 'hands_close_without_circle':
        xy.update({13:(-.30,-.50),14:(.30,-.50),15:(-.18,-1.),16:(.18,-1.)})
    points=[SimpleNamespace(x=.5,y=.5,z=0.,visibility=.98,presence=.98) for _ in range(33)]
    for i,(x,y) in xy.items():
        points[i].x=.5-.20*x
        points[i].y=(.38+.20*y)/aspect
    return points


def feed(recognizer,kind,start=0.,seconds=.4,*,aspect=.75):
    samples=[]
    for i in range(round(seconds*30)+1):
        samples.append(recognizer.update(pose(kind,aspect=aspect),start+i/30,image_aspect=aspect))
    return samples


class StaticCranePoseTests(unittest.TestCase):
    def test_natural_neutral_then_six_static_poses_emit_bound_intents_once(self):
        expected={'right':'MOVE_RIGHT','left':'MOVE_LEFT','up':'HOIST_UP','down':'HOIST_DOWN',
                  'raised':'EMERGENCY_STOP','circle':'WORK_COMPLETE'}
        for kind,intent in expected.items():
            with self.subTest(pose=kind):
                recognizer=StaticCraneRecognizer()
                self.assertTrue(feed(recognizer,'neutral')[-1]['armed'])
                states=feed(recognizer,kind,.5,2.)
                events=[s for s in states if s['candidate_event']]
                self.assertEqual([e['candidate'] for e in events],[intent])
                self.assertEqual(events[0]['reference_id'],recognizer._reference_for_intent[intent])
                self.assertEqual(events[0]['recognition_profile'],STATIC_PROFILE_ID)
                self.assertFalse(events[0]['execution_allowed'])
                self.assertIsNone(events[0]['robot_action'])
                self.assertFalse(states[-1]['armed'])

    def test_no_movement_or_repetition_required_for_directional_poses(self):
        for kind in ('right','left','up','down','circle'):
            r=StaticCraneRecognizer();feed(r,'neutral')
            states=feed(r,kind,.5,.5)
            events=[i/30 for i,s in enumerate(states) if s['candidate_event']]
            self.assertEqual(len(events),1,kind)
            self.assertGreaterEqual(events[0],.20)
            self.assertLessEqual(events[0],.30)

    def test_down_outward_accepts_fifteen_to_fifty_five_degrees_and_unequal_opening(self):
        for angles in ((15,15),(20,20),(30,30),(45,45),(20,45),(45,20),(55,55)):
            r=StaticCraneRecognizer();feed(r,'neutral')
            p=pose('down')
            for angle, e, w, sign in ((angles[0],13,15,-1),(angles[1],14,16,1)):
                outward=.90*math.tan(math.radians(angle))
                p[e].x=.5-.20*sign*(.44+outward*.5)
                p[e].y=(.38+.20*.45)/.75
                p[w].x=.5-.20*sign*(.44+outward)
                p[w].y=(.38+.20*.90)/.75
            events=[]
            for i in range(61):
                result=r.update(deepcopy(p),.5+i/30,image_aspect=.75)
                if result['candidate_event']:events.append(result)
            self.assertEqual([e['candidate'] for e in events],['HOIST_DOWN'],angles)
            self.assertEqual(events[0]['reference_id'],'2611280006_4')
            self.assertEqual(events[0]['evidence']['feature'],'both_arms_down_outward')

    def test_relaxed_bent_arm_waist_and_overhead_positions_emit(self):
        variants = [
            ('right',{13:(-.90,.65),15:(-.80,.70),14:(.85,.10),16:(1.05,.50)},'MOVE_RIGHT'),
            ('up',{13:(-.90,.65),15:(-.80,.70),14:(.80,-.30),16:(1.19,-.80)},'HOIST_UP'),
            ('circle',{13:(-.62,-.20),14:(.62,-.20),15:(-.40,-.60),16:(.40,-.60)},'WORK_COMPLETE'),
            ('raised',{13:(-.50,-.30),14:(.50,-.30),15:(-.50,-.50),16:(.50,-.50)},'EMERGENCY_STOP'),
        ]
        for kind,xy,intent in variants:
            r=StaticCraneRecognizer();p=pose(kind)
            for i,(x,y) in xy.items():p[i].x=.5-.20*x;p[i].y=(.38+.20*y)/.75
            states=[r.update(deepcopy(p),i/30,image_aspect=.75) for i in range(31)]
            self.assertEqual([s['candidate'] for s in states if s['candidate_event']],[intent])

    def test_static_confidence_relaxation_does_not_change_other_profiles_or_accept_missing(self):
        p=pose('right')
        for point in p:point.visibility=.45;point.presence=.45
        self.assertIsNone(_normalize(p,0,require_nose=False,image_aspect=.75,image_plane=True))
        r=StaticCraneRecognizer()
        states=[r.update(deepcopy(p),i/30,image_aspect=.75) for i in range(16)]
        self.assertEqual([s['candidate'] for s in states if s['candidate_event']],['MOVE_RIGHT'])
        for value in (.39,float('nan'),1.1):
            r=StaticCraneRecognizer();bad=deepcopy(p);bad[15].visibility=value
            self.assertFalse(any(r.update(bad,i/30,image_aspect=.75)['candidate_event'] for i in range(16)))

    def test_neutral_narrow_opening_one_arm_and_old_down_do_not_mean_hoist_down(self):
        variants=[pose('neutral'),pose('old_down')]
        narrow=pose('down')
        for w,sign in ((15,-1),(16,1)):
            narrow[w].x=.5-.20*sign*(.44+.90*math.tan(math.radians(10)))
            narrow[w].y=(.38+.20*.90)/.75
        variants.append(narrow)
        one_arm=pose('down')
        for i in (13,15):one_arm[i]=pose('neutral')[i]
        variants.append(one_arm)
        for p in variants:
            r=StaticCraneRecognizer();feed(r,'neutral')
            states=[r.update(deepcopy(p),.5+i/30,image_aspect=.75) for i in range(31)]
            self.assertFalse(any(s['candidate']=='HOIST_DOWN' for s in states))
            self.assertFalse(any(s['candidate_event'] for s in states))

    def test_down_pose_requires_neutral_again_before_a_second_event(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        self.assertEqual(sum(s['candidate_event'] for s in feed(r,'down',.5,1.)),1)
        feed(r,'neutral',1.6,.4)
        self.assertEqual(sum(s['candidate_event'] for s in feed(r,'down',2.1,.5)),1)

    def test_wrong_or_missing_waist_anchor_is_not_a_direction(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        states=feed(r,'horizontal_without_waist',.5,1.)
        self.assertFalse(any(s['candidate_event'] for s in states))
        self.assertFalse(any(s['candidate'] for s in states))

    def test_overhead_circle_is_distinct_from_raised_hands_and_close_parallel_arms(self):
        for kind,expected in [('circle','WORK_COMPLETE'),('raised','EMERGENCY_STOP'),('hands_close_without_circle',None)]:
            r=StaticCraneRecognizer();feed(r,'neutral')
            events=[s['candidate'] for s in feed(r,kind,.5,1.2) if s['candidate_event']]
            self.assertEqual(events,[expected] if expected else [])

    def test_brief_raised_transition_into_circle_does_not_emit_emergency_first(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        events=[]
        for state in feed(r,'raised',.5,.2)+feed(r,'circle',.75,.8):
            if state['candidate_event']:events.append(state['candidate'])
        self.assertEqual(events,['WORK_COMPLETE'])

    def test_parallel_vertical_arms_do_not_require_a_wide_y_shape(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        p=pose('raised')
        p[15].x=.5+.20*.44
        p[16].x=.5-.20*.44
        events=[]
        for i in range(36):
            result=r.update(deepcopy(p),.5+i/30,image_aspect=.75)
            if result['candidate_event']:events.append(result['candidate'])
        self.assertEqual(events,['EMERGENCY_STOP'])

    def test_first_static_pose_emits_once_without_neutral(self):
        r=StaticCraneRecognizer()
        states=feed(r,'right',0,1.2)
        self.assertTrue(any(s['candidate']=='MOVE_RIGHT' for s in states))
        self.assertFalse(states[0]['needs_neutral'])
        self.assertEqual(sum(s['candidate_event'] for s in states),1)
        self.assertTrue(states[-1]['needs_neutral'])

    def test_tracking_gap_does_not_repeat_held_sign_but_allows_a_distinct_sign(self):
        r=StaticCraneRecognizer()
        self.assertEqual(sum(s['candidate_event'] for s in feed(r,'right',0,.5)),1)
        gap=r.update(pose('right'),1.,image_aspect=.75)
        self.assertFalse(gap['event_valid'])
        self.assertFalse(any(s['candidate_event'] for s in feed(r,'right',1.1,.5)))
        states=feed(r,'left',1.7,.5)
        self.assertFalse(states[0]['needs_neutral'])
        self.assertEqual([s['candidate'] for s in states if s['candidate_event']],['MOVE_LEFT'])

    def test_invalid_and_multiple_people_never_emit_even_for_first_sign(self):
        for kind in ('missing','people'):
            r=StaticCraneRecognizer()
            states=[r.update(None if kind=='missing' else pose('right'),i*.1,
                            people=2 if kind=='people' else 1,image_aspect=.75) for i in range(12)]
            self.assertFalse(any(s['candidate_event'] or s['event_valid'] for s in states))

    def test_neutral_rearms_one_new_event_and_invalid_frame_revokes_it(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        first=next(s for s in feed(r,'right',.5,.5) if s['candidate_event'])
        self.assertEqual(first['event_sequence'],1)
        lost=r.update(None,1.03,image_aspect=.75)
        self.assertFalse(lost['event_valid']);self.assertFalse(lost['armed'])
        self.assertFalse(any(s['candidate_event'] for s in feed(r,'right',1.07,.5)))
        feed(r,'neutral',1.6,.4)
        second=next(s for s in feed(r,'right',2.1,.5) if s['candidate_event'])
        self.assertEqual(second['event_sequence'],2)
        self.assertTrue(second['repeated_candidate'])

    def test_hidden_or_clipped_body_and_multiple_people_cannot_emit(self):
        for fault in ('clipped','missing','visibility','people'):
            r=StaticCraneRecognizer();feed(r,'neutral')
            p=pose('right')
            if fault=='clipped':p[16].x=1.2
            elif fault=='missing':p[15]=None
            elif fault=='visibility':p[23].visibility=.1
            result=r.update(p,.5,image_aspect=.75,people=2 if fault=='people' else 1)
            self.assertTrue(result['dropped']);self.assertFalse(result['event_valid'])
            self.assertEqual(result['armed'],fault!='people')

    def test_brief_occlusion_preserves_readiness_but_requires_new_candidate_hold(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        feed(r,'right',.5,.1)
        lost=r.update(None,.75,image_aspect=.75)
        self.assertTrue(lost['armed']);self.assertFalse(lost['event_valid'])
        self.assertIsNone(lost['latest_event']);self.assertIsNone(lost['candidate'])
        self.assertEqual(lost['evidence']['samples'],0)
        states=[r.update(pose('right'),.8+i*.1,image_aspect=.75) for i in range(5)]
        self.assertEqual(sum(s['candidate_event'] for s in states),1)
        self.assertFalse(any(s['candidate_event'] for s in states[:2]))
        r.update(None,1.25,image_aspect=.75)
        self.assertFalse(any(s['candidate_event'] for s in feed(r,'right',1.3,.5)))

    def test_prolonged_occlusion_real_frame_gap_and_subject_change_disarm(self):
        r=StaticCraneRecognizer();feed(r,'neutral')
        for i in range(10):result=r.update(None,.5+i*.1,image_aspect=.75)
        self.assertFalse(result['armed'])
        self.assertEqual(sum(s['candidate_event'] for s in feed(r,'right',1.5,.5)),1)
        r=StaticCraneRecognizer();feed(r,'neutral')
        r.update(None,.5,image_aspect=.75)
        self.assertFalse(r.update(pose('right'),.9,image_aspect=.75)['armed'])
        r=StaticCraneRecognizer();feed(r,'neutral')
        r.update(None,.5,image_aspect=.75)
        shifted=pose('right')
        for p in shifted:p.x+=.15
        result=r.update(shifted,.6,image_aspect=.75)
        self.assertFalse(result['armed'])
        self.assertIn('subject_or_geometry_discontinuity',result['reasons'])

    def test_square_and_landscape_use_same_pose_semantics_without_image_depth(self):
        for aspect in (1.,.75,.5625):
            r=StaticCraneRecognizer()
            # Fit the standing body into a widescreen image without changing proportions.
            def adjusted(kind):
                p=pose(kind,aspect=1.)
                for point in p:
                    point.x=.5+(point.x-.5)*.65
                    point.y=(.20+(point.y-.38)*.65)/aspect
                    point.z=2.0 if point.x>.5 else -1.7
                return p
            for i in range(13):r.update(adjusted('neutral'),i/30,image_aspect=aspect)
            states=[r.update(adjusted('right'),.5+i/30,image_aspect=aspect) for i in range(20)]
            self.assertEqual([s['candidate'] for s in states if s['candidate_event']],['MOVE_RIGHT'])

    def test_stop_assignment_is_explicit_and_uses_corresponding_reference(self):
        r=StaticCraneRecognizer(both_arms_up_intent='STOP');feed(r,'neutral')
        event=next(s for s in feed(r,'raised',.5,1.) if s['candidate_event'])
        self.assertEqual(event['candidate'],'STOP')
        self.assertEqual(event['reference_id'],REFERENCE_IDS['derived_stop'])

    def test_event_retention_expires_and_time_or_subject_errors_revoke_readiness(self):
        for fault in ('repeat_time','gap','invalid_time','people'):
            r=StaticCraneRecognizer();feed(r,'neutral')
            states=feed(r,'right',.5,.6)
            self.assertTrue(states[-1]['event_valid'])
            if fault=='repeat_time':result=r.update(pose('right'),1.1,image_aspect=.75)
            elif fault=='gap':result=r.update(pose('right'),2.,image_aspect=.75)
            elif fault=='invalid_time':result=r.update(pose('right'),float('nan'),image_aspect=.75)
            else:result=r.update(pose('right'),1.2,people=2,image_aspect=.75)
            self.assertFalse(result['event_valid'],fault)
            self.assertFalse(result['armed'],fault)
        r=StaticCraneRecognizer();feed(r,'neutral')
        states=feed(r,'right',.5,1.5)
        self.assertFalse(states[-1]['event_valid'])

    def test_invalid_configuration_is_not_silently_accepted(self):
        for options in ({'reference_intents':[]},{'reference_intents':{}},
                        {'both_arms_up_intent':'WORK_COMPLETE'},{'labels_confirmed':'yes'},
                        {'max_gap_seconds':True}):
            with self.assertRaises(ValueError):StaticCraneRecognizer(**options)


if __name__=='__main__':
    unittest.main()
