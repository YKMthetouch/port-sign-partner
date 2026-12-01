"""Offline semantic check on phase-normalized robot FK, never human accuracy.

The trained output is slowed for robot playback. This check restores the
original source timeline so that geometry/order changes can be separated from
the deliberately slower playback. The camera rule itself is unchanged.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import mujoco
from render_arm_comparison import load_run, digest, build_recorded_model
from arms_model import named_indices

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'gesture_lab'),str(ROOT/'gesture_lab/tests')]
from crane_vision import CraneRecognizer, REFERENCE_INTENTS
from capture_pose_fixture import BODY_POINTS, load_preview, projected_pose


def phase_normalized_arrays(clip, stage, fps=100):
    if not np.isfinite(fps) or not 1 <= fps <= 1000:
        raise ValueError('Invalid normalized timeline rate')
    first,last=clip['first'],clip['last']
    if clip['meta']['derivation']:
        count=int(round(3*fps))+1
        phase=np.linspace(0,1,count)
        positions=clip['arrays']['source_phase'][first:last+1]
    else:
        positions=clip['source_indices'][first:last+1]
        count=max(2,int(round((positions[-1]-positions[0])/clip['source_fps']*fps))+1)
        phase=np.linspace(positions[0],positions[-1],count)
    q=clip['arrays'][stage][first:last+1]
    return np.stack([np.interp(phase,positions,q[:,j]) for j in range(14)],axis=1)


def run_audit(run):
    run,_,config,_,_,clips=load_run(run)
    model,meta,_=build_recorded_model(config['model'])
    data=mujoco.MjData(model);qids=named_indices(model)[1]
    names=set(BODY_POINTS.values())-{'head_mocap'}
    bids={name:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for name in names}
    if any(i<0 for i in bids.values()):raise ValueError('Missing body landmarks')
    def frame(q):
        data.qpos[qids]=q;mujoco.mj_forward(model,data)
        f={name:data.xpos[bid].tolist() for name,bid in bids.items()}
        # A synthetic, fixed torso nose proxy only passes geometry validity.
        # The provided-recording rules use shoulder/hip/wrist motion features.
        centre=(np.array(f['left_shoulder_roll_link'])+f['right_shoulder_roll_link'])/2
        f['head_mocap']=(centre+[0,0,.16]).tolist()
        return f
    records=[]
    for clip in clips:
        source=load_preview(ROOT/'motion_training/runs/capsules_20261128_v2'/clip['meta']['source_capture_id']/'body_preview.json')
        stages=[]
        for stage in ('raw','reference','commands','actual_q'):
            q=phase_normalized_arrays(clip,stage)
            frames=[frame(row) for row in q]
            conditions=[]
            for yaw in (0,-30,30):
                for speed in (.75,1.,1.25):
                    recognizer=CraneRecognizer();events=[]
                    neutral=projected_pose(source['frames'][0],yaw_degrees=yaw)
                    for i in range(24):recognizer.update(neutral,i/30)
                    for i in range(int((len(frames)-1)/100/speed*30)+1):
                        source_i=min(len(frames)-1,round(i/30*100*speed))
                        result=recognizer.update(projected_pose(frames[source_i],yaw_degrees=yaw),.8+i/30)
                        if result['candidate_event']:
                            events.append({'intent':result['candidate'],'reference_id':result['reference_id'],
                                           'normalized_time':i/30*speed,'sequence':result['event_sequence']})
                    expected=REFERENCE_INTENTS[clip['id']]
                    conditions.append({'yaw_degrees':yaw,'source_speed':speed,'events':events,
                        'expected_once':len(events)==1 and events[0]['reference_id']==clip['id'] and events[0]['intent']==expected})
            stages.append({'stage':stage,'conditions':conditions,'passed_conditions':sum(c['expected_once'] for c in conditions)})
        records.append({'reference_id':clip['id'],'expected_intent_hypothesis':REFERENCE_INTENTS[clip['id']],
            'rollout_sha256':clip['rollout_sha256'],'source_excerpt_frames':clip['meta'].get('source_excerpt_frames'),
            'stages':stages})
    return {'format':'g1_learned_semantic_projection_audit/v1','run':run.name,
        'scope':'Synthetic orthographic robot FK, normalized to original source timing. No human accuracy, hardware, standing, or physical success claim.',
        'time_normalized':True,'camera_classifier_modified':False,'labels_confirmed':False,
        'nose_proxy':'shoulder midpoint + 0.16m world Z; geometry gate only',
        'neutral_prefix':'0.8s projected original source first frame, to model the operator lowering arms',
        'dataset_sha256':config['dataset_sha256'],'checkpoint_sha256':digest(run/'policy_best.zip'),
        'model':config['model'],'audit_source_sha256':digest(__file__),'records':records}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=run_audit(a.run);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({r['reference_id']:{s['stage']:s['passed_conditions'] for s in r['stages']} for r in result['records']},indent=2))
