"""Render saved free-base qpos without a new physics test or robot I/O."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from arms_model import build_model,named_indices
from arms_evaluation import digest
from physics_model_reference import resolve_physics_model
from motion_contract import JOINT_NAMES


def analyze_and_render(run,output,*,config=None,render=True,speed=2.,fps=12,selected_ids=None,model_label="hand_v4 (not rev1)"):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=json.loads((run/'standing_sensitivity.json').read_text(encoding='utf8'))
    path=resolve_physics_model(report['physics_model'],profile='g1_29_arms14')
    model,_,_=build_model(path,fixed_chest=False,ground=True);data=mujoco.MjData(model)
    _,_,vids,_=named_indices(model,JOINT_NAMES)
    pelvis=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    renderer=None;records=[]
    if render:
        model.vis.global_.offwidth=1440;model.vis.global_.offheight=960
        renderer=mujoco.Renderer(model,width=592,height=560)
        camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.8];camera.distance=3.;camera.elevation=-7
        font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
        small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    try:
      for episode in report['episodes']:
        if episode['domain']['name']!='nominal' or episode['reference_id']=='neutral_60s':continue
        if config and episode['config']['name']!=config:continue
        if selected_ids is not None and episode['reference_id'] not in selected_ids:continue
        npz=run/episode['trajectory_path']
        if digest(npz)!=episode['trajectory_sha256']:raise ValueError('Saved trajectory hash mismatch')
        with np.load(npz,allow_pickle=False) as a:qpos=a['qpos'].copy();qvel=a['qvel'].copy()
        maxgyro=0.;maxtilt=0.;maxrollpitch=0.;maxleg=0.;maxwaist=0.;violations=0
        motion_metrics={'max_gyro_axis_rad_s':0.,'max_roll_or_pitch_rad':0.,'max_leg_joint_speed_rad_s':0.,'samples_exceeding_thresholds':0}
        for frame,(q,v) in enumerate(zip(qpos,qvel)):
            data.qpos[:]=q;data.qvel[:]=v;mujoco.mj_forward(model,data)
            velocity=np.zeros(6);mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,pelvis,velocity,1)
            rotation=data.xmat[pelvis].reshape(3,3)
            gyro=float(np.max(abs(velocity[:3])));tilt=float(np.arccos(np.clip(rotation[2,2],-1,1)))
            rollpitch=max(abs(float(np.arctan2(rotation[2,1],rotation[2,2]))),abs(float(np.arcsin(np.clip(-rotation[2,0],-1,1)))))
            leg=float(np.max(abs(v[vids[:12]])));waist=float(np.max(abs(v[vids[12:15]])))
            maxgyro=max(maxgyro,gyro);maxtilt=max(maxtilt,tilt);maxrollpitch=max(maxrollpitch,rollpitch);maxleg=max(maxleg,leg);maxwaist=max(maxwaist,waist)
            violations+=int(gyro>.3 or rollpitch>.2 or leg>.2)
            if 100<=frame<len(qpos)-250:
                motion_metrics['max_gyro_axis_rad_s']=max(motion_metrics['max_gyro_axis_rad_s'],gyro)
                motion_metrics['max_roll_or_pitch_rad']=max(motion_metrics['max_roll_or_pitch_rad'],rollpitch)
                motion_metrics['max_leg_joint_speed_rad_s']=max(motion_metrics['max_leg_joint_speed_rad_s'],leg)
                motion_metrics['samples_exceeding_thresholds']+=int(gyro>.3 or rollpitch>.2 or leg>.2)
        row={'reference_id':episode['reference_id'],'config':episode['config'],'trajectory_sha256':digest(npz),
             'source_rollout_sha256':episode['source_rollout_sha256'],'source_targets_sha256':episode['source_targets_sha256'],
             'learned_arm_targets_unchanged':True,'control_rate_samples':len(qpos),
             'maximum_pelvis_angular_axis_speed_rad_s':maxgyro,'maximum_pelvis_tilt_rad':maxtilt,
             'maximum_pelvis_roll_or_pitch_rad':maxrollpitch,
             'maximum_leg_joint_speed_rad_s':maxleg,'maximum_waist_joint_speed_rad_s':maxwaist,
             'samples_exceeding_current_live_guard':violations,
             'live_guard_comparison_passed':violations==0,'live_guards_changed':False,
             'comparison_thresholds':{'tilt_rad':.2,'gyro_axis_rad_s':.3,'leg_joint_speed_rad_s':.2},
             'motion_interval_excluding_2s_start_5s_end':motion_metrics,
             'sampling_note':'Guards compared at saved 50Hz control states; physics replay contact/tilt separately checks every 2ms substep.'}
        if render:
            video=output/(episode['reference_id']+'_free_base.mp4')
            indices=np.unique(np.linspace(0,len(qpos)-1,int(np.ceil(len(qpos)/50/speed*fps))+1).astype(int))
            with imageio.get_writer(video,fps=fps,codec='libx264',quality=7,macro_block_size=16,ffmpeg_params=['-movflags','+faststart']) as writer:
              for n,index in enumerate(indices):
                data.qpos[:]=qpos[index];data.qvel[:]=qvel[index];mujoco.mj_forward(model,data)
                canvas=Image.new('RGB',(1216,736),'#eef3f5');draw=ImageDraw.Draw(canvas)
                draw.text((18,10),'Free-base physics | '+episode['reference_id'],font=font,fill='#15364a')
                draw.text((18,42),f'Model {model_label}; surrogate balance; unchanged arms; NOT installed firmware',font=small,fill='#9b3422')
                draw.text((18,67),f'Sim time {index/50:.2f}/{len(qpos)/50:.2f}s | playback {speed:g}x | fixed world camera',font=small,fill='#15364a')
                for x,az,label in ((8,180,'Front (screen left = robot right)'),(616,90,'Side')):
                    camera.azimuth=az;renderer.update_scene(data,camera=camera)
                    canvas.paste(Image.fromarray(renderer.render()),(x,98))
                    draw.text((x+10,105),label,font=small,fill='white')
                draw.text((18,670),f'Max tilt {episode["maximum_tilt_deg"]:.1f}deg | base XY {episode["maximum_base_xy_m"]*100:.1f}cm | self contact {episode["maximum_self_penetration_m"]*1000:.3f}mm',font=small,fill='#15364a')
                draw.text((18,701),'Saved dynamics only. Settling and motion guard checks are separate; no robot deployment claim.',font=small,fill='#9b3422')
                writer.append_data(np.asarray(canvas))
                if n==len(indices)//2:canvas.save(output/(episode['reference_id']+'_free_base.png'))
            # Decode all frames so missing or broken video cannot be presented.
            decoded=sum(1 for _ in imageio.get_reader(video))
            if decoded!=len(indices):raise ValueError('Video decode frame count mismatch')
            row.update(video=video.name,video_sha256=digest(video),decoded_frames=decoded,playback_speed=speed)
        records.append(row);print(json.dumps(row),flush=True)
    finally:
        if renderer:renderer.close()
    result={'format':'g1_standing_surrogate_visual_review/v1','source_report_sha256':digest(run/'standing_sensitivity.json'),
        'physics_model':report['physics_model'],'records':records,'robot_commands_sent':False,'hardware_verified':False,
        'all_motion_targets_unchanged':True,'live_guard_override_permitted':False,'renderer_sha256':digest(Path(__file__))}
    (output/'visual_review.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config');p.add_argument('--no-video',action='store_true');a=p.parse_args()
    analyze_and_render(a.run,a.output,config=a.config,render=not a.no_video)
