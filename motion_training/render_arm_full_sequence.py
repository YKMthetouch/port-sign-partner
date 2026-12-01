"""Render saved physics replay, including neutral approach and return, at 1x.

This is a visualization of saved actual_q. It neither reruns physics nor
communicates with hardware. The base, waist and legs remain fixed as in training.
"""
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import mujoco
from arms_model import named_indices
from render_arm_comparison import load_run,frame_schedule,digest,NAMES,build_recorded_model

DEFAULT_CLIPS=('2611280005_3','derived_stop_from_2611280005_3_f486')
SIZE=(1680,960)


def phase_label(frame, clip):
    if type(frame) is not int or not 0<=frame<clip['meta']['frames']:
        raise ValueError('Invalid frame')
    if frame<clip['first']:return '中立姿勢から合図へ接続'
    if frame>clip['last']:return '中立姿勢へ復帰'
    return '合図の区間'


def selected_clips(clips, requested):
    ids=list(requested or DEFAULT_CLIPS)
    if len(set(ids))!=len(ids):raise ValueError('Duplicate clip')
    by_id={c['id']:c for c in clips}
    if not ids or any(i not in by_id for i in ids):raise ValueError('Unknown clip')
    return [by_id[i] for i in ids]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clip',action='append');p.add_argument('--fps',type=int,default=15)
    a=p.parse_args()
    run,dataset,config,evaluation,_,clips=load_run(a.run)
    clips=selected_clips(clips,a.clip)
    model,meta,_=build_recorded_model(config['model'])
    data=mujoco.MjData(model);qids=named_indices(model)[1]
    model.vis.global_.offwidth=1680;model.vis.global_.offheight=960
    model.vis.headlight.ambient[:]=[.5,.5,.5];model.vis.headlight.diffuse[:]=[.9,.9,.9]
    renderer=mujoco.Renderer(model,height=680,width=760)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.85];camera.distance=2.65;camera.elevation=-6
    fonts={n:ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc',n) for n in (20,24,28,32)}
    a.output.mkdir(parents=True,exist_ok=True);path=a.output/'full_sequence_hoist_stop.mp4'
    manifest={'format':'g1_arms_full_replay_visualization/v1','scope':'Saved actual_q visualization; no new physics or hardware test',
        'run':run.name,'dataset_sha256':digest(dataset/'dataset.json'),'checkpoint_sha256':evaluation['checkpoint_sha256'],
        'renderer_sha256':digest(__file__),'model':config['model'],'source_files_modified':False,'fixed_chest':True,'hardware_verified':False,
        'balance_firmware_simulated':False,'playback_speed_relative_to_saved_rollout':1.0,'fps':a.fps,'clips':[]}
    total_frames=0
    try:
        with imageio.get_writer(path,fps=a.fps,codec='libx264',quality=8,macro_block_size=16,
                               ffmpeg_params=['-movflags','+faststart']) as writer:
            for clip in clips:
                n=clip['meta']['frames'];schedule=frame_schedule(0,n-1,a.fps,1.)
                start_video_frame=total_frames
                for f in schedule:
                    f=int(f);image=Image.new('RGB',SIZE,'#f4f7f8');d=ImageDraw.Draw(image)
                    def text(x,y,s,size=24,fill='#243c4a'):d.text((x,y),s,font=fonts[size],fill=fill)
                    text(28,12,NAMES[clip['id']]+'　全体再生',32)
                    text(28,58,'保存した物理追従 actual_q。胴体・腰・脚は固定。実機と自立姿勢は未検証。',24)
                    text(28,100,f'{phase_label(f,clip)}　　記録時刻 {f/50:.2f} / {(n-1)/50:.2f} 秒　　再生 1×',24)
                    data.qpos[qids]=clip['arrays']['actual_q'][f];mujoco.mj_forward(model,data)
                    for left,azimuth,label in [(35,180,'正面　画面左が G1 の右'),(885,90,'側面')]:
                        camera.azimuth=azimuth;renderer.update_scene(data,camera=camera)
                        image.paste(Image.fromarray(renderer.render()),(left,155))
                        text(left+16,168,label,24,'#ffffff')
                    text(28,858,'開始時と終了時の接続も省略していません。現場の休止姿勢からの経路は別に検査します。',24)
                    text(28,908,'出典 '+run.name+' / '+clip['id'],20)
                    writer.append_data(np.asarray(image));total_frames+=1
                    if f==int(schedule[len(schedule)//2]):
                        image.save(a.output/(clip['id']+'_full_sequence.png'))
                manifest['clips'].append({'reference_id':clip['id'],'rollout_sha256':clip['rollout_sha256'],
                    'first_rollout_frame':0,'last_rollout_frame':n-1,'source_rollout_seconds':(n-1)/50,
                    'start_video_frame':start_video_frame,'video_frames':len(schedule),
                    'video_seconds':len(schedule)/a.fps,'motion_first_frame':clip['first'],'motion_last_frame':clip['last']})
                print(json.dumps({'clip':clip['id'],'frames':len(schedule)}),flush=True)
    finally:renderer.close()
    manifest.update(video=path.name,video_sha256=digest(path),video_frames=total_frames,video_seconds=total_frames/a.fps)
    (a.output/'full_sequence_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':main()
