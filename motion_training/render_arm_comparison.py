"""Render hash-checked source/reference/PPO command/physics-tracking comparisons.

This only replays saved arrays for visualization. It never starts training,
re-simulates an episode, connects to a robot, or edits a source recording.
The four views share the fixed-torso model and matched original capture phase.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arms_model import ARM_NAMES, NEUTRAL, build_model, named_indices
from physics_model_reference import resolve_physics_model
from arms_dataset import CATALOG
from motion_contract import load_motion

ROOT = Path(__file__).resolve().parents[1]
SIZE = (1680, 960)
PANEL_W, MODEL_H = 400, 410
LEFT_COLOR, RIGHT_COLOR = '#d97732', '#2982bd'
STAGES = ('raw', 'reference', 'commands', 'actual_q')
TITLES = ('原本の腕軌道', '接触回避の参照', 'PPOの出力指令', '物理上の追従結果')
SUBTITLES = ('FK表示・物理合格を示さない', '修正後の目標姿勢', '制限処理後の desired q', '保存済みの actual q')
COLORS = ('#697d90', '#c78e31', '#8b70aa', '#258b7f')
NAMES = {'2611280003_1':'提供1 · 左移動候補', '2611280004_2':'提供2 · 右移動候補',
         '2611280005_3':'提供3 · 巻き上げ候補', '2611280006_4':'提供4 · 巻き下げ候補',
         '2611280008_6':'提供6 · 急停止候補', '2611280009_7':'提供7 · 作業完了候補',
         'derived_stop_from_2611280005_3_f486':'提供3の f486 から作った停止姿勢'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_saved_rollout(arrays, expected_frames):
    result = {}
    required = {'commands', 'actual_q', 'reference', 'source_phase'}
    optional = {'actual_dq', 'actual_ddq'}
    if not required.issubset(arrays) or set(arrays) - required - optional:
        raise ValueError('Unexpected saved rollout fields')
    for name in ('commands', 'actual_q', 'reference'):
        value = np.asarray(arrays[name], dtype=float)
        if value.shape != (expected_frames, 14) or not np.isfinite(value).all():
            raise ValueError('Rollout frames, joints, or finite values mismatch')
        result[name] = value
    phase = np.asarray(arrays['source_phase'], dtype=float)
    if (phase.shape != (expected_frames,) or not np.isfinite(phase).all()
            or np.any(phase < 0) or np.any(phase > 1) or np.any(np.diff(phase) < -1e-8)):
        raise ValueError('Invalid or backward source phase')
    result['source_phase'] = phase
    for name in optional.intersection(arrays):
        value = np.asarray(arrays[name], dtype=float)
        if value.shape != (expected_frames, 14) or not np.isfinite(value).all():
            raise ValueError('Invalid saved physical velocity or acceleration')
        result[name] = value
    return result


def matched_source(raw_q, phase, derivation):
    """Source phase stays relative to the full recording, including crop runs."""
    raw_q = np.asarray(raw_q, dtype=float)
    if raw_q.ndim != 2 or raw_q.shape[1] != 29 or len(raw_q) < 2 or not np.isfinite(raw_q).all():
        raise ValueError('Expected finite original 29-joint arrays')
    if derivation:
        frame = derivation.get('source_frame')
        if type(frame) is not int or not 0 <= frame < len(raw_q):
            raise ValueError('Invalid derived source frame')
        q = raw_q[frame, 15:].copy()
        q[:7] = NEUTRAL[15:22]
        return np.repeat(q[None, :], len(phase), axis=0), np.full(len(phase), frame, dtype=float)
    indices = phase*(len(raw_q)-1)
    q = np.stack([np.interp(indices, np.arange(len(raw_q)), raw_q[:, j]) for j in range(15, 29)], axis=1)
    return q, indices


def frame_schedule(start, end, fps=15, speed=1., source_fps=50):
    if not (type(start) is int and type(end) is int and 0 <= start < end
            and 1 <= fps <= 30 and .1 <= speed <= 4 and source_fps == 50):
        raise ValueError('Invalid render timing')
    seconds = (end-start)/source_fps
    count = int(math.ceil(seconds/speed*fps))+1
    return np.minimum(end, start+np.rint(np.arange(count)*speed/fps*source_fps).astype(int))


def load_run(run, dataset=None):
    run = Path(run).resolve()
    config, evaluation = read_json(run/'config.json'), read_json(run/'evaluation.json')
    dataset_path = Path(dataset or config['dataset_path']).resolve()
    info = read_json(dataset_path/'dataset.json')
    if config['dataset_sha256'] != digest(dataset_path/'dataset.json'):
        raise ValueError('Training dataset manifest changed')
    if not config.get('physics_model') == config['model'].get('physics_model') == info.get('physics_model'):
        raise ValueError('Dataset and saved training physics model differ')
    if (evaluation.get('training_performed') is not True or evaluation.get('parameters_changed') is not True
            or evaluation.get('checkpoint_sha256') != digest(run/'policy_best.zip')):
        raise ValueError('Saved trained checkpoint cannot be verified')
    if info.get('fps') != 50 or info.get('profile') != 'g1_29_arms14' or info.get('joint_names') != list(ARM_NAMES):
        raise ValueError('Unsupported training profile')
    catalog = read_json(CATALOG)
    if info['source_catalog_sha256'] != digest(CATALOG):
        raise ValueError('Original catalog identity mismatch')
    original = {c['id']: c for c in catalog['clips']}
    saved_fidelity_path = run/'fidelity/fidelity.json'
    if not saved_fidelity_path.is_file():
        raise ValueError('Run arms_fidelity.py first to bind the saved physics rollouts')
    saved_fidelity = read_json(saved_fidelity_path)
    if (saved_fidelity.get('format') != 'g1_arms_source_fidelity/v1'
            or saved_fidelity.get('dataset_sha256') != config['dataset_sha256']):
        raise ValueError('Saved fidelity report belongs to another dataset')
    fidelity_by_id = {c['id']: c for c in saved_fidelity.get('clips', [])}
    clips = []
    for metadata in info['clips']:
        clip_id = metadata['id']
        if clip_id not in NAMES:
            raise ValueError('Unexpected reference id')
        item = original[metadata['source_capture_id']]
        source = (CATALOG.parent/item['candidate_reference']).resolve()
        if not source.is_relative_to(CATALOG.parent.resolve()) or digest(source) != metadata['source_reference_sha256']:
            raise ValueError('Original source reference identity mismatch')
        raw, _ = load_motion(source)
        rollout_path = run/'rollouts'/(clip_id+'.npz')
        if rollout_path.stat().st_size > 128*1024*1024:
            raise ValueError('Oversized rollout')
        expected_rollout_sha = fidelity_by_id.get(clip_id, {}).get('learned_rollout_sha256')
        if not expected_rollout_sha or digest(rollout_path) != expected_rollout_sha:
            raise ValueError('Saved physics rollout changed since fidelity check')
        with np.load(rollout_path, allow_pickle=False) as saved:
            arrays = validate_saved_rollout(saved, metadata['frames'])
        raw_q = np.asarray([f['joint_positions'] for f in raw['frames']])
        arrays['raw'], source_indices = matched_source(raw_q, arrays['source_phase'], metadata['derivation'])
        first = max(0, int(math.ceil(metadata['motion_start_seconds']*50)))
        last = min(int(math.floor(metadata['motion_end_seconds']*50)), metadata['frames']-1)
        if not 0 <= first < last < metadata['frames']:
            raise ValueError('No valid source-aligned motion interval')
        clips.append({'id':clip_id, 'meta':metadata, 'arrays':arrays, 'source_indices':source_indices,
                      'source_fps':raw['fps'], 'first':first, 'last':last,
                      'rollout_sha256':digest(rollout_path), 'source_reference_sha256':digest(source)})
    return run, dataset_path, config, evaluation, info, clips


def build_recorded_model(model_meta):
    """Resolve the exact hash-bound model, including its collision geometry."""
    if model_meta.get('fixed_chest') is not True or model_meta.get('ground_present') is not False:
        raise ValueError('Only fixed-chest, no-ground saved experiments are supported')
    spec = model_meta.get('physics_model')
    options = {'locked_pose': model_meta['locked_pose_sdk']}
    model, actual_meta, xml = (build_model(resolve_physics_model(spec, profile='g1_29_arms14'), **options)
                               if spec is not None else build_model(**options))
    for key in ('source_model_sha256', 'derived_model_sha256', 'fixed_chest', 'ground_present'):
        if actual_meta[key] != model_meta[key]:
            raise ValueError('Comparison model differs from saved training model')
    return model, actual_meta, xml


class ComparisonRenderer:
    def __init__(self, model_meta):
        self.model, actual_meta, _ = build_recorded_model(model_meta)
        self.qids = named_indices(self.model)[1]
        self.data = mujoco.MjData(self.model)
        self.model.vis.headlight.ambient[:] = [.5, .5, .5]
        self.model.vis.headlight.diffuse[:] = [.9, .9, .9]
        self.renderer = mujoco.Renderer(self.model, height=MODEL_H, width=PANEL_W)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0, 0, .85]
        self.camera.distance = 2.75
        self.camera.azimuth = 180
        self.camera.elevation = -6
        self.torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
        self.wrists = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, s+'_wrist_yaw_link') for s in ('left','right')]
        self.shoulders = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, s+'_shoulder_pitch_link') for s in ('left','right')]
        self.fonts = {}

    def font(self, size, bold=False):
        key = size, bold
        if key not in self.fonts:
            path = Path('C:/Windows/Fonts/meiryob.ttc' if bold else 'C:/Windows/Fonts/meiryo.ttc')
            if not path.is_file():
                raise ValueError('Japanese caption font unavailable')
            self.fonts[key] = ImageFont.truetype(str(path), size)
        return self.fonts[key]

    def pose(self, q):
        self.data.qpos[self.qids] = q
        mujoco.mj_forward(self.model, self.data)

    def wrists_series(self, q):
        positions = []
        for row in q:
            self.pose(row)
            origin = np.mean(self.data.xpos[self.shoulders], axis=0)
            rotation = self.data.xmat[self.torso].reshape(3,3)
            positions.append((self.data.xpos[self.wrists]-origin)@rotation)
        return np.asarray(positions)

    def prepare(self, clip):
        first,last = clip['first'],clip['last']
        clip['wrists'] = {name:self.wrists_series(clip['arrays'][name][first:last+1]) for name in STAGES}
        clip['metrics'] = {}
        raw = clip['wrists']['raw']
        for name in STAGES:
            q = clip['arrays'][name]
            velocity = (clip['arrays']['actual_dq'] if name == 'actual_q' and 'actual_dq' in clip['arrays']
                        else np.gradient(q, .02, axis=0))
            peak_speed = float(np.max(np.abs(velocity[first:last+1])))
            delta = np.linalg.norm(clip['wrists'][name]-raw, axis=2)
            clip['metrics'][name] = {'max_wrist_difference_m':float(np.max(delta)),
                'left_max_wrist_difference_m':float(np.max(delta[:,0])),
                'right_max_wrist_difference_m':float(np.max(delta[:,1])),
                'max_joint_speed_rad_s':peak_speed,
                'max_joint_difference_from_source_rad':float(np.max(np.abs(q[first:last+1]-clip['arrays']['raw'][first:last+1])))}

    def render(self, clip, frame, *, label, speed=1.):
        image = Image.new('RGB', SIZE, '#f4f7f8')
        d = ImageDraw.Draw(image)
        text = lambda xy,s,size=20,fill='#243c4a',bold=False:d.text(xy,s,font=self.font(size,bold),fill=fill)
        text((28,16),NAMES[clip['id']],30,bold=True)
        text((28,59),f'{label}  |  胴体・脚・腰は固定。歩行・姿勢保持ファームウェアは再現していません。',20)
        source_t = clip['source_indices'][frame]/clip['source_fps']
        time_text = f'原本 {source_t:5.2f}s / frame {clip["source_indices"][frame]:.0f}   ·   追従記録 {frame/50:5.2f}s'
        if clip['meta']['derivation']:
            time_text += '   ·   右腕を保持＋左腕を共通の中立姿勢にした派生データ'
        text((28,91),time_text,20)
        text((1310,91),f'再生速度 {speed:g}×',18)
        index = frame-clip['first']
        for column,name in enumerate(STAGES):
            x = 16+column*416
            d.rounded_rectangle((x,130,x+400,912),radius=12,fill='white',outline='#d9e2e6',width=2)
            d.rounded_rectangle((x,130,x+400,139),radius=4,fill=COLORS[column])
            title='派生元の保持姿勢' if name=='raw' and clip['meta']['derivation'] else TITLES[column]
            text((x+16,148),title,25,COLORS[column],True)
            text((x+16,184),SUBTITLES[column],17)
            self.pose(clip['arrays'][name][frame])
            self.renderer.update_scene(self.data,camera=self.camera)
            rendered = Image.fromarray(self.renderer.render())
            image.paste(rendered,(x,218))
            text((x+15,224),'G1の右',17,RIGHT_COLOR,True)
            text((x+307,224),'G1の左',17,LEFT_COLOR,True)
            text((x+15,637),'肩の中点を原点とした手首軌跡',17)
            # Front projection: +Y (robot left) is image right; +Z is up.
            cx,cy,scale = x+200,735,145
            d.line((x+22,cy,x+378,cy),fill='#d7e0e4')
            d.line((cx,667,cx,803),fill='#d7e0e4')
            for side,color in enumerate((LEFT_COLOR,RIGHT_COLOR)):
                for trail,shade,width in ((clip['wrists']['raw'][:index+1,side],'#c7d1d7',2),
                                          (clip['wrists'][name][:index+1,side],color,3)):
                    pts=[(cx+float(p[1])*scale,cy-float(p[2])*scale) for p in trail]
                    if len(pts)>1:d.line(pts,fill=shade,width=width)
                p=clip['wrists'][name][index,side];px,py=cx+p[1]*scale,cy-p[2]*scale
                d.ellipse((px-4,py-4,px+4,py+4),fill=color)
            m=clip['metrics'][name]
            delta=np.linalg.norm(clip['wrists'][name][index]-clip['wrists']['raw'][index],axis=1)
            text((x+15,808),f'原本との差  左 {delta[0]*100:4.1f} / 右 {delta[1]*100:4.1f} cm',17)
            text((x+15,837),f'区間最大差 {m["max_wrist_difference_m"]*100:.1f} cm',18,bold=True)
            text((x+15,867),f'区間最大角速度 {m["max_joint_speed_rad_s"]:.3f} rad/s',17)
        text((24,926),'灰色線＝原本。前面 Y–Z 投影のため奥行き X は省略。差は3D手首位置で計算。合図名は仮対応・実機未確認。',18)
        return image

    def close(self):
        self.renderer.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--dataset',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--clip',action='append')
    p.add_argument('--fps',type=int,default=15);p.add_argument('--speed',type=float,default=1.)
    p.add_argument('--label',default='学習済み比較 · 評価用')
    p.add_argument('--thumbnails-only',action='store_true')
    args=p.parse_args()
    run,dataset,config,evaluation,info,clips=load_run(args.run,args.dataset)
    selected=[c for c in clips if not args.clip or c['id'] in args.clip]
    if not selected or (args.clip and set(args.clip)!={c['id'] for c in selected}):raise ValueError('Unknown selected clip')
    args.output.mkdir(parents=True,exist_ok=True)
    renderer=ComparisonRenderer(config['model'])
    manifest={'format':'g1_arms_phase_comparison/v1','scope':'Saved array visualization, not new physics or hardware testing',
              'source_files_modified':False,'hardware_verified':False,'source_mapping_verified':False,
              'fixed_chest':True,'raw_capture_physics_validated':False,
              'training_run':run.name,'dataset_manifest_sha256':digest(dataset/'dataset.json'),
              'checkpoint_sha256':evaluation['checkpoint_sha256'],'evaluation_sha256':digest(run/'evaluation.json'),
              'renderer_sha256':digest(__file__),'camera':{'azimuth':180,'elevation':-6,'distance':2.75,'lookat':[0,0,.85]},
              'model':config['model'],'fps':args.fps,'playback_speed':args.speed,'panels':list(STAGES),'clips':[]}
    try:
        for clip in selected:
            renderer.prepare(clip)
            first,last=clip['first'],clip['last']
            raw=clip['arrays']['raw'][first:last+1]
            if clip['id'] in ('2611280008_6','2611280009_7'):
                poster=first+int(np.argmax(np.sum(clip['wrists']['raw'][:,:,2],axis=1)))
            else:poster=first+int(np.argmax(np.linalg.norm(raw-NEUTRAL[15:],axis=1)))
            png=args.output/(clip['id']+'_comparison.png')
            renderer.render(clip,poster,label=args.label,speed=args.speed).save(png)
            record={'reference_id':clip['id'],'source_reference_sha256':clip['source_reference_sha256'],
                    'rollout_sha256':clip['rollout_sha256'],'source_archive_sha256':clip['meta']['source_archive_sha256'],
                    'source_excerpt_frames':clip['meta'].get('source_excerpt_frames'),
                    'derivation':clip['meta']['derivation'],'first_rollout_frame':first,'last_rollout_frame':last,
                    'metrics':clip['metrics'],'thumbnail':png.name,'thumbnail_sha256':digest(png)}
            if not args.thumbnails_only:
                mp4=args.output/(clip['id']+'_comparison.mp4')
                schedule=frame_schedule(first,last,args.fps,args.speed)
                with imageio.get_writer(mp4,fps=args.fps,codec='libx264',quality=8,macro_block_size=16,
                                        ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart']) as writer:
                    for frame in schedule:
                        writer.append_data(np.asarray(renderer.render(clip,int(frame),label=args.label,speed=args.speed)))
                record.update(video=mp4.name,video_sha256=digest(mp4),video_frames=len(schedule),
                              video_duration_seconds=len(schedule)/args.fps)
            manifest['clips'].append(record)
            print(json.dumps({'clip':clip['id'],'thumbnail':str(png),'video':record.get('video')}),flush=True)
            (args.output/'comparison_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    finally:renderer.close()


if __name__=='__main__':main()
