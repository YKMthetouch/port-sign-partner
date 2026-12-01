"""Train and evaluate a real, simulation-only residual PPO controller.

The pelvis is fixed in space. Gravity and motor torques are simulated by
MuJoCo. This experiment neither trains standing balance nor drives a robot.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import mujoco
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from tracking_dataset import prepare_dataset, load_dataset
from tracking_env import G1TrackingEnv

ROOT=Path(__file__).resolve().parents[1]
STATUS_PATH=ROOT/'motion_training/runs/active_training_status.json'
LIMITATIONS=[
    '骨盤を空間に固定した腰・腕17関節の追従学習です。脚は初期姿勢を保持し、歩行・立位バランスは未学習です。',
    '関節順・単位はGMR互換形式という仮定です。収録ツールと正式な合図名は未確認です。',
    '評価は同じ6記録を使い、初期誤差と外乱の乱数を分けています。未知の動作への汎化試験ではありません。',
    '更新回数は実行したPPO最適化エポック数です。実機への送信・使用許可を意味しません。',
    '床・クレーン・周囲の人はこの学習モデルに含まれません。学習済み関節制御は現在の高レベルAPI経路に未接続です。'
]

def utcnow():return datetime.now(timezone.utc).isoformat()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def parameters_digest(model):
    raw=b''.join(p.detach().cpu().numpy().tobytes() for p in model.policy.parameters())
    return hashlib.sha256(raw).hexdigest()

def checkpoint_score(report):
    """A short failed rollout must not beat a completed trajectory on RMSE."""
    completed=bool(report['all_clips_completed'] and all(
        item['completed'] and item['numerical_warnings']==0 for item in report['episodes']))
    return (0 if completed else 1,report['position_rmse_rad'])

def evaluate(model,model_path,dataset_dir,*,full=False,seed=72001):
    dataset,_=load_dataset(dataset_dir)
    env=G1TrackingEnv(model_path,dataset_dir,horizon=20000 if full else 400,training=False)
    records=[]
    try:
        for index,clip in enumerate(dataset['clips']):
            start=0 if full else max(0,(clip['frames']-401)//2)
            obs,_=env.reset(seed=seed+index,options={'clip_index':index,'start_frame':start})
            square_error=[];rewards=[];peak_error=peak_speed=peak_motor=0.;warnings=0
            terminated=truncated=False
            while not (terminated or truncated):
                action=np.zeros(17,dtype=np.float32) if model is None else model.predict(obs,deterministic=True)[0]
                obs,reward,terminated,truncated,info=env.step(action)
                square_error.append(info['position_rmse_rad']**2);rewards.append(reward)
                peak_error=max(peak_error,info['peak_abs_error_rad'])
                peak_speed=max(peak_speed,info['peak_joint_speed_rad_s'])
                peak_motor=max(peak_motor,info['peak_motor_fraction']);warnings=max(warnings,info['numerical_warnings'])
            records.append({'id':clip['id'],'start_frame':start,'steps':len(rewards),
                'position_rmse_rad':float(np.sqrt(np.mean(square_error))),
                'mean_reward':float(np.mean(rewards)),'peak_abs_error_rad':peak_error,
                'peak_actual_joint_speed_rad_s':peak_speed,'peak_motor_torque_fraction':peak_motor,
                'numerical_warnings':warnings,'terminated_early':bool(terminated),
                'completed':bool(truncated and not terminated),'physics_steps':len(rewards)*env.substeps})
    finally:env.close()
    count=sum(c['steps'] for c in records)
    rmse=float(np.sqrt(sum(c['position_rmse_rad']**2*c['steps'] for c in records)/count))
    passed=all(c['completed'] and c['numerical_warnings']==0 for c in records) and rmse<.12
    return {'format':'g1_tracking_evaluation/v1','controller':'zero_residual_PD' if model is None else 'deterministic_PPO_residual_PD',
        'reference_scope':'full_conditioned_clips' if full else 'central_400_steps_per_clip',
        'evaluation_seed':seed,'held_out_recordings':False,'episodes':records,
        'environment_steps':count,'position_rmse_rad':rmse,'position_rmse_deg':float(np.degrees(rmse)),
        'mean_reward':sum(c['mean_reward']*c['steps'] for c in records)/count,
        'all_clips_completed':all(c['completed'] for c in records),'criterion_passed':passed,
        'criterion':'All six complete without numerical warnings and aggregate tracking RMSE < 0.12 rad; not a hardware criterion',
        'robot_commands_sent':False}

class Reporter(BaseCallback):
    def __init__(self,run,model_path,dataset_dir,total_steps,started,status,every=65536):
        super().__init__();self.run=run;self.model_path=model_path;self.dataset_dir=dataset_dir
        self.total_steps=total_steps;self.started=started;self.status=status;self.every=every
        self.next_eval=every;self.best_rmse=float('inf');self.best_score=(2,float('inf'));self.last_write=0.;self.last_logged_update=-1
        self.evaluations=[]

    def publish(self):
        self.status['updated_at_utc']=utcnow()
        self.status['training_performed']=self.model._n_updates>0
        self.status['progress'].update(completed_updates=self.model._n_updates,
            environment_steps=self.model.num_timesteps,elapsed_seconds=round(time.monotonic()-self.started,2))
        atomic_json(STATUS_PATH,self.status)
        atomic_json(self.run/'status.json',self.status)

    def _on_step(self):
        if time.monotonic()-self.last_write>=5:
            self.publish();self.last_write=time.monotonic()
        return True

    def _on_rollout_start(self):
        if self.model._n_updates!=self.last_logged_update:
            record={'timestamp':utcnow(),'environment_steps':self.model.num_timesteps,
                'optimization_epochs':self.model._n_updates,
                'elapsed_seconds':round(time.monotonic()-self.started,2),
                'metrics':{k:float(v) for k,v in self.model.logger.name_to_value.items()
                    if k.startswith('train/') and isinstance(v,(int,float,np.number)) and np.isfinite(v)}}
            with (self.run/'learning_log.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,allow_nan=False)+'\n')
            self.last_logged_update=self.model._n_updates
            if self.model._n_updates%40==0:
                print(json.dumps(record),flush=True)
        if self.model.num_timesteps>=self.next_eval and self.model._n_updates:
            self.evaluate_checkpoint()
            self.next_eval=self.model.num_timesteps+self.every
        self.publish()

    def evaluate_checkpoint(self):
        report=evaluate(self.model,self.model_path,self.dataset_dir)
        report.update(environment_training_steps=self.model.num_timesteps,optimization_epochs=self.model._n_updates)
        self.evaluations.append(report)
        atomic_json(self.run/'validation_history.json',self.evaluations)
        score=checkpoint_score(report)
        if score<self.best_score:
            self.best_score=score;self.best_rmse=report['position_rmse_rad'];self.model.save(self.run/'policy_best')
        self.model.save(self.run/'policy_latest')
        print(json.dumps({'checkpoint_steps':self.model.num_timesteps,'validation_rmse_rad':report['position_rmse_rad'],
                          'complete':report['all_clips_completed']}),flush=True)

def render_video(model,model_path,dataset_dir,path,*,environment_class=G1TrackingEnv,preview_prefix='policy_preview'):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    dataset,_=load_dataset(dataset_dir)
    env=environment_class(model_path,dataset_dir,horizon=400,training=False,render_mode='rgb_array')
    font_path=Path('C:/Windows/Fonts/meiryo.ttc')
    font=ImageFont.truetype(str(font_path),16) if font_path.exists() else ImageFont.load_default()
    count=0;segments=[]
    try:
        with imageio.get_writer(path,fps=25,codec='libx264',quality=7,macro_block_size=16) as writer:
            for index,clip in enumerate(dataset['clips']):
                # Select the largest 8-second upper-body excursion, rather than
                # a static end pose. Every video frame still comes from dynamics.
                positions=env.clips[index][:,env.controlled]
                activity=np.linalg.norm(np.diff(positions,axis=0),axis=1)
                window=min(400,len(activity));scores=np.convolve(activity,np.ones(window),mode='valid')
                start=int(np.argmax(scores))
                obs,_=env.reset(seed=93001+index,options={'clip_index':index,'start_frame':start})
                for step in range(400):
                    action=model.predict(obs,deterministic=True)[0]
                    obs,_,terminated,truncated,info=env.step(action)
                    if step%2==0:
                        frame=Image.fromarray(env.render());draw=ImageDraw.Draw(frame)
                        draw.rectangle((0,0,640,79),fill=(16,27,43))
                        draw.text((12,6),'G1 PPO / MuJoCo physics / fixed pelvis',font=font,fill='white')
                        draw.text((12,30),f"clip {clip['id']}   reference {env.frame/50:.2f} s",font=font,fill='white')
                        draw.text((12,54),f"tracking RMSE {info['position_rmse_rad']:.4f} rad / NO ROBOT OUTPUT",font=font,fill=(180,220,255))
                        writer.append_data(np.asarray(frame));count+=1
                        if step==200:frame.save(path.parent/f"{preview_prefix}_{index+1}.png")
                    if terminated or truncated:break
                segments.append({'id':clip['id'],'start_frame':start,'physics_control_steps':step+1,
                    'terminated_early':bool(terminated)})
    finally:env.close()
    report={'format':'g1_tracking_video/v1','file':path.name,'sha256':digest(path),'frames':count,'fps':25,
        'duration_seconds':count/25,'source':'Actual deterministic learned policy driving MuJoCo motor torques',
        'segments':segments,'kinematic_pose_replay':False,'base_fixed':True,'robot_commands_sent':False}
    atomic_json(path.with_suffix('.json'),report)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'motion_training/runs/ppo_tracking_20261128')
    parser.add_argument('--catalog',type=Path,default=ROOT/'motion_training/runs/capsules_20261128_v2/catalog.json')
    parser.add_argument('--model',type=Path,default=ROOT/'integrations/motion_rl/models/unitree_g1/g1_29dof.xml')
    parser.add_argument('--total-steps',type=int,default=262144)
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--skip-video',action='store_true')
    args=parser.parse_args()
    if args.total_steps<2048 or args.envs<1 or args.envs>16:parser.error('Expected >=2048 transitions and 1..16 environments')
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    if (run/'policy_latest.zip').exists():parser.error('Run already has a checkpoint; use another run directory')
    started=time.monotonic();torch.set_num_threads(4)
    status={'format':'motion_training_status/v1','status':'preparing','run_id':run.name,'updated_at_utc':utcnow(),
        'training_performed':False,'objective':'提供モーションをゆっくり追従する上半身制御',
        'algorithm':'PPO（参照姿勢に対するPD目標角の補正）','simulation':{'engine':'MuJoCo 3.3.7','base_mode':'fixed','gravity_enabled':True},
        'progress':{'completed_updates':0,'planned_updates':math.ceil(args.total_steps/(256*args.envs))*5,
                    'environment_steps':0,'elapsed_seconds':0},
        'evaluation':{'status':'not_run','summary':'学習・評価を準備しています。','metrics':[]},
        'artifacts':[],'limitations':LIMITATIONS,'robot_execution_allowed':False}
    atomic_json(STATUS_PATH,status);atomic_json(run/'status.json',status)
    vec=None
    try:
        dataset_dir=run/'dataset'
        if not (dataset_dir/'dataset.json').exists():prepare_dataset(args.catalog,dataset_dir)
        dataset,_=load_dataset(dataset_dir)
        config={'algorithm':'PPO','seed':281126,'n_envs':args.envs,'environment_parallelism':'sequential DummyVecEnv',
            'total_timesteps_requested':args.total_steps,'n_steps':256,'batch_size':256,'n_epochs':5,
            'learning_rate':.0003,'gamma':.99,'gae_lambda':.95,'ent_coef':.001,
            'policy_hidden_layers':[128,128],'log_std_init':-1.2,'torch_threads':4,'device':'cpu',
            'control_hz':50,'physics_hz':500,'base_fixed':True,'ground_present':False,
            'gravity_m_s2':[0,0,-9.81],'trained_joint_count':17,'action_residual_scale_rad':.25,
            'PD_gains_status':'Experimental simulation gains, not Unitree commissioning gains',
            'dataset_sha256':dataset['dataset_sha256'],'source_catalog_sha256':dataset['source_catalog_sha256'],
            'source_model_sha256':digest(args.model),'source_model_path':str(args.model.resolve()),
            'code_sha256':{p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('tracking_env.py'),Path(__file__).with_name('tracking_dataset.py')]},
            'versions':{'torch':torch.__version__,'stable_baselines3':stable_baselines3.__version__,'mujoco':mujoco.__version__,'numpy':np.__version__},
            'source_mapping_verified':False,'robot_execution_allowed':False}
        atomic_json(run/'config.json',config)
        vec=DummyVecEnv([lambda:G1TrackingEnv(args.model,dataset_dir) for _ in range(args.envs)])
        model=PPO('MlpPolicy',vec,learning_rate=.0003,n_steps=256,batch_size=256,n_epochs=5,
            gamma=.99,gae_lambda=.95,ent_coef=.001,policy_kwargs={'net_arch':[128,128],'log_std_init':-1.2},
            seed=281126,device='cpu',verbose=0)
        initial_digest=parameters_digest(model);model.save(run/'policy_initial')
        print('Evaluating untrained policy and zero-residual PD baseline...',flush=True)
        baseline=evaluate(None,args.model,dataset_dir)
        initial=evaluate(model,args.model,dataset_dir)
        atomic_json(run/'baseline_validation.json',baseline);atomic_json(run/'initial_validation.json',initial)
        print(json.dumps({'baseline_rmse_rad':baseline['position_rmse_rad'],'initial_rmse_rad':initial['position_rmse_rad']}),flush=True)
        status['status']='running';status['evaluation']['summary']='PPO学習中。実行後に全6記録で評価します。'
        callback=Reporter(run,args.model,dataset_dir,args.total_steps,started,status)
        model.learn(total_timesteps=args.total_steps,callback=callback,progress_bar=False)
        callback.evaluate_checkpoint();callback.publish()
        latest_digest=parameters_digest(model)
        best=PPO.load(run/'policy_best.zip',device='cpu')
        status['evaluation']={'status':'running','summary':'学習した方策とPD制御を6記録の全区間で比較しています。','metrics':[]}
        callback.publish()
        final=evaluate(best,args.model,dataset_dir,full=True,seed=84001)
        baseline_full=evaluate(None,args.model,dataset_dir,full=True,seed=84001)
        initial_model=PPO.load(run/'policy_initial.zip',device='cpu')
        initial_full=evaluate(initial_model,args.model,dataset_dir,full=True,seed=84001)
        result={'format':'g1_fixed_base_ppo_experiment/v1','training_performed':True,
            'environment_steps':model.num_timesteps,'physics_training_steps':model.num_timesteps*10,
            'optimization_epochs':model._n_updates,'optimizer_minibatch_steps':model._n_updates*(256*args.envs//256),
            'initial_parameter_sha256':initial_digest,'latest_parameter_sha256':latest_digest,
            'parameters_changed':initial_digest!=latest_digest,'best_parameter_sha256':parameters_digest(best),
            'learned_policy':final,'zero_residual_baseline':baseline_full,'initial_policy':initial_full,
            'learned_vs_initial_rmse_improvement_percent':100*(initial_full['position_rmse_rad']-final['position_rmse_rad'])/initial_full['position_rmse_rad'],
            'learned_vs_PD_rmse_improvement_percent':100*(baseline_full['position_rmse_rad']-final['position_rmse_rad'])/baseline_full['position_rmse_rad'],
            'held_out_recordings':False,'source_mapping_verified':False,'robot_execution_allowed':False,
            'elapsed_seconds':round(time.monotonic()-started,2),'limitations':LIMITATIONS}
        if not result['parameters_changed'] or model._n_updates==0:raise RuntimeError('No actual optimization detected')
        atomic_json(run/'evaluation.json',result)
        artifacts=[{'name':'学習済みPPO方策','kind':'checkpoint','path':str(run/'policy_best.zip')},
            {'name':'学習条件・元データのハッシュ','kind':'config','path':str(run/'config.json')},
            {'name':'全6記録の追従評価','kind':'evaluation','path':str(run/'evaluation.json')}]
        if not args.skip_video:
            print('Rendering learned policy in MuJoCo...',flush=True)
            video=render_video(best,args.model,dataset_dir,run/'learned_policy.mp4')
            result['video']=video;artifacts.append({'name':'学習済み方策の物理再生動画','kind':'video','path':str(run/'learned_policy.mp4')})
        result['elapsed_seconds']=round(time.monotonic()-started,2)
        result['artifacts_sha256']={p.name:digest(p) for p in [run/'policy_best.zip',run/'policy_latest.zip',run/'config.json']}
        atomic_json(run/'evaluation.json',result)
        status.update(status='completed',training_performed=True,artifacts=artifacts)
        status['evaluation']={'status':'passed' if final['criterion_passed'] else 'failed',
            'summary':'固定骨盤での追従評価を完了しました。立位バランス・実機動作の合格を示すものではありません。',
            'metrics':[{'name':'学習後の関節角RMSE','value':final['position_rmse_deg'],'unit':'度'},
                       {'name':'学習前の関節角RMSE','value':initial_full['position_rmse_deg'],'unit':'度'},
                       {'name':'PD制御のみの関節角RMSE','value':baseline_full['position_rmse_deg'],'unit':'度'},
                       {'name':'評価完走数','value':sum(c['completed'] for c in final['episodes']),'unit':'/ 6'}]}
        callback.publish()
        print(json.dumps({'completed':True,'steps':model.num_timesteps,'epochs':model._n_updates,
            'final_rmse_deg':final['position_rmse_deg'],'baseline_rmse_deg':baseline_full['position_rmse_deg'],
            'initial_rmse_deg':initial_full['position_rmse_deg'],'elapsed_seconds':result['elapsed_seconds']}),flush=True)
    except Exception as exc:
        status['status']='failed';status['updated_at_utc']=utcnow()
        status['evaluation']={'status':'failed','summary':'処理中にエラーが発生しました。error.txt を確認してください。','metrics':[]}
        atomic_json(STATUS_PATH,status);atomic_json(run/'status.json',status)
        (run/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        if vec is not None:vec.close()

if __name__=='__main__':main()
