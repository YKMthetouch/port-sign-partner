"""Train a PPO correction in physical simulation, retaining verifiable provenance.

No robot transport is imported. The pelvis/chest/waist/legs are fixed; this
experiment cannot establish standing safety or real firmware compatibility.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import mujoco
import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from arms_env import G1ArmsEnv
from arms_dataset import load_arms_dataset
from arms_evaluation import evaluate,checkpoint_score,digest


def utcnow():return datetime.now(timezone.utc).isoformat()
def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,path)
def parameters_digest(model):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.policy.parameters())).hexdigest()


class Reporter(BaseCallback):
    def __init__(self,run,dataset,total,started,status,every=65536):
        super().__init__();self.run=run;self.dataset=dataset;self.total=total;self.started=started;self.status=status
        self.every=every;self.next_eval=every;self.best_score=None;self.last_write=0.;self.evaluations=[]
    def publish(self):
        self.status.update(updated_at_utc=utcnow(),environment_steps=self.model.num_timesteps,
            optimization_epochs=self.model._n_updates,elapsed_seconds=round(time.monotonic()-self.started,2),
            training_performed=self.model._n_updates>self.status.get('initial_optimization_epochs',0))
        self.status['optimization_epochs_this_run']=self.model._n_updates-self.status.get('initial_optimization_epochs',0)
        atomic_json(self.run/'status.json',self.status)
    def check(self):
        self.model.save(self.run/'policy_latest')
        report=evaluate(self.model,self.dataset,seed=72001)
        report.update(environment_steps_at_checkpoint=self.model.num_timesteps,optimization_epochs=self.model._n_updates)
        score=checkpoint_score(report)
        if self.best_score is None or score<self.best_score:
            self.best_score=score;self.model.save(self.run/'policy_best');atomic_json(self.run/'best_validation.json',report)
        self.evaluations.append(report);atomic_json(self.run/'validation_history.json',self.evaluations)
        self.status.update(latest_rmse_deg=report['position_rmse_deg'],latest_criterion_passed=report['criterion_passed'],best_score=self.best_score)
        print(json.dumps({'steps':self.model.num_timesteps,'epochs':self.model._n_updates,
            'rmse_deg':report['position_rmse_deg'],'peak_deg':float(np.degrees(max(v['peak_abs_error_rad'] for v in report['episodes']))),
            'contacts':sum(v['contact_substeps'] for v in report['episodes']),'passed':report['criterion_passed'],
            'elapsed_seconds':round(time.monotonic()-self.started,1)}),flush=True)
        self.publish()
    def _on_step(self):
        if time.monotonic()-self.last_write>=5:self.publish();self.last_write=time.monotonic()
        return not (self.run/'stop_requested').exists()
    def _on_rollout_start(self):
        if self.model.num_timesteps>=self.next_eval:
            self.check();self.next_eval=self.model.num_timesteps+self.every


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--steps',type=int,default=524288)
    parser.add_argument('--envs',type=int,default=8);parser.add_argument('--resume',type=Path)
    parser.add_argument('--evaluation-every',type=int,default=65536);args=parser.parse_args()
    run=args.output.resolve();run.mkdir(parents=True,exist_ok=False);dataset_dir=args.dataset.resolve()
    dataset,_,_=load_arms_dataset(dataset_dir);started=time.monotonic();torch.set_num_threads(4)
    status={'format':'arms14_training_status/v1','status':'preparing','started_at_utc':utcnow(),
        'dataset_path':str(dataset_dir),'planned_environment_steps':args.steps,'training_performed':False,
        'robot_execution_allowed':False,'robot_commands_sent':False};atomic_json(run/'status.json',status)
    vec=None
    try:
        sources=['train_arms.py','arms_env.py','arms_dataset.py','arms_model.py','arms_evaluation.py','physics_model_reference.py']
        snapshot=run/'source_snapshot';snapshot.mkdir()
        for filename in sources:shutil.copy2(Path(__file__).with_name(filename),snapshot/filename)
        probe=G1ArmsEnv(dataset_dir);model_meta=probe.model_meta;probe.close()
        config={'format':'arms14_physics_ppo_experiment/v1','dataset_path':str(dataset_dir),
            'dataset_sha256':digest(dataset_dir/'dataset.json'),'model':model_meta,
            'physics_model':dataset.get('physics_model'),
            'total_requested_steps':args.steps,'n_envs':args.envs,'n_steps':256,'batch_size':256,'n_epochs':5,
            'learning_rate':.0003,'gamma':.99,'gae_lambda':.95,'ent_coef':0.,'seed':291126,
            'net_arch':[128,128],'log_std_init':-2.,'torch_threads':4,'device':'cpu',
            'control_hz':50,'physics_hz':500,'controller':{'kp':60,'kd':1.5,'dq':0,'tau':0},
            'action_residual_scale_rad':.12,'command_speed_rad_s':.5,'command_acceleration_rad_s2':1.,
            'source_code_sha256':{name:digest(snapshot/name) for name in sources},
            'versions':{'torch':torch.__version__,'mujoco':mujoco.__version__,'stable_baselines3':stable_baselines3.__version__,'numpy':np.__version__},
            'firmware_balance_simulated':False,'hardware_verified':False,'source_mapping_verified':False,
            'resume_checkpoint_sha256':digest(args.resume) if args.resume else None}
        atomic_json(run/'config.json',config)
        vec=DummyVecEnv([lambda:G1ArmsEnv(dataset_dir) for _ in range(args.envs)])
        if args.resume:model=PPO.load(args.resume,env=vec,device='cpu')
        else:model=PPO('MlpPolicy',vec,learning_rate=.0003,n_steps=256,batch_size=256,n_epochs=5,
            gamma=.99,gae_lambda=.95,ent_coef=0.,policy_kwargs={'net_arch':[128,128],'log_std_init':-2.},
            seed=291126,device='cpu',verbose=0)
        initial_digest=parameters_digest(model);model.save(run/'policy_initial')
        initial_updates=model._n_updates;status['initial_optimization_epochs']=initial_updates
        baseline=evaluate(None,dataset_dir);initial=evaluate(model,dataset_dir)
        atomic_json(run/'baseline_validation.json',baseline);atomic_json(run/'initial_validation.json',initial)
        print(json.dumps({'baseline_deg':baseline['position_rmse_deg'],'initial_deg':initial['position_rmse_deg']}),flush=True)
        status['status']='running';callback=Reporter(run,dataset_dir,args.steps,started,status,args.evaluation_every)
        model.learn(total_timesteps=args.steps,callback=callback,progress_bar=False,reset_num_timesteps=True)
        callback.check();status['status']='evaluating';callback.publish()
        best=PPO.load(run/'policy_best.zip',device='cpu')
        final=evaluate(best,dataset_dir,full=True,save_rollouts=run/'rollouts')
        baseline_full=evaluate(None,dataset_dir,full=True)
        initial_full=evaluate(PPO.load(run/'policy_initial.zip',device='cpu'),dataset_dir,full=True)
        result={'format':'arms14_fixed_chest_ppo_result/v1','training_performed':True,
            'environment_steps':model.num_timesteps,'physics_training_steps':10*model.num_timesteps,
            'optimization_epochs':model._n_updates,'initial_parameter_sha256':initial_digest,
            'initial_optimization_epochs':initial_updates,'optimization_epochs_this_run':model._n_updates-initial_updates,
            'latest_parameter_sha256':parameters_digest(model),'best_parameter_sha256':parameters_digest(best),
            'parameters_changed':initial_digest!=parameters_digest(model),'checkpoint_sha256':digest(run/'policy_best.zip'),
            'learned_policy':final,'zero_residual_baseline':baseline_full,'initial_policy':initial_full,
            'elapsed_seconds':round(time.monotonic()-started,2),'robot_execution_allowed':False,'hardware_verified':False,
            'limitations':['Fixed chest/base/legs/waist; no standing balance claim.','Same seven references with separate disturbance seeds, not held-out recordings.',
                'Capture layout, sign identity, real gains and collision geometry remain unverified.',
                'Policy output rollouts need separate open-loop and transition/cancellation evaluations before candidate export.']}
        if not result['parameters_changed'] or model._n_updates==0:raise RuntimeError('No real PPO optimization detected')
        atomic_json(run/'evaluation.json',result);status['status']='completed';status['evaluation_passed']=final['criterion_passed'];callback.publish()
        print(json.dumps({'completed':True,'learned_deg':final['position_rmse_deg'],'baseline_deg':baseline_full['position_rmse_deg'],
            'initial_deg':initial_full['position_rmse_deg'],'passed':final['criterion_passed'],'elapsed':result['elapsed_seconds']}),flush=True)
    except Exception:
        status.update(status='failed',updated_at_utc=utcnow());atomic_json(run/'status.json',status)
        (run/'error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        if vec:vec.close()

if __name__=='__main__':main()
