"""Replay unchanged learned targets on the official rev1 model, offline only.

This is transfer validation, not new reinforcement learning or robot approval.
The frozen dataset, checkpoint, exported artifacts and configuration are read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from arms_model import ROOT, named_indices
from physics_model_reference import resolve_physics_model
from rev1_model import build_model, PROFILES

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def install_revision_model(env,path,profile,domain):
    """Install actual alternate dynamics before any episode, preserving replay code."""
    env.model,env.model_meta,env.model_xml=build_model(path,profile=profile)
    env.data=mujoco.MjData(env.model)
    names=PROFILES[profile][2]
    env.jids,env.qids,env.vids,env.aids=named_indices(env.model,names)
    env.low,env.high=env.model.jnt_range[env.jids].T.copy()
    env.torque_limits=np.max(abs(env.model.actuator_ctrlrange[env.aids]),axis=1)
    moving=np.flatnonzero(env.model.body_dofnum>0)
    env.model.body_mass[moving]*=domain['mass_scale']
    env.model.body_inertia[moving]*=domain['mass_scale']
    mujoco.mj_setConst(env.model,env.data)
    env.limiter=type(env.limiter)(env.low+.01,env.high-.01,dt=.02,speed=.5,acceleration=1.)
    for q in env.clips:
        if np.any(q<env.low+.01) or np.any(q>env.high-.01):raise ValueError('Source outside target model limits')

def run(profile,source_run,spec_path,output):
    started=time.perf_counter();source_run=Path(source_run).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    config_path=source_run/'config.json';config=json.loads(config_path.read_bytes())
    dataset_dir=Path(config['dataset_path']);dataset_path=dataset_dir/'dataset.json'
    dataset=json.loads(dataset_path.read_bytes());spec=json.loads(Path(spec_path).read_bytes())
    model_path=resolve_physics_model(spec,profile=profile)
    evaluation=json.loads((source_run/'evaluation.json').read_bytes())
    if evaluation.get('training_performed') is not True or evaluation.get('parameters_changed') is not True:
        raise ValueError('Actual prior PPO training evidence required')
    checkpoint=source_run/'policy_best.zip'
    if sha(checkpoint)!=evaluation['checkpoint_sha256']:raise ValueError('Source checkpoint changed')
    prefix='arms10' if profile=='g1_23_arms10' else 'arms'
    replay=importlib.import_module(prefix+'_replay');env_module=importlib.import_module(prefix+'_env')
    cls=env_module.G1Arms10Env if prefix=='arms10' else env_module.G1ArmsEnv
    paths=[config_path,dataset_path,checkpoint,source_run/'evaluation.json',source_run/'exported/library.json']
    records=[];commands=[]
    for clip in dataset['clips']:
        rollout=source_run/'rollouts'/(clip['id']+'.npz');paths.append(rollout)
        with np.load(rollout,allow_pickle=False) as data:rows=np.array(data['commands'])
        replay.validate_command_rows(rows);commands.append(rows)
        records.append({'reference_id':clip['id'],'learned_rollout_path':rollout.relative_to(ROOT).as_posix(),
            'learned_rollout_sha256':sha(rollout),'targets_sha256':replay.targets_digest(rows.tolist()),
            'source_archive_sha256':clip['source_archive_sha256'],'domains':[]})
    before={str(p):sha(p) for p in paths}
    scripts=[Path(__file__),ROOT/'motion_training/rev1_model.py',Path(replay.__file__),Path(env_module.__file__)]
    code={p.relative_to(ROOT).as_posix():sha(p) for p in scripts}
    for di,domain in enumerate(replay.DOMAINS):
        params={k:v for k,v in domain.items() if k not in ('name','initial_noise','hold_substeps')}
        env=cls(dataset_dir,horizon=20000,training=False,**params)
        install_revision_model(env,model_path,profile,domain)
        try:
            for ci,(record,rows) in enumerate(zip(records,commands)):
                metrics,actual=replay.replay_episode(env,ci,rows,seed=190001+100*di+ci,
                    initial_noise=domain['initial_noise'],hold_substeps=domain.get('hold_substeps',10))
                metrics['domain']=domain;record['domains'].append(metrics)
                if di==0:np.savez_compressed(output/(record['reference_id']+'_nominal.npz'),commands=rows,actual_q=actual)
                print(json.dumps({'profile':profile,'id':record['reference_id'],'domain':domain['name'],
                    'passed':metrics['passed'],'contacts':metrics['contact_substeps'],
                    'speed':metrics['peak_actual_speed_rad_s'],'peak_error':metrics['peak_abs_error_rad']}),flush=True)
        finally:env.close()
    for record in records:record['passed']=all(d['passed'] for d in record['domains'])
    unchanged=before=={str(p):sha(p) for p in paths}
    report={'format':'g1_official_revision_transfer/v1','profile':profile,
        'source_training_run':source_run.relative_to(ROOT).as_posix(),
        'checkpoint_sha256':sha(checkpoint),'source_manifest_sha256':sha(source_run/'exported/library.json'),
        'training_physics_model':config.get('physics_model',dataset.get('physics_model')),
        'transfer_physics_model':spec,'source_files_sha256':{Path(p).relative_to(ROOT).as_posix():h for p,h in before.items()},
        'source_files_unchanged':unchanged,'engine_source_sha256':code,
        'all_clips_passed':all(r['passed'] for r in records),'clips':records,
        'checked_domains':len(replay.DOMAINS),'checked_clips':len(records),
        'elapsed_seconds':time.perf_counter()-started,'mujoco_version':mujoco.__version__,
        'learned_targets_modified':False,'new_policy_training_performed':False,
        'original_policy_training_performed':True,'fixed_chest':True,
        'hardware_verified':False,'firmware_balance_simulated':False,'robot_commands_sent':False,
        'robot_execution_allowed':False,'physical_ready':False,
        'limitations':['Only the named official revision and rubber hand geometry are covered.',
            'Body and leg pose are fixed; actual firmware balance and handoff are not simulated.',
            'This transfers unchanged PPO-derived position commands, not the neural policy.',
            'Measured robot mode, geometry, current pose and a separate acquisition/release evaluation remain required.']}
    (output/'transfer_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    if not unchanged:raise ValueError('Frozen source changed during replay')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=PROFILES,required=True)
    p.add_argument('--source-run',type=Path,required=True);p.add_argument('--model-spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=run(a.profile,a.source_run,a.model_spec,a.output)
    print(json.dumps({'all_clips_passed':report['all_clips_passed'],'elapsed_seconds':report['elapsed_seconds']}))
