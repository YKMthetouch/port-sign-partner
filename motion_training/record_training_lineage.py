"""Audit actual SB3 checkpoint counters for a completed resumed experiment.

This reads checkpoints and existing results. It does not train, simulate,
modify the original evaluation, or authorize robot output.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from stable_baselines3 import PPO


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(run,parent_run=None):
    run=Path(run)
    config=json.loads((run/'config.json').read_text(encoding='utf8'))
    result=json.loads((run/'evaluation.json').read_text(encoding='utf8'))
    if result.get('training_performed') is not True or result.get('parameters_changed') is not True:
        raise ValueError('Completed real training result required')
    if result['checkpoint_sha256']!=sha(run/'policy_best.zip'):
        raise ValueError('Selected checkpoint identity mismatch')
    initial=PPO.load(run/'policy_initial.zip',device='cpu')
    selected=PPO.load(run/'policy_best.zip',device='cpu')
    initial_epochs=int(initial._n_updates)
    total_epochs=int(result['optimization_epochs'])
    if total_epochs<=initial_epochs:raise ValueError('No additional PPO optimization proven')
    parent=None
    if parent_run is not None:
        parent_path=Path(parent_run)
        if config.get('resume_checkpoint_sha256')!=sha(parent_path/'policy_best.zip'):
            raise ValueError('Resume checkpoint differs from supplied parent run')
        parent_result=json.loads((parent_path/'evaluation.json').read_text(encoding='utf8'))
        if parent_result['checkpoint_sha256']!=config['resume_checkpoint_sha256']:
            raise ValueError('Parent evaluation checkpoint identity mismatch')
        parent_model=PPO.load(parent_path/'policy_best.zip',device='cpu')
        if initial._n_updates!=parent_model._n_updates or initial.num_timesteps!=parent_model.num_timesteps:
            raise ValueError('Initial checkpoint counters differ from parent')
        for name,value in parent_model.policy.state_dict().items():
            if not value.equal(initial.policy.state_dict()[name]):
                raise ValueError('Initial parameters differ from parent checkpoint')
        parent={'run':parent_path.name,'checkpoint_sha256':config['resume_checkpoint_sha256'],
                'checkpoint_environment_steps':int(parent_model.num_timesteps),
                'checkpoint_cumulative_optimization_epochs':int(parent_model._n_updates)}
    elif config.get('resume_checkpoint_sha256') is not None:
        raise ValueError('Explicit parent run is required for a resumed training audit')
    report={'format':'sb3_training_lineage/v1','run':run.name,'parent':parent,
            'evaluation_sha256':sha(run/'evaluation.json'),
            'initial_checkpoint_sha256':sha(run/'policy_initial.zip'),
            'selected_checkpoint_sha256':sha(run/'policy_best.zip'),
            'additional_environment_steps_executed':int(result['environment_steps']),
            'additional_physics_substeps_executed':int(result['physics_training_steps']),
            'initial_optimization_epochs':initial_epochs,
            'optimization_epochs_this_run':total_epochs-initial_epochs,
            'optimization_epochs_cumulative_latest':total_epochs,
            'selected_checkpoint_steps_this_run':int(selected.num_timesteps),
            'selected_checkpoint_optimization_epochs_added':int(selected._n_updates)-initial_epochs,
            'selected_checkpoint_optimization_epochs_cumulative':int(selected._n_updates),
            'robot_commands_sent':False,'hardware_verified':False,
            'note':'SB3 _n_updates survives resume; environment-step counters reset for this run. The selected best checkpoint can precede the final executed transition.'}
    (run/'training_lineage.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--parent-run',type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.run,args.parent_run)))
