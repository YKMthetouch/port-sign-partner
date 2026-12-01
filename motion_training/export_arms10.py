# Native 23-DOF ten-arm exporter; base export_arms.py SHA256 5ad8f9122ea13627a306d8e353294a528e39ca87ef50605c9e5c3cf2946cc71f
"""Export only hash-bound learned targets that passed fresh physical replay.

The benchmark export is intentionally separate from production configuration.
Nothing in this module publishes, registers, or sends a robot command.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from arms10_dataset import load_arms10_dataset
from arms10_evaluation import digest,targets_digest
from arms10_replay import validate_command_rows
from arms10_model import ROOT,ARM_NAMES


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
def relative(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):raise ValueError('Export reference outside workspace')
    return path.relative_to(ROOT).as_posix()


def export_library(dataset_dir,run,output,*,replay_dir=None,benchmark=True):
    dataset_dir=Path(dataset_dir).resolve();run=Path(run).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    replay_dir=Path(replay_dir or run/'replay')
    dataset,refs,_=load_arms10_dataset(dataset_dir)
    trained=json.loads((run/'evaluation.json').read_text(encoding='utf8'))
    replay=json.loads((replay_dir/'replay_evaluation.json').read_text(encoding='utf8'))
    checkpoint=run/'policy_best.zip';checkpoint_sha=digest(checkpoint)
    if trained.get('training_performed') is not True or trained.get('parameters_changed') is not True:
        raise ValueError('Actual physical training required')
    if trained.get('checkpoint_sha256')!=checkpoint_sha or replay.get('checkpoint_sha256')!=checkpoint_sha:
        raise ValueError('Checkpoint identity mismatch')
    if replay.get('all_clips_passed') is not True or replay.get('replay_policy_inference') is not False:
        raise ValueError('Successful independent baked replay required')
    if replay.get('dataset_sha256')!=digest(dataset_dir/'dataset.json'):raise ValueError('Replay dataset mismatch')
    replay_byid={v['reference_id']:v for v in replay['clips']};motions=[]
    for clip,reference in zip(dataset['clips'],refs):
        source=ROOT/'motion'/(clip['source_capture_id']+'.zip')
        if digest(source)!=clip['source_archive_sha256']:raise ValueError('Source archive identity mismatch')
        rollout=run/'rollouts'/(clip['id']+'.npz')
        with np.load(rollout,allow_pickle=False) as values:commands=np.array(values['commands'])
        if commands.shape!=reference.shape:raise ValueError('Learned output length mismatch')
        artifact=validate_command_rows(commands);frames=artifact['frames'];frames_sha=targets_digest(frames)
        result=replay_byid[clip['id']]
        if result['passed'] is not True or result['targets_sha256']!=frames_sha or result['learned_rollout_sha256']!=digest(rollout):
            raise ValueError('Replayed output identity mismatch')
        wrapper={'format':'learned_arm_replay_evaluation/v1','passed':True,'profile':'g1_23_arms10',
            'reference_id':clip['id'],'targets_sha256':frames_sha,'scope':'fixed_chest_baked_targets_with_parameter_sensitivity',
            'replay_suite_path':relative(replay_dir/'replay_evaluation.json'),
            'replay_suite_sha256':digest(replay_dir/'replay_evaluation.json'),'domains':result['domains'],
            'checkpoint_sha256':checkpoint_sha,'source_archive_sha256':clip['source_archive_sha256'],
            'fixed_chest':True,'standing_balance_validated':False,'firmware_release_validated':False,
            'hardware_verified':False,'robot_execution_approved':False,'robot_commands_sent':False}
        report_path=output/(clip['id']+'.evaluation.json');write_json(report_path,wrapper)
        report_sha=digest(report_path)
        artifact.update(reference_id=clip['id'],training_run_id=run.name,
            provenance={'source_archive_sha256':clip['source_archive_sha256'],'checkpoint_sha256':checkpoint_sha,
                'evaluation_report_sha256':report_sha,'training_config_sha256':digest(run/'config.json'),
                'dataset_sha256':digest(dataset_dir/'dataset.json'),'policy_rollout_sha256':digest(rollout)},
            evaluation={'physics_replay_passed':True,'scope':wrapper['scope'],
                'firmware_balance_simulated':False,'standing_balance_validated':False,'firmware_release_validated':False,
                'hardware_verified':False,'onsite_verified':False},
            initial_pose=frames[0],final_pose=frames[-1],source_derivation=clip['derivation'],
            source_mapping_verified=False,source_sign_label_confirmed=False,benchmark_only=benchmark,
            robot_execution_approved=False,raw_capture_executed=False,
            note='PPO rollout desired q, fresh physical replay passed only in fixed-chest model; hardware, firmware handoff, standing and source labels remain unverified.')
        artifact_path=output/(clip['id']+'.motion.json');write_json(artifact_path,artifact)
        motions.append({'reference_id':clip['id'],'profile':'g1_23_arms10','training_run_id':run.name,
            'artifact_path':relative(artifact_path),'artifact_sha256':digest(artifact_path),
            'source_archive_path':relative(source),'source_archive_sha256':clip['source_archive_sha256'],
            'checkpoint_path':relative(checkpoint),'checkpoint_sha256':checkpoint_sha,
            'evaluation_report_path':relative(report_path),'evaluation_report_sha256':report_sha})
    library={'format':'learned_arm_library/v1','motions':motions,'benchmark_only':benchmark,
        'robot_execution_approved':False,'production_configuration_modified':False,
        'note':'Explicit offline/mock benchmark manifest. No physical deployment approval or registration.'}
    write_json(output/'library.json',library)
    return library


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=export_library(args.dataset,args.run,args.output)
    print(json.dumps({'exported':len(result['motions']),'manifest':str(args.output/'library.json'),'benchmark_only':True}))
