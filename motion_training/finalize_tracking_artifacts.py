"""Verify the completed local experiment and publish its actual artifacts."""
import argparse
import json
import math
from pathlib import Path
import imageio.v2 as imageio
from stable_baselines3 import PPO
from train_tracking import atomic_json,digest,parameters_digest,utcnow,STATUS_PATH

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_dir',type=Path)
    args=parser.parse_args();run=args.run_dir.resolve();root=Path(__file__).resolve().parents[1]
    result=json.loads((run/'evaluation.json').read_text(encoding='utf-8'))
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    dataset=json.loads((run/'dataset/dataset.json').read_text(encoding='utf-8'))
    history=json.loads((run/'validation_history.json').read_text(encoding='utf-8'))
    front=json.loads((run/'learned_policy_front.json').read_text(encoding='utf-8'))
    diagnostics=json.loads((run/'error_diagnostics.json').read_text(encoding='utf-8'))
    assert result['training_performed'] and result['parameters_changed'] and result['optimization_epochs']>0
    assert not result['robot_execution_allowed'] and not result['source_mapping_verified']
    assert all(h['all_clips_completed'] for h in history),'Do not choose a shorter failed episode as best'
    for filename,sha in config['code_sha256'].items():assert digest(run/'source_snapshot'/filename)==sha
    for clip in dataset['clips']:assert digest(root/'motion'/(clip['id']+'.zip'))==clip['source_archive_sha256']
    assert digest(config['source_model_path'])==config['source_model_sha256']
    for filename,sha in result['artifacts_sha256'].items():assert digest(run/filename)==sha
    best=PPO.load(run/'policy_best.zip',device='cpu');latest=PPO.load(run/'policy_latest.zip',device='cpu')
    assert parameters_digest(best)==result['best_parameter_sha256']
    assert parameters_digest(latest)==result['latest_parameter_sha256']
    assert latest.num_timesteps==result['environment_steps'] and latest._n_updates==result['optimization_epochs']
    for section in ['learned_policy','zero_residual_baseline','initial_policy']:
        evaluation=result[section];episodes=evaluation['episodes'];steps=sum(e['steps'] for e in episodes)
        measured=math.sqrt(sum(e['position_rmse_rad']**2*e['steps'] for e in episodes)/steps)
        assert math.isclose(measured,evaluation['position_rmse_rad'],rel_tol=1e-12)
        assert len(episodes)==6 and all(e['completed'] and e['numerical_warnings']==0 for e in episodes)
    assert digest(run/front['file'])==front['sha256'] and front['checkpoint_sha256']==digest(run/'policy_best.zip')
    with imageio.get_reader(run/front['file']) as reader:
        metadata=reader.get_meta_data();count=reader.count_frames()
        assert count==front['frames']==1200 and metadata['fps']==front['fps']==25
        assert reader.get_data(0).shape==(480,640,3) and reader.get_data(count-1).shape==(480,640,3)
    assert front['camera']['azimuth']==200 and not front['physics_changed']
    peak_error=max(c['worst_sample']['absolute_error_rad'] for c in diagnostics['clips'])
    peak_speed=max(c['peak_actual_joint_speed_rad_s'] for c in result['learned_policy']['episodes'])
    status=json.loads((run/'status.json').read_text(encoding='utf-8'))
    assert status['status']=='completed'
    status['updated_at_utc']=utcnow()
    status['evaluation']['summary']='全6記録を完走し、固定骨盤での平均追従基準を満たしました。6番の左肩と7番の腰には大きな誤差が残っています。'
    status['evaluation']['metrics']=[m for m in status['evaluation']['metrics'] if m['name'] not in ['最大関節角誤差','観測した最大関節速度']]
    status['evaluation']['metrics'] += [{'name':'最大関節角誤差','value':math.degrees(peak_error),'unit':'度'},
        {'name':'観測した最大関節速度','value':peak_speed,'unit':'rad/s'}]
    extra='参照速度は約0.953rad/s以下ですが、実際の関節速度には上振れがあります。平均誤差の基準達成は、全姿勢の一致や実機適用を示しません。'
    if extra not in status['limitations']:status['limitations'].append(extra)
    status['artifacts']=[{'name':'動画と学習結果のレポート','kind':'report','path':str(run/'report.html')},
        {'name':'学習済み方策の正面物理再生（48秒）','kind':'video','path':str(run/'learned_policy_front.mp4')},
        {'name':'学習済みPPO方策','kind':'checkpoint','path':str(run/'policy_best.zip')},
        {'name':'全6記録の追従評価','kind':'evaluation','path':str(run/'evaluation.json')},
        {'name':'最大誤差の関節・時刻','kind':'diagnostics','path':str(run/'error_diagnostics.json')},
        {'name':'学習条件・元データのハッシュ','kind':'config','path':str(run/'config.json')}]
    verification={'format':'g1_training_artifact_verification/v1','passed':True,'checked_at_utc':utcnow(),
        'source_archives_unchanged':6,'training_source_snapshots_verified':3,
        'all_selection_checkpoints_completed':True,'saved_parameters_and_counts_match':True,
        'evaluation_aggregates_recomputed':3,'front_video_decoded_frames':count,'front_video_fps':metadata['fps'],
        'front_video_sha256':front['sha256'],'training_steps':result['environment_steps'],
        'optimization_epochs':result['optimization_epochs'],'robot_commands_sent':False}
    atomic_json(run/'artifact_verification.json',verification)
    atomic_json(run/'status.json',status);atomic_json(STATUS_PATH,status)
    print(json.dumps(verification))

if __name__=='__main__':main()
