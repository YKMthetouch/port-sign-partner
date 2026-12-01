"""Project one completed physical arm-training run into the read-only UI."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gesture_lab'))
from motion_training_status import project_status


def write(run,profile,*,assessment='passed',summary=None,limitations=()):
    run=Path(run).resolve()
    status=json.loads((run/'status.json').read_text(encoding='utf8'))
    evaluation=json.loads((run/'evaluation.json').read_text(encoding='utf8'))
    learned=evaluation['learned_policy'];baseline=evaluation['zero_residual_baseline']
    native='29DoF・腕14関節' if profile=='g1_29_arms14' else '23DoF・腕10関節'
    lineage_path=run/'training_lineage.json'
    lineage=json.loads(lineage_path.read_text(encoding='utf8')) if lineage_path.is_file() else {}
    this_epochs=status.get('optimization_epochs_this_run',
        evaluation.get('optimization_epochs_this_run',lineage.get('optimization_epochs_this_run',
            status['optimization_epochs']-status.get('initial_optimization_epochs',0))))
    value={'format':'motion_training_status/v1','status':'completed' if assessment=='passed' else 'failed',
        'run_id':run.name,'updated_at_utc':datetime.now(timezone.utc).isoformat(),'training_performed':True,
        'objective':native+'の提供合図に合わせた腕の物理追従学習',
        'algorithm':'PPOによるPD目標角の補正。学習後の軌跡を保存し、再び物理検証',
        'simulation':{'engine':'MuJoCo 3.3.7','base_mode':'fixed','gravity_enabled':True},
        'progress':{'completed_updates':this_epochs,'planned_updates':this_epochs,
            'environment_steps':status['environment_steps'],'elapsed_seconds':status['elapsed_seconds']},
        'evaluation':{'status':assessment,'summary':summary or '固定胴体で7種類を追従しました。実機の立位と制御引継ぎは未確認です。',
            'metrics':[{'name':'学習後の関節角RMSE','value':learned['position_rmse_deg'],'unit':'度'},
                {'name':'PD制御のみの関節角RMSE','value':baseline['position_rmse_deg'],'unit':'度'},
                {'name':'全区間を完走した合図','value':sum(bool(e['completed']) for e in learned['episodes']),'unit':'/ 7'}]},
        'artifacts':[{'name':name,'kind':kind,'path':str(run/relative)} for name,kind,relative in (
            ('学習と評価','evaluation','evaluation.json'),('学習済みPPO','checkpoint','policy_best.zip'),
            ('保存軌跡の物理再生','evaluation','replay/replay_evaluation.json'),
            ('原本との比較動画一覧','video_manifest','comparison/comparison_manifest.json'),
            ('アプリ用候補','config','exported/library.json')) if (run/relative).is_file()],
        'limitations':['固定した胴体・脚・腰での腕の学習です。歩行や機体のバランス制御は再現していません。',
            '更新回数と環境ステップはこのrunの追加学習分です。親checkpointとの累計とは区別しています。',
            '合図名との対応は仮対応です。原本の並び順はGMR互換という条件付き解釈です。',
            '実機への送信は行っていません。現在姿勢との接続、機体構成、制御権の解除は現地確認が残ります。',
            *limitations],
        'robot_execution_allowed':False}
    project_status(value)
    path=ROOT/'motion_training/runs'/('active_training_status.'+profile+'.json')
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temporary.replace(path)
    if profile=='g1_29_arms14':
        default=path.with_name('active_training_status.json');default.write_bytes(path.read_bytes())
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),required=True)
    parser.add_argument('--assessment',choices=('passed','failed'),default='passed')
    parser.add_argument('--summary')
    args=parser.parse_args()
    print(write(args.run,args.profile,assessment=args.assessment,summary=args.summary))
