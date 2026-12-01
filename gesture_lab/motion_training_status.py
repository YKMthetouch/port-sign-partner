"""Read and project the local training status; no process/device side effects."""
from __future__ import annotations
from datetime import datetime
import json
import math
from pathlib import Path
import re

STATUS_PATH = Path(__file__).resolve().parent.parent/'motion_training/runs/active_training_status.json'
MAX_BYTES = 256 * 1024
MAX_SAFE_INTEGER = 2**53-1
STATES = frozenset({'not_started','preparing','running','completed','failed'})
EVALUATIONS = frozenset({'not_run','running','passed','failed'})


def empty_status():
    return {'format':'motion_training_status/v1', 'status':'not_started', 'training_performed':False,
            'robot_execution_allowed':False, 'objective':'学習処理はまだ開始されていません。',
            'algorithm':None, 'run_id':None, 'updated_at_utc':None,
            'simulation':{'engine':None,'base_mode':'unknown','gravity_enabled':None},
            'progress':{'completed_updates':0,'planned_updates':None,'environment_steps':0,'elapsed_seconds':None},
            'evaluation':{'status':'not_run','summary':'評価はまだ実施されていません。','metrics':[]},
            'artifacts':[], 'limitations':['この表示は学習記録の読み取り専用です。実機への送信は行いません。']}


def _text(value, limit=2000, nullable=False):
    if nullable and value is None:
        return None
    if type(value) is not str or len(value)>limit or '\x00' in value:
        raise ValueError('invalid_text')
    return value


def _number(value, *, count=False):
    if value is None:
        return None
    if count:
        if type(value) is not int or not 0 <= value <= MAX_SAFE_INTEGER:
            raise ValueError('invalid_count')
    elif type(value) not in (int,float) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid_duration')
    return value


def _enum(value, choices):
    if type(value) is not str or value not in choices:
        raise ValueError('invalid_enum')
    return value


def _mapping(value):
    if type(value) is not dict:
        raise ValueError('invalid_object')
    return value


def _list(value, limit):
    if type(value) is not list or len(value)>limit:
        raise ValueError('invalid_list')
    return value


def project_status(value):
    """Expose only documented display fields, regardless of additional file data."""
    value = _mapping(value)
    if value.get('format')!='motion_training_status/v1' or type(value.get('training_performed')) is not bool:
        raise ValueError('invalid_format')
    timestamp = _text(value.get('updated_at_utc'),80,nullable=True)
    if timestamp is not None:
        parsed = datetime.fromisoformat(timestamp.replace('Z','+00:00'))
        if parsed.tzinfo is None or 'T' not in timestamp or re.search(r'(?:Z|[+-]\d{2}:\d{2})$', timestamp) is None:
            raise ValueError('invalid_timestamp')
    simulation = _mapping(value.get('simulation'))
    gravity = simulation.get('gravity_enabled')
    if gravity is not None and type(gravity) is not bool:
        raise ValueError('invalid_gravity')
    progress = _mapping(value.get('progress'))
    evaluation = _mapping(value.get('evaluation'))
    metrics = []
    for metric in _list(evaluation.get('metrics'),50):
        metric = _mapping(metric)
        number = metric.get('value')
        if number is not None and (type(number) not in (int,float) or not math.isfinite(number)):
            raise ValueError('invalid_metric')
        metrics.append({'name':_text(metric.get('name'),160),'value':number,'unit':_text(metric.get('unit'),80)})
    artifacts = []
    for artifact in _list(value.get('artifacts'),100):
        artifact = _mapping(artifact)
        artifacts.append({'name':_text(artifact.get('name'),300),'kind':_text(artifact.get('kind'),100),
                          'path':_text(artifact.get('path'),1500,nullable=True)})
    return {'format':'motion_training_status/v1', 'status':_enum(value.get('status'),STATES),
            'training_performed':value['training_performed'], 'robot_execution_allowed':False,
            'objective':_text(value.get('objective')), 'algorithm':_text(value.get('algorithm'),200,nullable=True),
            'run_id':_text(value.get('run_id'),300,nullable=True), 'updated_at_utc':timestamp,
            'simulation':{'engine':_text(simulation.get('engine'),200,nullable=True),
                          'base_mode':_enum(simulation.get('base_mode'),{'fixed','floating','unknown'}),
                          'gravity_enabled':gravity},
            'progress':{'completed_updates':_number(progress.get('completed_updates'),count=True),
                        'planned_updates':_number(progress.get('planned_updates'),count=True),
                        'environment_steps':_number(progress.get('environment_steps'),count=True),
                        'elapsed_seconds':_number(progress.get('elapsed_seconds'))},
            'evaluation':{'status':_enum(evaluation.get('status'),EVALUATIONS),
                          'summary':_text(evaluation.get('summary')),'metrics':metrics},
            'artifacts':artifacts,'limitations':[_text(item) for item in _list(value.get('limitations'),30)]}


def _pairs(items):
    result = {}
    for key,value in items:
        if key in result:
            raise ValueError('duplicate_field')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('nonfinite_json')


def _failed(code):
    status = empty_status()
    status.update(status='failed',objective='学習状況ファイルを読み取れませんでした。',error_code=code)
    status['progress'] = {key:None for key in status['progress']}
    status['evaluation']['summary'] = '読み取りエラーのため、学習結果・評価結果は表示できません。'
    status['limitations'] = ['学習更新の有無は、このファイルから確認できません。学習プロセス自体の停止や失敗を判定したものではありません。',
                              'この表示は読み取り専用です。実機への送信は行いません。']
    return status


def read_training_status(path=None,*,profile=None):
    """Missing files are not_started; malformed/unreadable files are display errors.

    Error text is fixed. Raw exceptions, arbitrary unknown fields, and source
    file contents never enter the response. The trainer writes files atomically.
    """
    if profile is not None and profile not in ('g1_29_arms14','g1_23_arms10'):
        return _failed('unsupported_profile')
    target = (Path(path) if path is not None else
        STATUS_PATH.with_name('active_training_status.'+profile+'.json') if profile else STATUS_PATH)
    try:
        with target.open('rb') as stream:
            raw = stream.read(MAX_BYTES+1)
    except FileNotFoundError:
        return empty_status()
    except OSError:
        return _failed('status_unreadable')
    if len(raw)>MAX_BYTES:
        return _failed('status_too_large')
    try:
        value = json.loads(raw.decode('utf-8-sig'),object_pairs_hook=_pairs,parse_constant=_constant)
        return project_status(value)
    except (ValueError,TypeError,KeyError,OverflowError,RecursionError):
        return _failed('status_invalid')
