"""Temporary synthetic provenance fixtures, never production motion artifacts."""
import hashlib
import json
from pathlib import Path
from test_learned_arm_backend import fixture


def build_library(directory,*,workspace=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    workspace=Path(workspace or directory).resolve()
    def write(name,raw):
        path=directory/name
        if isinstance(raw,dict):raw=json.dumps(raw,ensure_ascii=False).encode('utf-8')
        path.write_bytes(raw)
        return str(path.resolve().relative_to(workspace)),hashlib.sha256(raw).hexdigest()
    source,source_sha=write('source.fixture',b'explicit synthetic test capture')
    checkpoint,checkpoint_sha=write('checkpoint.fixture',b'explicit synthetic test checkpoint')
    artifact=fixture();reference='2611280005_3'
    report={'format':'learned_arm_replay_evaluation/v1','passed':True,'profile':artifact['profile'],
        'reference_id':reference,'test_fixture_only':True,
        'targets_sha256':hashlib.sha256(json.dumps(artifact['frames'],separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()}
    report_path,report_sha=write('evaluation.json',report)
    artifact['provenance']={'source_archive_sha256':source_sha,'checkpoint_sha256':checkpoint_sha,
        'evaluation_report_sha256':report_sha}
    artifact['evaluation']={'physics_replay_passed':True,'test_fixture_only':True}
    artifact_path,artifact_sha=write('trajectory.json',artifact)
    manifest={'format':'learned_arm_library/v1','motions':[{'reference_id':reference,'profile':artifact['profile'],
        'artifact_path':artifact_path,'artifact_sha256':artifact_sha,
        'source_archive_path':source,'source_archive_sha256':source_sha,
        'checkpoint_path':checkpoint,'checkpoint_sha256':checkpoint_sha,
        'evaluation_report_path':report_path,'evaluation_report_sha256':report_sha,
        'training_run_id':'explicit_synthetic_test_fixture'}]}
    write('library.json',manifest)
    write('labels.json',{'labels':{reference:'HOIST_UP'},'labels_confirmed':False})
    return directory/'library.json',directory/'labels.json',manifest
