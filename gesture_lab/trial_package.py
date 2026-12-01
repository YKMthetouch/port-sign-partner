"""Select separately reviewed, measured-rest candidates for supervised trials.

Offline file operation only. Does not open DDS, change original artifacts,
confirm labels on behalf of an operator, or claim physical readiness.
"""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from learned_arm_registry import LearnedArmRegistry,_read_bytes,_parse_object
from intent_commands import COMMAND_CATALOG
from onsite_trial_contract import verify_trial


def read_once(path,limit=2*1024*1024):
    raw=_read_bytes(Path(path),limit)
    return _parse_object(raw),hashlib.sha256(raw).hexdigest(),raw


def select_trial(*,candidate,suite,base_manifest,snapshot,labels,profile,output,workspace=None):
    candidate=Path(candidate).resolve();suite=Path(suite).resolve()
    base_manifest=Path(base_manifest).resolve();snapshot=Path(snapshot).resolve()
    labels=Path(labels).resolve();output=Path(output).resolve()
    registry=LearnedArmRegistry(candidate,profile=profile,labels_path=labels,**({'workspace':workspace} if workspace else {}))
    root=registry.workspace
    for path in (candidate,suite,base_manifest,snapshot,labels,output):
        if not path.is_relative_to(root):raise ValueError('Trial files must remain in the workspace')
    if output.exists():raise ValueError('Use a new output directory; previous trial selections are never overwritten')
    library,library_sha,_=read_once(candidate)
    label_data,labels_sha,labels_raw=read_once(labels,65536)
    if label_data.get('labels_confirmed') is not True:
        raise ValueError('Review the seven source-to-signal labels before alignment; this tool does not confirm them')
    suite_data,suite_sha,_=read_once(suite)
    _,base_sha,_=read_once(base_manifest)
    _,rest_sha,_=read_once(snapshot)
    selection={'format':'g1_supervised_trial_selection/v1','profile':profile,
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'supervised_trial_only':True,
        'labels_sha256':labels_sha,'alignment_suite_path':suite.relative_to(root).as_posix(),
        'alignment_suite_sha256':suite_sha,'base_manifest_path':base_manifest.relative_to(root).as_posix(),
        'base_manifest_sha256':base_sha,'rest_snapshot_path':snapshot.relative_to(root).as_posix(),
        'rest_snapshot_sha256':rest_sha,'candidate_path':candidate.relative_to(root).as_posix(),
        'candidate_sha256':library_sha,'hardware_verified':False,'robot_commands_sent':False}
    selected=deepcopy(library)
    selected.update(benchmark_only=False,onsite_trial_allowed=True,supervised_trial_only=True,
        robot_execution_approved=False,hardware_verified=False,live_ready=False,trial_selection=selection)
    checked=[]
    for intent in COMMAND_CATALOG:
        binding,artifact=registry.load(intent)
        entries=[row for row in selected['motions'] if row.get('reference_id')==binding['reference_id'] and row.get('profile')==profile]
        if len(entries)!=1:raise ValueError('Trial must have exactly one candidate per sign')
        entry=entries[0]
        _,report=registry._hashed_object(entry['evaluation_report_path'],entry['evaluation_report_sha256'])
        evidence=verify_trial(registry,selected,entry,artifact,report,labels_raw)
        checked.append({'intent':intent,'reference_id':binding['reference_id'],'artifact_sha256':binding['artifact_sha256'],**evidence})
    # Any edits during validation require a fresh run with consistent inputs.
    for path,expected in ((candidate,library_sha),(suite,suite_sha),(base_manifest,base_sha),(snapshot,rest_sha),(labels,labels_sha)):
        if read_once(path)[1]!=expected:raise ValueError('Trial inputs changed during validation')
    output.mkdir(parents=True)
    (output/'labels.json').write_bytes(labels_raw)
    (output/'library.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    result={'format':'g1_supervised_trial_package/v1','created_at_utc':selection['created_at_utc'],
        'profile':profile,'selection_created':True,'offline_evidence_checked':checked,
        'source_files_unchanged':True,'robot_commands_sent':False,'hardware_verified':False,'live_ready':False,
        'all_handoff_hypotheses_passed':suite_data.get('all_handoff_hypotheses_passed') is True,
        'remaining_onsite_checks':['Current stationary pose and controller state must match before every start.',
            'Installed balance firmware, arm ownership handoff and physical return require supervised observation.',
            'Camera/microphone recognition and G1 sensor coverage require venue checks.'],
        'note':'This selects a supervised trial; it is not manufacturer certification or a report of physical success.'}
    (output/'selection_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','suite','base-manifest','snapshot','labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),required=True)
    args=parser.parse_args()
    result=select_trial(candidate=args.candidate,suite=args.suite,base_manifest=args.base_manifest,
        snapshot=args.snapshot,labels=args.labels,profile=args.profile,output=args.output)
    print(json.dumps({'selection_created':result['selection_created'],'live_ready':False,
        'robot_commands_sent':False,'output':str(args.output)},ensure_ascii=False))


if __name__=='__main__':main()
