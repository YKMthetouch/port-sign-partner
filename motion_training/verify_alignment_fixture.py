"""Verify synthetic alignment and prove its evidence cannot enable live trials.

All negative-test edits go into explicitly synthetic copies. Candidate,
production configuration, labels, captured sources and physics reports are
never changed. No robot SDK, network transport, or robot command is used.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'gesture_lab'))
from custom_motion_registry import RegistryError
from trial_package import select_trial
from physics_model_reference import resolve_physics_model


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def targets_sha(rows):
    return hashlib.sha256(json.dumps(rows, separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verify(fixture, base_manifest):
    fixture, base_manifest = Path(fixture).resolve(), Path(base_manifest).resolve()
    output=fixture/'verification';output.mkdir(exist_ok=False)
    suite_path=fixture/'all/alignment_suite.json';candidate_path=fixture/'all/aligned_library_candidate.json'
    snapshot_path=fixture/'synthetic_rest.json';labels_path=fixture/'fixture_labels.json'
    base=read(base_manifest);suite=read(suite_path);candidate=read(candidate_path);snapshot=read(snapshot_path)
    original_hashes={str(p.relative_to(ROOT)):digest(p) for p in (
        base_manifest,suite_path,candidate_path,snapshot_path,labels_path,
        ROOT/'gesture_lab/config/crane_reference_labels.json',ROOT/'gesture_lab/config/learned_arm_motions.json')}
    if snapshot['source']!='synthetic_fixture' or suite['test_fixture_only'] is not True:
        raise ValueError('This verifier requires explicitly synthetic evidence')
    if not suite['all_alignment_replays_passed'] or not suite['inputs_unchanged']:
        raise ValueError('Alignment incomplete, failed, or inputs changed')
    if candidate.get('onsite_trial_allowed') is not False or candidate.get('benchmark_only') is not True:
        raise ValueError('Synthetic candidate must remain disabled for live trials')
    if len(candidate['motions'])!=7 or len(suite['entries'])!=7:
        raise ValueError('Expected all seven motions')
    rest=snapshot['samples'][-1]['q'];checks=[]
    for entry in candidate['motions']:
        identifier=entry['reference_id'];original_entry=next(e for e in base['motions'] if e['reference_id']==identifier)
        source_path=ROOT/original_entry['artifact_path'];artifact_path=ROOT/entry['artifact_path'];report_path=ROOT/entry['evaluation_report_path']
        for path, expected in ((source_path,original_entry['artifact_sha256']),
                               (artifact_path,entry['artifact_sha256']),
                               (report_path,entry['evaluation_report_sha256'])):
            if digest(path)!=expected:raise ValueError('Input artifact/report hash changed')
            original_hashes[str(path.relative_to(ROOT))]=expected
        source=read(source_path);artifact=read(artifact_path);report=read(report_path)
        if artifact['physics_model']!=source['physics_model'] or report['physics_model']!=source['physics_model']:
            raise ValueError('Alignment used a different physics model')
        resolve_physics_model(artifact['physics_model'],profile='g1_29_arms14')
        alignment=artifact['alignment'];start=alignment['learned_frame_start'];count=alignment['learned_frame_count']
        middle=artifact['frames'][start:start+count]
        if middle!=source['frames'] or targets_sha(middle)!=alignment['learned_frames_sha256']:
            raise ValueError('Learned middle segment changed')
        if not start>0 or start+count>=len(artifact['frames']):raise ValueError('Missing prefix/suffix')
        if artifact['frames'][0]!=rest or artifact['frames'][-1]!=rest or rest==source['frames'][0]:
            raise ValueError('Expected a nontrivial synthetic-rest connection at both ends')
        if report['test_fixture_only'] is not True or artifact['evaluation']['test_fixture_only'] is not True:
            raise ValueError('Synthetic marker lost')
        domains=report['domains'];handoff=report['handoff'];episodes=handoff['episodes']
        if len(domains)!=7 or not all(d['passed'] and d['contact_substeps']==0 for d in domains):
            raise ValueError('Physical aligned replay failed or contacted')
        expected={'normal','initial_positive','initial_negative','cancel_hold','cancel_return_measured_rest','cancel_torque_off'}
        if len(episodes)!=6 or {e['case'] for e in episodes}!=expected:
            raise ValueError('Incomplete handoff hypotheses')
        supported=[e for e in episodes if e['case']!='cancel_torque_off']
        if not all(e['passed_under_this_assumption'] and e['contact_substeps']==0 for e in supported):
            raise ValueError('Supported handoff assumption failed')
        checks.append({'reference_id':identifier,'learned_frames_unchanged':True,'learned_frames_sha256':targets_sha(middle),
                       'prefix_frames':start,'unchanged_learned_frames':count,'suffix_frames':len(artifact['frames'])-start-count,
                       'physics_domains_passed':7,'contact_substeps':sum(d['contact_substeps'] for d in domains),
                       'supported_handoff_cases_passed':5,
                       'torque_off_passed':next(e['passed_under_this_assumption'] for e in episodes if e['case']=='cancel_torque_off'),
                       'same_hand_collision_model':True,'test_fixture_only':True})
    rejections=[]
    def reject(name, labels, suite_file, expected):
        destination=output/(name+'_MUST_NOT_EXIST')
        try:
            select_trial(candidate=candidate_path,suite=suite_file,base_manifest=base_manifest,
                         snapshot=snapshot_path,labels=labels,profile='g1_29_arms14',output=destination,workspace=ROOT)
        except (RegistryError,ValueError) as error:
            message=getattr(error,'code',str(error))
            if expected not in message:raise AssertionError('Unexpected rejection: '+message) from error
            if destination.exists():raise AssertionError('Rejected selection wrote an output package')
            rejections.append({'case':name,'rejected':True,'reason':message,'trial_output_created':False})
        else:
            raise AssertionError('Synthetic evidence unexpectedly selected for onsite trial')
    reject('unreviewed_synthetic_labels',labels_path,suite_path,'Review the seven')
    # Deliberately bypass only the first label-boolean guard in a separate
    # negative fixture. These are not human-reviewed source labels.
    labels=read(labels_path);labels.update(labels_confirmed=True,test_fixture_only=True,
        note='NEGATIVE TEST ONLY: boolean intentionally true to exercise deeper synthetic-evidence rejection; no human review')
    negative_labels=output/'NEGATIVE_TEST_ONLY_labels.json';write_new(negative_labels,labels)
    negative_suite=deepcopy(suite);negative_suite['input_labels_sha256']=digest(negative_labels)
    negative_suite['negative_test_only']=True
    negative_suite_path=output/'NEGATIVE_TEST_ONLY_suite.json';write_new(negative_suite_path,negative_suite)
    reject('synthetic_suite_even_with_label_boolean',negative_labels,negative_suite_path,'onsite_alignment_suite_invalid')
    # Also demonstrate that clearing just the suite marker cannot hide the
    # original snapshot's explicit synthetic source identity.
    marker_changed=deepcopy(negative_suite);marker_changed['test_fixture_only']=False
    changed_path=output/'NEGATIVE_TEST_ONLY_suite_marker_changed.json';write_new(changed_path,marker_changed)
    reject('synthetic_snapshot_even_if_suite_marker_lost',negative_labels,changed_path,'onsite_measured_rest_invalid')
    if any(digest(ROOT/p)!=h for p,h in original_hashes.items()):
        raise ValueError('Original evidence or production source modified during verification')
    result={'format':'g1_synthetic_alignment_verification/v1','profile':'g1_29_arms14','test_fixture_only':True,
            'all_learned_middle_segments_unchanged':True,'all_physics_domains_passed':True,
            'same_hand_collision_model':True,'checks':checks,'trial_selection_negative_checks':rejections,
            'original_hashes_unchanged':True,'original_hashes':original_hashes,
            'robot_commands_sent':False,'hardware_verified':False,'onsite_trial_allowed':False,
            'scope':'Synthetic rest differs by +0.12rad on both shoulder-pitch joints. No measurement or physical approval.'}
    write_new(output/'verification.json',result)
    return result


def no_network(event,args):
    if event in ('socket.connect','socket.bind','socket.getaddrinfo','socket.sendto'):
        raise RuntimeError('Networking prohibited in synthetic alignment verification')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,required=True);parser.add_argument('--base-manifest',type=Path,required=True)
    args=parser.parse_args();sys.addaudithook(no_network)
    result=verify(args.fixture,args.base_manifest)
    print(json.dumps({'clips_verified':len(result['checks']),'selection_rejections':result['trial_selection_negative_checks'],
                      'robot_commands_sent':False,'onsite_trial_allowed':False}),flush=True)
