"""Hash-bound physics-trained arm artifacts; no robot or model execution."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import threading
import time

from custom_motion_registry import RegistryError
from intent_commands import COMMAND_CATALOG
from learned_arm_backend import validate_trajectory,FADE_SECONDS,SETTLE_SECONDS
from learned_arm_contract import ContractError,get_profile

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent
SHA=re.compile(r'[0-9a-f]{64}\Z')


def _read_bytes(path,limit):
    try:
        if not path.is_file() or path.stat().st_size>limit:
            raise RegistryError('artifact_missing_or_oversized')
        with path.open('rb') as stream:
            raw=stream.read(limit+1)
        if len(raw)>limit:raise RegistryError('artifact_missing_or_oversized')
        return raw
    except OSError as error:
        raise RegistryError('artifact_unreadable') from error


def _parse_object(raw):
    try:
        def nonfinite(value):raise ValueError('Nonfinite JSON number')
        value=json.loads(raw.decode('utf-8-sig'),parse_constant=nonfinite)
    except (ValueError,OSError,UnicodeError) as error:
        raise RegistryError('artifact_invalid_json') from error
    if not isinstance(value,dict):raise RegistryError('artifact_not_object')
    return value


def _read_object(path,limit=32*1024*1024):
    return _parse_object(_read_bytes(path,limit))


class LearnedArmRegistry:
    def __init__(self,manifest=None,*,profile='g1_29_arms14',labels_path=None,workspace=WORKSPACE):
        self.workspace=Path(workspace).resolve()
        self.manifest=Path(manifest or ROOT/'config/learned_arm_motions.json').resolve()
        self.labels_path=Path(labels_path or ROOT/'config/crane_reference_labels.json').resolve()
        self.profile=get_profile(profile).name
        self._cache_lock=threading.Lock()
        self._snapshot_cache=None
        self._cache_generation=0
        # Initial validation occurs before the runtime control loop starts.
        self.refresh_snapshot(idle_confirmed=True)

    def _path(self,path,sha):
        if not isinstance(path,str) or not path or not isinstance(sha,str) or not SHA.fullmatch(sha):
            raise RegistryError('invalid_artifact_reference')
        resolved=(self.workspace/path).resolve()
        if not resolved.is_relative_to(self.workspace):raise RegistryError('artifact_outside_workspace')
        if not resolved.is_file():raise RegistryError('artifact_missing')
        if resolved.stat().st_size>512*1024*1024:raise RegistryError('artifact_oversized')
        return resolved

    def _file(self,path,sha):
        resolved=self._path(path,sha)
        hasher=hashlib.sha256()
        count=0
        with resolved.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):
                count+=len(chunk)
                if count>512*1024*1024:raise RegistryError('artifact_oversized')
                hasher.update(chunk)
        digest=hasher.hexdigest()
        if digest!=sha:raise RegistryError('artifact_hash_mismatch')
        return resolved

    def _hashed_object(self,path,sha):
        resolved=self._path(path,sha)
        raw=_read_bytes(resolved,32*1024*1024)
        if hashlib.sha256(raw).hexdigest()!=sha:raise RegistryError('artifact_hash_mismatch')
        # Hash and parse the same bytes. Never reopen an executable trajectory
        # after its identity has been validated.
        return resolved,_parse_object(raw)

    def _labels(self):
        value=_read_object(self.labels_path,65536)
        # The camera and playback share this mapping. Capture names remain
        # explicit, including when their semantic labels are only hypotheses.
        mapping=value.get('labels',value.get('assignments',value.get('mapping')))
        if not isinstance(mapping,dict):raise RegistryError('reference_labels_missing')
        normalized={}
        for reference,entry in mapping.items():
            intent=entry.get('intent') if isinstance(entry,dict) else entry
            if intent not in COMMAND_CATALOG:raise RegistryError('invalid_reference_intent')
            normalized[reference]=intent
        if len(set(normalized.values()))!=len(normalized):raise RegistryError('duplicate_reference_intent')
        return normalized,value.get('labels_confirmed') is True

    def _resolve_loaded(self,intent,*,require_label_confirmation=False):
        if intent not in COMMAND_CATALOG:raise RegistryError('unsupported_intent')
        labels,confirmed=self._labels()
        references=[key for key,value in labels.items() if value==intent]
        if len(references)!=1:raise RegistryError('reference_unassigned')
        if require_label_confirmation and not confirmed:raise RegistryError('reference_labels_need_onsite_review')
        manifest=_read_object(self.manifest,2*1024*1024)
        if manifest.get('format')!='learned_arm_library/v1' or not isinstance(manifest.get('motions'),list):
            raise RegistryError('invalid_learned_library')
        if require_label_confirmation and (manifest.get('benchmark_only') is True
                or manifest.get('onsite_trial_allowed') is not True):
            raise RegistryError('library_not_selected_for_onsite_trial')
        matches=[m for m in manifest['motions'] if isinstance(m,dict)
                 and m.get('reference_id')==references[0] and m.get('profile')==self.profile]
        if len(matches)!=1:raise RegistryError('trained_motion_not_available')
        entry=matches[0]
        artifact_path,artifact=self._hashed_object(entry.get('artifact_path'),entry.get('artifact_sha256'))
        try:
            profile,frames=validate_trajectory(artifact)
        except (ContractError,TypeError) as error:
            raise RegistryError('trained_target_contract_invalid') from error
        if profile.name!=self.profile:raise RegistryError('profile_mismatch')
        provenance=artifact.get('provenance',{})
        if not isinstance(provenance,dict):raise RegistryError('training_provenance_mismatch')
        for name in ('source_archive','checkpoint'):
            expected=entry.get(name+'_sha256')
            self._file(entry.get(name+'_path'),expected)
            if provenance.get(name+'_sha256')!=expected:raise RegistryError('training_provenance_mismatch')
        evaluation=artifact.get('evaluation',{})
        if not isinstance(evaluation,dict) or evaluation.get('physics_replay_passed') is not True:
            raise RegistryError('physics_replay_not_passed')
        # A trained policy alone is insufficient: the exact exported target
        # sequence and controller must have been replayed through physics.
        report_sha=entry.get('evaluation_report_sha256')
        if provenance.get('evaluation_report_sha256')!=report_sha:
            raise RegistryError('training_provenance_mismatch')
        _,report=self._hashed_object(entry.get('evaluation_report_path'),report_sha)
        if report.get('format')!='learned_arm_replay_evaluation/v1' or report.get('passed') is not True:
            raise RegistryError('physics_report_not_passed')
        if report.get('profile')!=self.profile or report.get('reference_id')!=references[0]:
            raise RegistryError('physics_report_identity_mismatch')
        if report.get('targets_sha256')!=hashlib.sha256(json.dumps(artifact['frames'],separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest():
            raise RegistryError('physics_report_targets_mismatch')
        trial_evidence={}
        if require_label_confirmation:
            from onsite_trial_contract import verify_trial
            trial_evidence=verify_trial(self,manifest,entry,artifact,report,_read_bytes(self.labels_path,65536))
        binding={'backend':'learned_arm','intent':intent,'reference_id':references[0],
            'profile':self.profile,'artifact_path':str(artifact_path),
            'artifact_sha256':entry['artifact_sha256'],'training_run_id':entry.get('training_run_id'),
            'duration_seconds':(len(frames)-1)/50+1.5+SETTLE_SECONDS+FADE_SECONDS,'label_assignment_confirmed':confirmed,
            'simulation_validated':True,'hardware_verified':False,'physical_motion_completed':False,
            'source_archive_sha256':entry['source_archive_sha256'],
            'benchmark_only':manifest.get('benchmark_only') is True,
            'onsite_trial_allowed':manifest.get('onsite_trial_allowed') is True and manifest.get('benchmark_only') is not True,
            **trial_evidence}
        return binding,artifact

    def resolve(self,intent,*,require_label_confirmation=False):
        # Fresh checks are mandatory at prepare/start; the UI cache is not
        # an execution authorization and is intentionally not consulted here.
        binding,_=self._resolve_loaded(intent,require_label_confirmation=require_label_confirmation)
        return binding

    def load(self,intent,*,require_label_confirmation=False):
        binding,artifact=self._resolve_loaded(intent,require_label_confirmation=require_label_confirmation)
        return deepcopy(binding),deepcopy(artifact)

    def refresh_snapshot(self,*,idle_confirmed=False):
        """Explicit blocking refresh, only before/while the application is idle.

        The owner must hold its workflow lock while confirming idleness, or
        run this before starting its control loop. Polling snapshots do no IO.
        This refresh does not change the fresh checks used for execution.
        """
        if idle_confirmed is not True:raise RegistryError('registry_refresh_requires_idle')
        bindings=[]
        for intent,info in COMMAND_CATALOG.items():
            try:
                binding=self.resolve(intent)
                bindings.append({'intent':intent,'label_ja':info['label_ja'],'available':True,
                    'reason':None,**binding})
            except (RegistryError,OSError,ValueError) as error:
                bindings.append({'intent':intent,'label_ja':info['label_ja'],'available':False,
                    'reason':getattr(error,'code','library_unreadable'),'profile':self.profile})
        snapshot={'format':'custom_motion_registry/v1','backend':'learned_arm','profile':self.profile,
            'bindings':deepcopy(bindings),'raw_capture_execution_allowed':False,
            'builtin_fallback_used':False,'available_count':sum(x['available'] for x in bindings),
            'cache_only':True,'execution_revalidates_artifacts':True,
            'cache_created_at_monotonic':time.monotonic()}
        with self._cache_lock:
            self._cache_generation+=1
            snapshot['cache_generation']=self._cache_generation
            self._snapshot_cache=snapshot
        return self.snapshot()

    def snapshot(self):
        """Read-only display snapshot: no disk reads, hashing, or validation."""
        with self._cache_lock:return deepcopy(self._snapshot_cache)
