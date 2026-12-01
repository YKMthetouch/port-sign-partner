"""Summarize a closed PC arm-telemetry JSONL without importing an SDK.

Accepted output means the transport accepted a write, not that G1 received it
or completed a movement. Optional measurements stay unknown when absent.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from learned_arm_contract import get_profile, ContractError

MAX_BYTES = 1024 * 1024 * 1024
MAX_LINE_BYTES = 128 * 1024
TERMINAL = {'completed_unverified', 'cancelled_unverified', 'failed_unverified'}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError('Nonfinite JSON value')


class Metric:
    def __init__(self, units):
        self.units, self.count, self.total, self.maximum = units, 0, 0., None

    def add(self, value):
        self.count += 1
        self.total += value
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def result(self):
        return {'units': self.units, 'samples': self.count,
                'mean': self.total / self.count if self.count else None,
                'max': self.maximum, 'status': 'observed' if self.count else 'unknown'}


def review_log(path):
    path = Path(path)
    issues, warnings = [], []
    issue_count = 0

    def issue(code, line=None):
        nonlocal issue_count
        issue_count += 1
        if len(issues) < 30:
            issues.append({'code': code, 'line': line})

    metrics = {name: Metric(unit) for name, unit in (
        ('all_accepted_intervals', 's'), ('within_trial_intervals', 's'),
        ('q_target_abs_error', 'rad'), ('dq_abs', 'rad/s'), ('tau_est_abs', 'N*m'),
        ('imu_rpy_abs', 'rad'), ('imu_gyro_abs', 'rad/s'), ('lower_body_dq_abs', 'rad/s'),
        ('state_age_at_acceptance', 's'), ('body_state_age_at_acceptance', 's'))}
    missing = {name: 0 for name in ('target_q', 'q', 'dq', 'tau_est', 'imu_rpy', 'imu_gyro', 'lower_body_dq')}
    header = footer = profile = previous = last = None
    header_count = footer_count = accepted = 0
    zero_count = skipped_trial_boundaries = 0
    phases, references, sources = {}, set(), set()
    digest = hashlib.sha256()
    total_bytes = line_count = 0
    file_changed = False
    initial_size = None

    def vector(row, key, length, line):
        value = row.get(key)
        if value is None:
            missing[key] += 1
            return None
        if not isinstance(value, list) or len(value) != length or any(not finite(x) for x in value):
            issue('invalid_' + key, line)
            return None
        return value

    with path.open('rb') as handle:
        initial = os.fstat(handle.fileno())
        initial_size = initial.st_size
        if initial_size > MAX_BYTES:
            raise ValueError('Log exceeds the 1 GiB review limit')
        while True:
            raw = handle.readline(MAX_LINE_BYTES + 1)
            if not raw:
                break
            total_bytes += len(raw)
            line_count += 1
            digest.update(raw)
            if len(raw) > MAX_LINE_BYTES or total_bytes > MAX_BYTES:
                issue('record_or_file_size_limit', line_count)
                break
            if not raw.endswith(b'\n'):
                issue('unterminated_record', line_count)
            try:
                row = json.loads(raw.decode('utf-8'), object_pairs_hook=strict_object,
                                 parse_constant=reject_constant)
                if not isinstance(row, dict):
                    raise ValueError('Object required')
            except (ValueError, UnicodeError, RecursionError):
                issue('invalid_json_record', line_count)
                previous = None  # Do not bridge missing output with a plausible period.
                continue
            kind = row.get('type')
            if footer is not None:
                issue('record_after_footer', line_count)
            if row.get('physical_motion_completed') is True:
                issue('unexpected_physical_completion_claim', line_count)
            if kind == 'header':
                header_count += 1
                if line_count != 1 or header_count != 1:
                    issue('header_not_unique_first_record', line_count)
                if header is None:
                    header = row
                    if row.get('format') != 'g1_arm_telemetry/v1':
                        issue('unknown_header_format', line_count)
                    if row.get('mode') not in ('mock', 'live'):
                        issue('invalid_header_mode', line_count)
                    if row.get('physical_motion_completed') is not False:
                        issue('invalid_header_completion_flag', line_count)
                    try:
                        profile = get_profile(row.get('profile'))
                    except ContractError:
                        issue('invalid_header_profile', line_count)
                continue
            if kind == 'footer':
                footer_count += 1
                if footer_count != 1:
                    issue('duplicate_footer', line_count)
                footer = row
                if not finite(row.get('at')) or row['at'] < 0:
                    issue('invalid_footer_time', line_count)
                elif last is not None and finite(last.get('at')) and row['at'] < last['at']:
                    issue('footer_precedes_last_output', line_count)
                if type(row.get('dropped_records')) is not int or row['dropped_records'] < 0:
                    issue('invalid_drop_count', line_count)
                continue
            if kind != 'accepted_output':
                issue('unknown_record_type', line_count)
                previous = None
                continue
            accepted += 1
            last = row
            if header is None:
                issue('output_before_header', line_count)
            elif row.get('mode') != header.get('mode'):
                issue('output_mode_mismatch', line_count)
            at = row.get('at')
            if not finite(at) or at < 0:
                issue('invalid_output_time', line_count)
            elif previous is not None and finite(previous.get('at')):
                interval = at - previous['at']
                if interval < 0:
                    issue('output_time_moved_backwards', line_count)
                else:
                    metrics['all_accepted_intervals'].add(interval)
                    boundary = (previous.get('phase') in TERMINAL or
                                previous.get('reference_id') != row.get('reference_id') or
                                previous.get('artifact_sha256') != row.get('artifact_sha256'))
                    if boundary:
                        skipped_trial_boundaries += 1
                    else:
                        metrics['within_trial_intervals'].add(interval)
            weight = row.get('weight')
            if not finite(weight) or not 0 <= weight <= 1:
                issue('invalid_output_weight', line_count)
            elif weight == 0:
                zero_count += 1
            phase = row.get('phase')
            if not isinstance(phase, str) or not phase or len(phase) > 100:
                issue('invalid_phase', line_count)
            else:
                phases[phase] = phases.get(phase, 0) + 1
            reference = row.get('reference_id')
            if isinstance(reference, str) and len(reference) <= 200:
                references.add(reference)
            for key in ('source', 'body_observation_source'):
                source = row.get(key)
                if isinstance(source, str) and len(source) <= 100:
                    sources.add(source)
                    if header and header.get('mode') == 'live' and 'mock' in source.lower():
                        issue('mock_observation_in_live_log', line_count)
            if profile:
                n = len(profile.joint_names)
                values = {key: vector(row, key, count, line_count) for key, count in (
                    ('target_q', n), ('q', n), ('dq', n), ('tau_est', n),
                    ('imu_rpy', 3), ('imu_gyro', 3), ('lower_body_dq', 12))}
                if values['target_q'] is not None and values['q'] is not None:
                    metrics['q_target_abs_error'].add(max(abs(a-b) for a, b in zip(values['q'], values['target_q'])))
                for key in ('dq', 'tau_est', 'imu_rpy', 'imu_gyro', 'lower_body_dq'):
                    if values[key] is not None:
                        metrics[key + '_abs'].add(max(abs(x) for x in values[key]))
            for field, metric in (('state_received_at', 'state_age_at_acceptance'),
                                  ('body_state_received_at', 'body_state_age_at_acceptance')):
                timestamp = row.get(field)
                if timestamp is not None:
                    if (field == 'body_state_received_at' and finite(timestamp) and
                            finite(at) and timestamp > at):
                        if 'body_observation_after_acceptance' not in warnings:
                            warnings.append('body_observation_after_acceptance')
                    elif not finite(timestamp) or not finite(at) or timestamp < 0 or timestamp > at:
                        issue('invalid_' + field, line_count)
                    else:
                        metrics[metric].add(at-timestamp)
            previous = row
        final = os.fstat(handle.fileno())
        file_changed = initial.st_size != final.st_size or initial.st_mtime_ns != final.st_mtime_ns
    if file_changed:
        issue('file_changed_during_review')
    if header_count == 0:
        issue('missing_header')
    missing_footer = footer_count == 0
    dropped = footer.get('dropped_records') if footer is not None else None
    if type(dropped) is not int or dropped < 0:
        dropped = None
    if missing_footer:
        warnings.append('missing_footer_closure_and_drop_count_unknown')
    if dropped:
        warnings.append('recorder_dropped_records')
    if not accepted:
        warnings.append('no_accepted_output')
    status = 'invalid' if issue_count else ('incomplete' if missing_footer else ('closed_with_drops' if dropped else 'closed'))
    last_zero = None
    if last is not None and finite(last.get('weight')) and 0 <= last['weight'] <= 1:
        last_zero = last['weight'] == 0
    final_zero = last_zero if status == 'closed' else None
    if accepted and last_zero is not True:
        warnings.append('last_recorded_output_is_not_verified_weight_zero')
    mode = header.get('mode') if header else None
    return {'format': 'g1_arm_log_review/v1', 'path': str(path.resolve()),
        'file_sha256': digest.hexdigest(), 'bytes_reviewed': total_bytes, 'file_size_at_start': initial_size,
        'line_count': line_count, 'log_status': status, 'mode': mode,
        'profile': header.get('profile') if header else None,
        'clock': header.get('clock') if header else None,
        'measurement_source': 'mock_transport_fixture' if mode == 'mock' else ('live_log_observations' if mode == 'live' else 'unknown'),
        'simulation_is_transport_fixture': mode == 'mock', 'observed_sources': sorted(sources),
        'header_count': header_count, 'footer_count': footer_count, 'missing_footer': missing_footer,
        'dropped_records': dropped, 'accepted_output_records': accepted,
        'recorded_zero_weight_acceptances': zero_count,
        'last_recorded_accepted_weight_zero': last_zero,
        'final_weight_zero_acceptance': final_zero,
        'last_recorded_phase': last.get('phase') if last else None,
        'intervals_excluded_as_trial_boundaries': skipped_trial_boundaries,
        'phase_counts': phases, 'reference_ids': sorted(references),
        'metrics': {key: value.result() for key, value in metrics.items()},
        'missing_measurement_records': missing,
        'issue_count': issue_count, 'issues': issues, 'warnings': warnings,
        'physical_motion_completed': False, 'robot_receipt_confirmed': False,
        'notes': ['Transport acceptance is not robot receipt or physical completion.',
            'q-target error compares the latest recorded observation with the newly accepted command; this is not time-aligned response error.',
            'Vector metrics report the largest absolute component per recorded output. tau_est is estimated torque.',
            'Within-trial intervals exclude an edge after a terminal phase or a changed reference/artifact. All intervals remain separately visible.',
            'Missing or dropped measurements do not become zero; maxima cover recorded samples only, not unrecorded physics substeps.',
            'Rejected transport writes are not present in accepted_output records; their count cannot be inferred here.',
            'No safety or threshold pass is inferred.']}


def text_summary(result):
    def value(number, scale=1):
        return 'unknown（欠測）' if number is None else f'{number * scale:.4g}'
    def truth(flag):
        return 'unknown（記録不足）' if flag is None else ('あり' if flag else 'なし')
    m = result['metrics']
    lines = [f"ログ: {result['log_status']} / {result['mode']} / {result['profile']}",
        '観測元: ' + ('模擬 transport fixture（実機データではありません）' if result['simulation_is_transport_fixture'] else result['measurement_source']),
        f"受理記録: {result['accepted_output_records']} 件、drop: {value(result['dropped_records'])}、footer欠落: {result['missing_footer']}",
        f"試験内の受理周期 mean/max: {value(m['within_trial_intervals']['mean'], 1000)} / {value(m['within_trial_intervals']['max'], 1000)} ms",
        f"全受理間隔 mean/max: {value(m['all_accepted_intervals']['mean'], 1000)} / {value(m['all_accepted_intervals']['max'], 1000)} ms",
        f"記録時の q-target 最大差: {value(m['q_target_abs_error']['max'])} rad（指令応答の時間整合なし）",
        f"最大 |dq|: {value(m['dq_abs']['max'])} rad/s、最大 |tau_est|: {value(m['tau_est_abs']['max'])} N*m",
        f"最大 |IMU RPY|: {value(m['imu_rpy_abs']['max'])} rad、|IMU gyro|: {value(m['imu_gyro_abs']['max'])} rad/s、|脚dq|: {value(m['lower_body_dq_abs']['max'])} rad/s",
        f"最後の記録が weight=0 受理: {truth(result['last_recorded_accepted_weight_zero'])}",
        f"欠落なしの閉じたログで最終 weight=0 を確認: {truth(result['final_weight_zero_acceptance'])}",
        '実動作完了: 未確認（physical_motion_completed=false）。受理は機体到達・安全合格の証明ではありません。']
    if result['issue_count'] or result['warnings']:
        lines.append('記録上の注意: ' + ', '.join([i['code'] for i in result['issues']] + result['warnings']))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--json', action='store_true', help='Print structured JSON instead of the concise summary')
    parser.add_argument('--output', type=Path, help='Save JSON to a new file; existing files are never overwritten')
    args = parser.parse_args(argv)
    try:
        result = review_log(args.log)
        raw = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf8') as handle:
                handle.write(raw)
        print(raw if args.json else text_summary(result))
        return 0 if result['log_status'] == 'closed' else 1
    except (OSError, ValueError) as error:
        print(json.dumps({'format': 'g1_arm_log_review_error/v1', 'error': str(error),
                          'physical_motion_completed': False}, ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
