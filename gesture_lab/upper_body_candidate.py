"""Offline-only arm14 + measured fixed waist candidate, with no serializer.

The default pinned arm7 pattern selects arms15..28 and waist12..14 at PD60/1.5.
The explicit XR-style hybrid changes only waist gains to 300/3; the trained
arms remain 60/1.5. This hybrid is not the complete official XR controller.
This candidate holds an independently measured waist baseline, not zero and
not the changing waist observations. Firmware ownership/holding semantics are
unverified; this is not a proven hardware fix or an application execution path.
"""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math

from learned_arm_contract import build_packet, validate_packet, get_profile, ContractError, CONTRACT, TOPIC

PROFILE = 'g1_29_arms14'
FORMAT = 'g1_upper_body_offline_candidate/v1'
CANDIDATE_CONTRACT = 'offline_upper_body_candidate/v1'
WAIST = (12, 13, 14)
# Bounds from the pinned official G1 model, in yaw/roll/pitch slot order.
WAIST_LIMITS = ((-2.618,2.618),(-.52,.52),(-.52,.52))
WAIST_HOLD_VARIANTS = {
    'sdk_arm7_60_1p5': (60., 1.5, 'SDK arm7 gain pattern; fixed measured waist candidate'),
    'xr_waist_hybrid_300_3': (300., 3., 'HYBRID: XR-style waist gains with unchanged trained arm60/1.5; not full official XR or hardware approved'),
}


def _waist_variant(name):
    if not isinstance(name,str) or name not in WAIST_HOLD_VARIANTS:
        raise ContractError('Explicit reviewed discrete waist-hold variant required')
    return WAIST_HOLD_VARIANTS[name]


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ContractError('Finite numeric waist measurement/time required')
    return float(value)


@dataclass(frozen=True)
class WaistMeasurement:
    profile: str
    q: tuple
    received_at: float
    mode_machine: int


def measured_waist(profile, q, received_at, mode_machine, now):
    """Validate explicit, fresh measurements; also used once for the baseline."""
    if profile != PROFILE:
        raise ContractError('Explicit g1_29_arms14 is required')
    if not isinstance(q, (list, tuple)) or len(q) != 3:
        raise ContractError('Exactly three waist measurements are required')
    receipt, now = _number(received_at), _number(now)
    if receipt < 0 or not 0 <= now-receipt <= .1:
        raise ContractError('Waist measurement is stale or from the future')
    if type(mode_machine) is not int or not 0 <= mode_machine <= 255:
        raise ContractError('Explicit machine mode is required')
    values=tuple(_number(v) for v in q)
    if any(not low<=value<=high for value,(low,high) in zip(values,WAIST_LIMITS)):
        raise ContractError('Waist measurement outside pinned official joint limits')
    return WaistMeasurement(profile, values, receipt, mode_machine)


def build_upper_body_candidate(profile, targets, weight, state, now, *,
                               waist_baseline, waist_observation,
                               controller_condition_verified=False,
                               waist_hold_variant='sdk_arm7_60_1p5'):
    waist_kp,waist_kd,variant_note=_waist_variant(waist_hold_variant)
    if profile != PROFILE or not isinstance(waist_baseline, WaistMeasurement) or not isinstance(waist_observation, WaistMeasurement):
        raise ContractError('Explicit arm14 profile and measured waist records required')
    baseline = measured_waist(waist_baseline.profile, waist_baseline.q, waist_baseline.received_at,
                              waist_baseline.mode_machine, waist_baseline.received_at)
    observed = measured_waist(waist_observation.profile, waist_observation.q, waist_observation.received_at,
                              waist_observation.mode_machine, now)
    if baseline.received_at > observed.received_at or baseline.mode_machine != observed.mode_machine or observed.mode_machine != state.mode_machine:
        raise ContractError('Waist baseline/observation/state identity mismatch')
    packet = build_packet(get_profile(profile), targets, weight, state, now,
                          controller_condition_verified=controller_condition_verified)
    for index, target in zip(WAIST, baseline.q):
        packet['motor_cmd'][index].update(q=target, kp=waist_kp, kd=waist_kd)
    packet['contract'] = CANDIDATE_CONTRACT
    packet['topic'] = 'offline:upper_body_candidate'
    candidate = {'format': FORMAT, 'offline_only': True, 'robot_execution_allowed': False,
                 'hardware_verified': False, 'waist_baseline': asdict(baseline),
                 'waist_observation': asdict(observed), 'arm_state_provenance': asdict(state),
                 'waist_hold_variant':waist_hold_variant,'waist_hold_variant_semantics':variant_note,
                 'created_at': _number(now), 'candidate_packet': packet}
    validate_upper_body_candidate(candidate)
    return candidate


def validate_upper_body_candidate(candidate):
    fields = {'format','offline_only','robot_execution_allowed','hardware_verified',
              'waist_baseline','waist_observation','arm_state_provenance','created_at','candidate_packet',
              'waist_hold_variant','waist_hold_variant_semantics'}
    if not isinstance(candidate, dict) or set(candidate) != fields or candidate['format'] != FORMAT or candidate['offline_only'] is not True or candidate['robot_execution_allowed'] is not False or candidate['hardware_verified'] is not False:
        raise ContractError('Only an isolated offline candidate is accepted')
    waist_kp,waist_kd,variant_note=_waist_variant(candidate['waist_hold_variant'])
    if candidate['waist_hold_variant_semantics']!=variant_note:
        raise ContractError('Waist variant semantics must remain explicit')
    try:
        baseline=WaistMeasurement(**candidate['waist_baseline'])
        observed=WaistMeasurement(**candidate['waist_observation'])
    except (TypeError,ValueError) as error:
        raise ContractError('Measured waist records required') from error
    measured_waist(baseline.profile,baseline.q,baseline.received_at,baseline.mode_machine,baseline.received_at)
    measured_waist(observed.profile,observed.q,observed.received_at,observed.mode_machine,candidate['created_at'])
    packet = deepcopy(candidate['candidate_packet'])
    if packet.get('contract') != CANDIDATE_CONTRACT or packet.get('topic') != 'offline:upper_body_candidate' or packet.get('profile') != PROFILE:
        raise ContractError('Candidate cannot use a live packet identity')
    if baseline.received_at > observed.received_at or baseline.mode_machine != observed.mode_machine or packet.get('mode_machine') != observed.mode_machine:
        raise ContractError('Waist/state identity mismatch')
    provenance=candidate['arm_state_provenance']
    if (not isinstance(provenance,dict) or provenance.get('profile_name')!=PROFILE
            or provenance.get('mode_machine')!=packet['mode_machine']
            or type(provenance.get('tick')) is not int or not 0<=provenance['tick']<=0xFFFFFFFF
            or not 0<=_number(candidate['created_at'])-_number(provenance.get('received_at'))<=.1):
        raise ContractError('Invalid or stale arm-state provenance')
    for index, q in zip(WAIST, baseline.q):
        expected = {'mode':0,'q':q,'dq':0.,'tau':0.,'kp':waist_kp,'kd':waist_kd,'reserve':0}
        if packet['motor_cmd'][index] != expected:
            raise ContractError('Waist must hold the fixed measured baseline with the selected discrete gains')
        packet['motor_cmd'][index] = {key:0 for key in expected}
    packet['contract'], packet['topic'] = CONTRACT, TOPIC
    validate_packet(packet)  # retains all reviewed arm, weight and zero-leg bounds
    return True
