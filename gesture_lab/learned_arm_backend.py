"""Transport-free arm trajectory controller with bounded ownership release.

Only already validated, physics-trained target arrays are accepted. The caller
owns DDS and supplies measured telemetry; this module cannot open a socket or
change G1's balance controller. Simulated completion is never physical proof.
"""
from __future__ import annotations

from copy import deepcopy
import math

from learned_arm_contract import (ContractError, LowStateGuard, get_profile,
    validate_targets, validate_target_step, build_packet, build_release_packet,
    WEIGHT_INDEX)

PERIOD = .02
FADE_SECONDS = 2.0
SETTLE_SECONDS = .4
MAX_INITIAL_ERROR = .05
MAX_TRACKING_ERROR = .35
MAX_MEASURED_SPEED = 2.0
MAX_TILT = .20
MAX_LATE_SECONDS = .04
PARENT_LEASE_SECONDS = .3


def validate_trajectory(value):
    if not isinstance(value, dict) or value.get('format') != 'learned_arm_motion/v1':
        raise ContractError('Unsupported learned trajectory format')
    profile = get_profile(value.get('profile'))
    if value.get('joint_names') != list(profile.joint_names) or value.get('fps') != 50:
        raise ContractError('Trajectory joint order or frequency mismatch')
    if value.get('controller') != {'kp':60,'kd':1.5,'dq':0,'tau':0}:
        raise ContractError('Trajectory controller mismatch')
    frames = value.get('frames')
    if not isinstance(frames, list) or not 2 <= len(frames) <= 18000:
        raise ContractError('Trajectory requires 2..18000 target frames')
    rows = tuple(validate_targets(profile, frame, margin=.015) for frame in frames)
    if max(abs(a-b) for a,b in zip(rows[0],rows[-1])) > 1e-6:
        raise ContractError('Trajectory must return to its neutral start')
    previous_velocity = (0.,)*len(profile.sdk_indices)
    for a,b in zip(rows,rows[1:]):
        validate_target_step(a,b,PERIOD)
        velocity = tuple((y-x)/PERIOD for x,y in zip(a,b))
        if max(abs(v-p)/PERIOD for v,p in zip(velocity,previous_velocity)) > 1.00001:
            raise ContractError('Trajectory target acceleration exceeds 1 rad/s^2')
        previous_velocity = velocity
    if max(abs(v)/PERIOD for v in previous_velocity) > 1.00001:
        raise ContractError('Trajectory end is not stationary')
    return profile, rows


class LearnedArmController:
    """Single-use controller. Abort never schedules a replacement movement.

    A caller must keep refreshing both lowstate and its own command lease.
    Losing either freezes the last target and fades weight, with no target
    reset or fast-forward. Even an abort cannot guarantee a disconnected G1
    received the release packets; hardware E-stop remains an onsite control.
    """
    def __init__(self, trajectory, *, mode='mock'):
        self.profile, self.frames = validate_trajectory(trajectory)
        if mode not in ('mock','live'):
            raise ContractError('Unknown controller mode')
        self.mode = mode
        self.guard = LowStateGuard(self.profile)
        self.phase, self.reason = 'idle', None
        self.packet = None
        self._last_published_packet = None
        self._now = self._last_step = self._lease_at = None
        self._start_at = self._fade_at = self._settle_at = None
        self._initial = None
        self._frame = 0
        self._fade_weight = 0.
        self._tilt = None
        self._imu_at = None
        self._tracking_bad_since = None
        self._successful_path = False
        self._packets = 0
        self._terminal_zero_count = 0
        self._last_error_peak = 0.
        self._cycle_count = 0
        self._cycle_total = 0.
        self._cycle_min = None
        self._cycle_max = 0.
        self._tracking_cycles = 0
        self._tracking_cycle_total = 0.
        self._tracking_cycle_max = 0.

    def _clock(self, now):
        if type(now) not in (float,int) or not math.isfinite(now) or now < 0:
            raise ContractError('Invalid monotonic time')
        if self._now is not None and now < self._now:
            raise ContractError('Clock moved backwards')
        self._now = float(now)
        return self._now

    def observe(self, snapshot, received_at, *, imu_rpy):
        """Only fresh received lowstate may refresh arm and IMU observations."""
        if (not isinstance(imu_rpy,(tuple,list)) or len(imu_rpy) != 3
                or any(type(v) not in (float,int) or not math.isfinite(v) for v in imu_rpy)):
            self.guard.invalidate('Invalid IMU')
            raise ContractError('Invalid IMU')
        accepted = self.guard.observe(snapshot,received_at)
        if accepted:
            self._tilt = tuple(imu_rpy[:2])
            self._imu_at = received_at
        return accepted

    def heartbeat(self, now):
        self._lease_at = self._clock(now)

    def _conditions(self, now):
        state = self.guard.require_fresh(now)
        if state.mode_pr != 0:
            raise ContractError('Unsupported parallel motor mode')
        if self._tilt is None or self._imu_at is None or not 0 <= now-self._imu_at <= .1:
            raise ContractError('IMU is missing or stale')
        if max(abs(v) for v in self._tilt) > MAX_TILT:
            raise ContractError('Torso tilt exceeded the local screening bound')
        if max(abs(v) for v in state.dq) > MAX_MEASURED_SPEED:
            raise ContractError('Measured arm speed exceeded the local screening bound')
        if any(abs(v) > .9*limit for v,limit in zip(state.tau_est,self.profile.torque_limits)):
            raise ContractError('Measured arm torque exceeded the local screening bound')
        return state

    def preflight(self, now):
        now = self._clock(now)
        state = self._conditions(now)
        if self.guard.observed_count < 10:
            raise ContractError('At least ten distinct lowstate samples required')
        error = max(abs(a-b) for a,b in zip(state.q,self.frames[0]))
        if error > MAX_INITIAL_ERROR:
            raise ContractError('Initial arms differ from validated neutral by more than .05 rad')
        if max(abs(v) for v in state.dq) > .15:
            raise ContractError('Initial arms are moving')
        return {'ready':True,'initial_error_rad':error,'profile':self.profile.name,
                'duration_seconds':(len(self.frames)-1)*PERIOD+1.5+SETTLE_SECONDS+FADE_SECONDS,
                'physical_motion_completed':False}

    def start(self, now, *, controller_condition_verified=False):
        if self.phase != 'idle':
            raise ContractError('A trajectory controller may start once')
        if controller_condition_verified is not True:
            raise ContractError('Existing balance-controller condition must be verified')
        self.preflight(now)
        self._initial = self.guard.require_fresh(now).q
        self._start_at = self._last_step = self._lease_at = float(now)
        self.phase = 'acquiring'
        self.packet = build_packet(self.profile,self._initial,0.,self.guard.sample,now)
        return deepcopy(self.packet)

    def cancel(self, reason, now):
        now = self._clock(now)
        if self.phase in ('completed_unverified','cancelled_unverified','failed_unverified'):
            return
        self.reason = str(reason)[:200]
        self._successful_path = False
        if self.packet is None:
            self.phase = 'cancelled_unverified'
            return
        if self.phase != 'releasing':
            self._fade_at = now
            self._fade_weight = self.packet['motor_cmd'][WEIGHT_INDEX]['q']
            self.phase = 'releasing'

    def _release(self, now):
        elapsed = max(0.,now-self._fade_at)
        weight = max(0.,self._fade_weight*(1-elapsed/FADE_SECONDS))
        self.packet = build_release_packet(self.packet,weight)
        if elapsed > FADE_SECONDS+1.5:
            self.phase='failed_unverified'
            self.reason=self.reason or 'Zero-weight publication did not complete'
        return deepcopy(self.packet)

    def publication_accepted(self, packet, now):
        """Record transport acceptance, never robot receipt or physical success."""
        self._clock(now)
        if packet != self.packet:
            raise ContractError('Publication acknowledgement does not match the candidate')
        self._last_published_packet=deepcopy(packet)
        if self.phase=='releasing' and packet['motor_cmd'][WEIGHT_INDEX]['q']==0:
            self._terminal_zero_count+=1
            if self._terminal_zero_count>=3:
                self.phase='completed_unverified' if self._successful_path else 'cancelled_unverified'

    def publication_failed(self, reason, now):
        """A failed zero-weight write must never be counted as a completion."""
        self._clock(now)
        self._terminal_zero_count=0
        self._successful_path=False
        if self.phase=='failed_unverified':return
        if self._last_published_packet is None:
            self.phase,self.reason='failed_unverified',str(reason)[:200]
            return
        self.packet=deepcopy(self._last_published_packet)
        self.cancel(str(reason),now)

    def step(self, now):
        now = self._clock(now)
        if self.phase in ('idle','completed_unverified','cancelled_unverified','failed_unverified'):
            return None
        if self._last_step is not None and now-self._last_step < PERIOD-1e-7:
            return None
        late = self._last_step is not None and now-self._last_step > PERIOD+MAX_LATE_SECONDS
        if self._last_step is not None:
            interval = now-self._last_step
            self._cycle_count += 1
            self._cycle_total += interval
            self._cycle_min = interval if self._cycle_min is None else min(self._cycle_min,interval)
            self._cycle_max = max(self._cycle_max,interval)
            if self.phase == 'tracking':
                self._tracking_cycles += 1
                self._tracking_cycle_total += interval
                self._tracking_cycle_max = max(self._tracking_cycle_max,interval)
        self._last_step = now
        self._packets += 1
        if self.phase == 'releasing':
            return self._release(now)
        try:
            if late:
                raise ContractError('Controller scheduler missed its deadline')
            if self._lease_at is None or not 0 <= now-self._lease_at <= PARENT_LEASE_SECONDS:
                raise ContractError('Application command lease expired')
            state = self._conditions(now)
            target = tuple(self.packet['motor_cmd'][i]['q'] for i in self.profile.sdk_indices)
            error = max(abs(a-b) for a,b in zip(state.q,target))
            self._last_error_peak = max(error,self._last_error_peak)
            if error > MAX_TRACKING_ERROR:
                self._tracking_bad_since = now if self._tracking_bad_since is None else self._tracking_bad_since
                if now-self._tracking_bad_since >= .1:
                    raise ContractError('Sustained tracking error')
            else:
                self._tracking_bad_since = None
            weight = 1.
            elapsed = now-self._start_at
            if self.phase == 'acquiring':
                # First acquire the measured pose; then ease only the small,
                # independently simulated initial offset into the neutral pose.
                if elapsed <= .5:
                    target,weight = self._initial,min(1.,elapsed/.5)
                elif elapsed < 1.5:
                    t = elapsed-.5
                    blend = t*t*t*(10+t*(-15+6*t))
                    target = tuple(a+(b-a)*blend for a,b in zip(self._initial,self.frames[0]))
                else:
                    target = self.frames[0]
                    self.phase = 'tracking'
            elif self.phase == 'tracking':
                # One frame per successful cycle, never jump to wall-clock index.
                self._frame += 1
                target = self.frames[self._frame]
                if self._frame == len(self.frames)-1:
                    self.phase,self._settle_at = 'settling',now
            elif self.phase == 'settling':
                target = self.frames[-1]
                if now-self._settle_at >= SETTLE_SECONDS:
                    if max(abs(a-b) for a,b in zip(state.q,target)) > .12:
                        raise ContractError('Neutral return did not settle')
                    self._successful_path = True
                    self._fade_at,self._fade_weight,self.phase = now,1.,'releasing'
                    return self._release(now)
            previous = tuple(self.packet['motor_cmd'][i]['q'] for i in self.profile.sdk_indices)
            validate_target_step(previous,target,PERIOD)
            self.packet = build_packet(self.profile,target,weight,state,now,controller_condition_verified=True)
            return deepcopy(self.packet)
        except ContractError as error:
            self.cancel(str(error),now)
            return self._release(now)

    def snapshot(self):
        return {'format':'learned_arm_controller/v1','phase':self.phase,'reason':self.reason,
            'profile':self.profile.name,'frame':self._frame,'frame_count':len(self.frames),
            'progress':self._frame/(len(self.frames)-1),'published_packet_candidates':self._packets,
            'weight':self.packet['motor_cmd'][WEIGHT_INDEX]['q'] if self.packet else 0.,
            'tracking_error_peak_rad':self._last_error_peak,'mode':self.mode,
            'timing':{'nominal_period_seconds':PERIOD,'cycles':self._cycle_count,
                'mean_period_seconds':self._cycle_total/self._cycle_count if self._cycle_count else None,
                'min_period_seconds':self._cycle_min,'max_period_seconds':self._cycle_max,
                'tracking_cycles':self._tracking_cycles,
                'tracking_mean_period_seconds':self._tracking_cycle_total/self._tracking_cycles if self._tracking_cycles else None,
                'tracking_max_period_seconds':self._tracking_cycle_max},
            'physical_motion_completed':False,'raw_capture_executed':False,
            'balance_controller_changed':False,'command_queue_length':0}
