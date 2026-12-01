"""CRC equivalence tests; all SDK use is data-only with DDS creation blocked."""
import json
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hg_crc import HGCRC, crc32_words

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT/'humanoid_hackathon_env/.pixi/envs/default/python.exe'


def bitwise_crc(words):
    crc = 0xFFFFFFFF
    for word in words:
        for shift in range(31, -1, -1):
            high = crc & 0x80000000
            crc = (crc << 1) & 0xFFFFFFFF
            if high:
                crc ^= 0x04C11DB7
            if word & (1 << shift):
                crc ^= 0x04C11DB7
    return crc


class CoreTests(unittest.TestCase):
    def test_word_vectors_match_independent_bit_reference(self):
        rng = random.Random(20261129)
        vectors = [[], [0], [0xFFFFFFFF], [0x80000000], [1],
                   [0, 1, 0xFFFFFFFF, 0x12345678],
                   *[[rng.getrandbits(32) for _ in range(size)] for size in (1, 2, 31, 250, 522, 1024)]]
        for words in vectors:
            with self.subTest(length=len(words)):
                self.assertEqual(crc32_words(words), bitwise_crc(words))

    def test_unknown_message_and_incompatible_sdk_fail_closed(self):
        with self.assertRaises(RuntimeError):
            HGCRC(object())
        sdk = SimpleNamespace(_CRC__PackHGLowState=lambda m: [0], _CRC__PackHGLowCmd=lambda m: [1])
        crc = HGCRC(sdk)
        for message in (object(), SimpleNamespace(__idl_typename__='unitree_go.msg.dds_.LowCmd_')):
            with self.assertRaises(TypeError):
                crc.Crc(message)

    def test_crc_source_is_bound_to_worker_session(self):
        import learned_arm_worker as worker
        self.assertIn('hg_crc.py', worker._CONTROL_SOURCES)
        original = Path.read_bytes
        def changed(path):
            return b'changed CRC' if path.name == 'hg_crc.py' else original(path)
        with patch.object(Path, 'read_bytes', changed):
            with self.assertRaisesRegex(ValueError, 'hg_crc.py'):
                worker.assert_runtime_sources_unchanged()

    @unittest.skipUnless(SDK.is_file(), 'SDK data library unavailable')
    def test_installed_sdk_equivalence_damage_detection_and_timing(self):
        # This child process only packs data. Guard native DDS construction in
        # addition to Python socket auditing; neither subscriptions nor writers
        # are permitted, even when a physical robot is connected to the PC.
        code = r'''
import json, random, statistics, sys, time
from unittest.mock import patch
def audit(event, args):
    if event in {'socket.__new__', 'socket.connect', 'socket.bind', 'socket.sendto', 'socket.getaddrinfo'}:
        raise AssertionError('network attempt ' + event)
sys.addaudithook(audit)
import cyclonedds.domain
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from hg_crc import HGCRC
from learned_arm_contract import extract_low_state, get_profile, LowStateGuard, ContractError
rng = random.Random(20261129)
count = 0
with patch.object(cyclonedds.domain.DomainParticipant, '__init__', side_effect=AssertionError('DDS forbidden')):
    official = CRC()
    fast = HGCRC(official)
    for factory in (unitree_hg_msg_dds__LowState_, unitree_hg_msg_dds__LowCmd_):
        for case in range(25):
            message = factory()
            message.mode_pr = rng.randrange(2)
            message.mode_machine = rng.randrange(256)
            message.reserve = [rng.getrandbits(32) for _ in message.reserve]
            message.crc = rng.getrandbits(32)
            if hasattr(message, 'motor_state'):
                message.tick = rng.getrandbits(32)
                message.version = [rng.getrandbits(32) for _ in message.version]
                message.wireless_remote = [rng.randrange(256) for _ in message.wireless_remote]
                imu = message.imu_state
                for field in ('quaternion', 'gyroscope', 'accelerometer', 'rpy'):
                    setattr(imu, field, [rng.uniform(-10, 10) for _ in getattr(imu, field)])
                imu.temperature = rng.randrange(-32768, 32768)
                for motor in message.motor_state:
                    motor.mode = rng.randrange(256)
                    for field in ('q', 'dq', 'ddq', 'tau_est', 'vol'):
                        setattr(motor, field, rng.uniform(-100, 100))
                    motor.temperature = [rng.randrange(-32768, 32768) for _ in motor.temperature]
                    for field in ('sensor', 'reserve'):
                        setattr(motor, field, [rng.getrandbits(32) for _ in getattr(motor, field)])
                    motor.motorstate = rng.getrandbits(32)
            else:
                for motor in message.motor_cmd:
                    motor.mode = rng.randrange(256)
                    for field in ('q', 'dq', 'tau', 'kp', 'kd'):
                        setattr(motor, field, rng.uniform(-100, 100))
                    motor.reserve = rng.getrandbits(32)
            assert fast.Crc(message) == official.Crc(message)
            before = fast.Crc(message)
            message.crc ^= 0xFFFFFFFF  # trailing CRC is excluded by official layout
            assert fast.Crc(message) == official.Crc(message) == before
            message.reserve[-1] ^= 1  # tail data stays covered
            assert fast.Crc(message) == official.Crc(message) != before
            count += 1
    state = unitree_hg_msg_dds__LowState_()
    state.tick = 1
    state.mode_machine = 3
    state.crc = official.Crc(state)
    profile = get_profile('g1_29_arms14')
    LowStateGuard(profile).observe(extract_low_state(state, profile, crc_checker=fast.Crc), 100.)
    state.motor_state[15].q = .1
    damaged = extract_low_state(state, profile, crc_checker=fast.Crc)
    assert damaged['crc_valid'] is False
    try:
        LowStateGuard(profile).observe(damaged, 100.)
    except ContractError:
        pass
    else:
        raise AssertionError('damaged state accepted')
    timings = {}
    for label, crc in (('official', official), ('table', fast)):
        durations = []
        for _ in range(40):
            start = time.perf_counter_ns()
            crc.Crc(state)
            durations.append((time.perf_counter_ns() - start) / 1e6)
        timings[label + '_median_ms'] = statistics.median(durations)
    print(json.dumps({'passed': True, 'full_message_cases': count,
                      'network_used': False, 'dds_created': False, **timings}))
'''
        result = subprocess.run([str(SDK), '-c', code], cwd=ROOT/'gesture_lab',
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['full_message_cases'], 50)
        self.assertFalse(report['network_used'])
        self.assertFalse(report['dds_created'])
        # Report measurement without imposing a machine-load-sensitive deadline.
        print('CRC_OFFLINE_EVIDENCE ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    unittest.main()
