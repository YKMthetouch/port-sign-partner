"""Paced live-branch transport with fakes only: no SDK, DDS, audio or robot."""
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from robot_bridge import RobotBridge


class Clock:
    def __init__(self):
        self.now, self.wall, self.sleeps, self.oversleep = 100.0, 1795849000.123, [], 0

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds + self.oversleep


class Audio:
    def __init__(self, clock, *, codes=(), delays=()):
        self.clock, self.codes, self.delays = clock, list(codes), list(delays)
        self.calls, self.timeouts, self.timeout = [], [], None
        self.reset_calls=[];self.reset_code=0;self.reset_delay=0.;self.operations=[]

    def SetTimeout(self, seconds):
        self.timeout = seconds
        self.timeouts.append(seconds)

    def PlayStream(self, app, stream, pcm):
        self.operations.append(1003)
        index = len(self.calls)
        self.calls.append({"at": self.clock.now, "timeout": self.timeout,
                           "app": app, "stream": stream, "pcm": bytes(pcm)})
        self.clock.now += self.delays[index] if index < len(self.delays) else .05
        return (self.codes[index] if index < len(self.codes) else 0), "{}"

    def _Call(self, api_id, parameter):
        if api_id!=1004:raise AssertionError('Unexpected audio RPC')
        self.operations.append(api_id)
        self.reset_calls.append({'api_id':api_id,'parameter':json.loads(parameter),'at':self.clock.now,'timeout':self.timeout})
        self.clock.now+=self.reset_delay
        return self.reset_code,'{}'

    def PlayStop(self, app):
        raise AssertionError('Masked PlayStop wrapper must not be used')


class AudioTransportTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.pcm = bytes(range(256)) * 800  # Three chunks, including a partial tail.
        self.bridge = object.__new__(RobotBridge)
        self.bridge.audio_only = False
        self.bridge.mode, self.bridge.source = "live", "live_sdk"
        self.bridge.rpc_timeout, self.bridge._last_audio_stream_ms = 2.0, 0
        self.bridge._audio_app_name='gesture_lab_test_worker'
        self.bridge.session_id, self.bridge.cache, self.bridge.blocked_calls = None, {}, []
        self.bridge.audio = Audio(self.clock)
        self.bridge._load_audio = lambda clip: (self.pcm, len(self.pcm) / 32000)
        self.bridge.arm = SimpleNamespace(ExecuteAction=lambda *_: self.fail("audio sent an arm command"))
        self.bridge.stubs = {"voice": SimpleNamespace(requests=[])}
        for target, replacement in (("time.monotonic", lambda: self.clock.now),
                                    ("time.time", lambda: self.clock.wall),
                                    ("time.sleep", self.clock.sleep)):
            patcher = patch("robot_bridge." + target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, identifier="logical-uuid-request", lifetime=3):
        return {"version": 1, "session_id": "s", "proposal_id": "p", "request_id": identifier,
                "operation": "play_audio", "payload": {"clip": "pose_standard_call_echo"},
                "expires_at": self.clock.now + lifetime}

    def test_chunks_are_complete_ordered_paced_and_deadline_bounded(self):
        request = self.request()
        result = self.bridge.handle(request)
        calls = self.bridge.audio.calls
        self.assertEqual(result["status"], "ok")
        self.assertEqual([len(call["pcm"]) for call in calls], [96000, 96000, 12800])
        self.assertEqual(b"".join(call["pcm"] for call in calls), self.pcm)
        self.assertEqual(self.clock.sleeps, [1.0, 1.0])  # No sleep after the final chunk.
        self.assertEqual(len({call["stream"] for call in calls}), 1)
        self.assertTrue(calls[0]["stream"].isdigit())
        self.assertNotEqual(calls[0]["stream"], request["request_id"])
        self.assertEqual(result["request_id"], request["request_id"])
        self.assertEqual(result["audio_pcm_sha256"], hashlib.sha256(self.pcm).hexdigest())
        self.assertEqual(result["audio_pcm_bytes"], len(self.pcm))
        self.assertEqual(result["audio_chunk_count"], 3)
        self.assertFalse(result["audio_playback_completed"])
        self.assertEqual(result["audio_duration_seconds"], len(self.pcm) / 32000)
        for call in calls:
            self.assertGreater(call["timeout"], 0)
            self.assertLessEqual(call["timeout"], request["expires_at"] - call["at"])
            self.assertEqual(call["app"], result['audio_app_name'])
        self.assertEqual(self.bridge.audio.operations,[1004,1003,1003,1003])
        self.assertEqual(result['audio_session_reset']['code'],0)
        self.assertEqual(self.bridge.audio.reset_calls[0]['parameter'],{'app_name':result['audio_app_name']})
        self.assertEqual(self.bridge.audio.timeout, 2.0)

    def test_error_stops_later_chunks_and_duplicate_does_not_replay(self):
        self.bridge.audio.codes = [0, 3104, 0]
        request = self.request()
        result = self.bridge.handle(request)
        self.assertEqual((result["status"], result["code"]), ("error", 3104))
        self.assertEqual(len(self.bridge.audio.calls), 2)
        duplicate = self.bridge.handle(request)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["reexecuted"])
        self.assertEqual(len(self.bridge.audio.calls), 2)
        self.assertEqual(self.clock.sleeps, [1.0])
        self.assertEqual(len(self.bridge.audio.reset_calls),1)

    def test_expiry_during_wait_stops_before_next_send(self):
        self.clock.oversleep = 3
        result = self.bridge.handle(self.request())
        self.assertEqual(result["status"], "expired")
        self.assertEqual(len(self.bridge.audio.calls), 1)
        self.assertTrue(result["sdk_method_called"])

    def test_insufficient_interval_budget_stops_without_wait_or_send(self):
        result = self.bridge.handle(self.request(lifetime=.8))
        self.assertEqual(result["status"], "expired")
        self.assertEqual(len(self.bridge.audio.calls), 1)
        self.assertEqual(self.clock.sleeps, [])
        self.assertAlmostEqual(self.bridge.audio.calls[0]["timeout"], .8)

    def test_late_ack_cannot_extend_original_deadline(self):
        self.bridge.audio.delays = [3.1]
        result = self.bridge.handle(self.request())
        self.assertEqual(result["status"], "expired")
        self.assertEqual(len(self.bridge.audio.calls), 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_expired_request_never_calls_sdk(self):
        result = self.bridge.handle(self.request(lifetime=0))
        self.assertEqual(result["status"], "expired")
        self.assertFalse(result["sdk_method_called"])
        self.assertEqual(self.bridge.audio.calls, [])
        self.assertEqual(self.bridge.audio.reset_calls,[])

    def test_reset_error_records_real_code_and_never_sends_pcm_or_retries(self):
        self.bridge.audio.reset_code=3204
        request=self.request()
        result=self.bridge.handle(request)
        self.assertEqual((result['status'],result['code']),('error',3204))
        self.assertEqual(result['audio_session_reset']['code'],3204)
        self.assertEqual(self.bridge.audio.calls,[])
        self.assertEqual(self.clock.sleeps,[])
        self.bridge.handle(request)
        self.assertEqual(len(self.bridge.audio.reset_calls),1)

    def test_reset_expiry_consumes_original_budget_and_prevents_pcm(self):
        self.bridge.audio.reset_delay=.9
        result=self.bridge.handle(self.request(lifetime=.8))
        self.assertEqual(result['status'],'expired')
        self.assertEqual(self.bridge.audio.calls,[])
        self.assertAlmostEqual(self.bridge.audio.reset_calls[0]['timeout'],.8)
        self.assertEqual(self.bridge.audio.timeout,2.)

    def test_each_new_clip_resets_only_own_app_and_never_stops_after_last_chunk(self):
        self.pcm=b'\x00\x00'*20
        for name in ('first','second'):
            result=self.bridge.handle(self.request(name))
            self.assertEqual(result['status'],'ok')
        self.assertEqual(self.bridge.audio.operations,[1004,1003,1004,1003])
        self.assertTrue(all(r['parameter']=={'app_name':'gesture_lab_test_worker'} for r in self.bridge.audio.reset_calls))
        self.assertEqual(self.clock.sleeps,[])

    def test_stream_ids_increase_when_wall_clock_stalls_or_moves_backwards(self):
        self.pcm = b"\x00\x00" * 20
        first = self.bridge.handle(self.request("first"))
        second = self.bridge.handle(self.request("second"))
        self.clock.wall -= 30
        third = self.bridge.handle(self.request("third"))
        ids = [int(result["audio_stream_id"]) for result in (first, second, third)]
        self.assertEqual(ids, [ids[0], ids[0] + 1, ids[0] + 2])

    def test_mock_sends_all_chunks_without_real_time_pacing(self):
        self.bridge.mode, self.bridge.source = "mock", "mock_sdk"
        result = self.bridge.handle(self.request())
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(self.bridge.audio.calls), 3)
        self.assertEqual(self.clock.sleeps, [])
        self.assertFalse(result["api_called"])


if __name__ == "__main__":
    unittest.main()
