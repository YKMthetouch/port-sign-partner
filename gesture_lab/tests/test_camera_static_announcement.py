"""Static camera naming is independent of its selected trained arm motion."""
from copy import deepcopy
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from command_audio import announcement_text, command_clip
from signal_catalog import DEFAULT_VOICE
from custom_motion_workflow import CustomMotionWorkflow
from desk_runtime import DeskRuntime
from learned_motion_workflow import LearnedMotionWorkflow
from tests.test_desk_runtime import FakeBridge, FakeCamera, FakeAnnouncements
from tests.test_learned_motion_workflow import Arm, Clock


class Registry:
    def __init__(self, *args, **kwargs):
        self.resolved = []

    def resolve(self, intent, **kwargs):
        self.resolved.append(intent)
        return {"intent": intent, "artifact_sha256": "a"*64,
                "reference_id": "2611280008_6", "duration_seconds": 2.0,
                "robot_action_name": "fixture_" + intent.lower()}

    def snapshot(self):
        return {"format": "custom_motion_registry/v1", "backend": "learned_arm", "bindings": []}


class Audio:
    def __init__(self, mode="mock"):
        self.mode, self.requests, self.responses = mode, [], []

    def snapshot(self):
        return {"ready": True, "busy": False, "mode": self.mode,
                "source": "mock_sdk" if self.mode == "mock" else "live_sdk"}

    def submit(self, request):
        self.requests.append(deepcopy(request))
        response = {k: request[k] for k in ("version", "session_id", "proposal_id", "request_id", "operation")}
        response.update(status="ok", code=0, source=self.snapshot()["source"], api_called=self.mode == "live",
                        audio_duration_seconds=.1, physical_motion_completed=False)
        if request["operation"] == "custom_list":
            response["custom_actions"] = [{"name": "fixture_emergency_stop", "duration_seconds": 2.0}]
        self.responses.append(response)

    def poll(self):
        values, self.responses = self.responses, []
        return values


class Speech:
    def status(self):
        return {"available": False}


class ValidAudioBridge(FakeBridge):
    def respond(self):
        super().respond()
        if self.requests[-1]["operation"] == "play_audio":
            self.responses[-1]["audio_duration_seconds"] = .1


class StaticAnnouncementTests(unittest.TestCase):
    def learned(self, mode="mock"):
        clock, registry, arm, audio = Clock(), Registry(), Arm(), Audio(mode)
        arm.mode = mode
        flow = LearnedMotionWorkflow(audio, registry, arm, clock=clock)
        return flow, clock, registry, arm, audio

    def test_learned_both_arms_action_keeps_emergency_motion_but_speaks_stop_for_all_voices(self):
        for mode in ("mock", "live"):
            for persona in ("standard", "gentle", "kansai"):
                for voice in ("haruka", "metan", "zundamon"):
                    with self.subTest(mode=mode, persona=persona, voice=voice):
                        flow, clock, registry, arm, audio = self.learned(mode)
                        flow.start("EMERGENCY_STOP", "camera", "cmd", "session", persona=persona,
                                   voice=voice, rate="slow", reference_id="2611280008_6", announcement_intent="STOP")
                        context = flow.snapshot()["context"]
                        self.assertEqual(context["intent"], "EMERGENCY_STOP")
                        self.assertEqual(context["announcement_intent"], "STOP")
                        self.assertEqual(context["reference_id"], "2611280008_6")
                        self.assertEqual(context["echo_text"], announcement_text("STOP", persona))
                        self.assertEqual(arm.commands[0]["intent"], "EMERGENCY_STOP")
                        flow.tick(); flow.tick()
                        self.assertEqual(audio.requests[-1]["payload"]["clip"], command_clip("STOP", persona, voice, "slow"))
                        clock.value += .41
                        flow.tick(); flow.tick()
                        self.assertEqual(arm.commands[-1]["operation"], "start")
                        self.assertTrue(all(intent == "EMERGENCY_STOP" for intent in registry.resolved))

    def test_registered_backend_keeps_emergency_action_name_and_stop_audio(self):
        clock, registry, audio = Clock(), Registry(), Audio()
        flow = CustomMotionWorkflow(audio, registry, clock=clock, signal_stop_motions=True)
        flow.start("EMERGENCY_STOP", "camera", "cmd", "session", announcement_intent="STOP")
        flow.tick(); flow.tick()
        self.assertEqual(audio.requests[-1]["payload"]["clip"], command_clip("STOP"))
        clock.value += .41; flow.tick()
        self.assertEqual(audio.requests[-1]["operation"], "custom_execute")
        self.assertEqual(audio.requests[-1]["payload"], {"name": "fixture_emergency_stop"})
        self.assertTrue(all(intent == "EMERGENCY_STOP" for intent in registry.resolved))

    def test_normal_text_voice_and_camera_keep_their_original_emergency_announcement(self):
        for source in ("text", "voice", "camera"):
            flow, _, _, _, _ = self.learned()
            flow.start("EMERGENCY_STOP", source, "cmd", "session")
            self.assertEqual(flow.snapshot()["context"]["clip"], command_clip("EMERGENCY_STOP"))

    def test_overrides_cannot_change_motion_or_apply_to_other_sources(self):
        bad = [("EMERGENCY_STOP", "text", "STOP"), ("EMERGENCY_STOP", "voice", "STOP"),
               ("HOIST_UP", "camera", "STOP"), ("STOP", "camera", "EMERGENCY_STOP"),
               ("EMERGENCY_STOP", "camera", "MOVE_LEFT"), ("EMERGENCY_STOP", "camera", {})]
        for intent, source, override in bad:
            for backend in ("learned", "registered"):
                flow, clock, registry, arm, audio = self.learned()
                if backend == "registered":
                    flow = CustomMotionWorkflow(audio, registry, clock=clock, signal_stop_motions=True)
                with self.subTest(backend=backend, intent=intent, source=source), self.assertRaises(ValueError):
                    flow.start(intent, source, "cmd", "session", announcement_intent=override)
                self.assertEqual(registry.resolved, [])
                self.assertEqual(arm.commands, [])
                self.assertEqual(audio.requests, [])

    def test_reused_request_cannot_switch_announcement(self):
        for backend in ("learned", "registered"):
            flow, clock, registry, arm, audio = self.learned()
            if backend == "registered":
                flow = CustomMotionWorkflow(audio, registry, clock=clock, signal_stop_motions=True)
            flow.start("EMERGENCY_STOP", "camera", "cmd", "session", announcement_intent="STOP")
            with self.assertRaises(ValueError):
                flow.start("EMERGENCY_STOP", "camera", "cmd", "session")

    def runtime(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.addCleanup(patch.stopall)
        patch("desk_runtime.BridgeClient", ValidAudioBridge).start()
        patch("desk_runtime.AnnouncementPlayer", FakeAnnouncements).start()
        patch("desk_runtime.LocalSpeechInput", Speech).start()
        patch("desk_runtime.LearnedArmClient", Arm).start()
        patch("desk_runtime.LearnedArmRegistry", Registry).start()
        runtime = DeskRuntime(run_dir=temporary.name, camera_factory=FakeCamera,
                              motion_backend="learned_arm", confirmation_mode="handsign")
        runtime._quit.set(); runtime._thread.join(1)
        self.addCleanup(runtime.close)
        return runtime

    def test_runtime_trusted_static_profile_changes_notice_and_actual_workflow_audio(self):
        runtime = self.runtime()
        runtime.action({"action": "camera_start", "session_id": runtime.snapshot()["session_id"]})
        runtime._camera.push("UNKNOWN")
        runtime._camera.value.update(recognition_scheme="crane", recognition_profile="camera_static_poses_v1",
            crane_result={"recognizer_run_id": str(uuid.uuid4()), "event_valid": True,
                          "latest_event": {"sequence": 1, "intent": "EMERGENCY_STOP", "observed_at": time.monotonic(),
                                           "confidence": .9, "reference_id": "2611280008_6"}})
        runtime._step()
        notice = runtime.snapshot()["desk"]["camera_notice"]
        self.assertEqual(notice["intent"], "EMERGENCY_STOP")
        self.assertEqual(notice["announcement_intent"], "STOP")
        self.assertEqual(notice["echo_text"], announcement_text("STOP", "standard"))
        self.assertEqual(runtime._arm_client.commands[0]["intent"], "EMERGENCY_STOP")
        runtime._custom_motion.tick()
        self.assertEqual(runtime.snapshot()["desk"]["camera_notice"]["audio"]["clip"], command_clip("STOP", voice=DEFAULT_VOICE))
        self.assertEqual(runtime.snapshot()["desk"]["camera_notice"]["audio"]["source"], "pc")

    def test_runtime_does_not_take_override_from_record_or_nonstatic_camera(self):
        for profile, source, expected in (("provided_recordings_v1", "camera", "EMERGENCY_STOP"),
                                          ("camera_static_poses_v1", "text", "EMERGENCY_STOP"),
                                          ("camera_static_poses_v1", "voice", "EMERGENCY_STOP")):
            runtime = self.runtime()
            runtime._input_source = "camera"; runtime._camera_scheme = "crane"
            runtime._camera_status["recognition_profile"] = profile
            runtime._start_custom_command({"intent": "EMERGENCY_STOP", "source": source, "command_id": "cmd",
                "reference_id": "2611280008_6", "announcement_intent": "STOP", "recognition_profile": "camera_static_poses_v1"})
            self.assertEqual(runtime._custom_motion.snapshot()["context"]["clip"], command_clip(expected, voice=DEFAULT_VOICE))
            runtime.close()

    def test_user_command_cannot_supply_camera_source_or_override_field(self):
        runtime = self.runtime()
        payload = {"action": "command_submit", "session_id": runtime.snapshot()["session_id"],
                   "text": "停止", "source": "text", "utterance_id": "u1"}
        for extra in ({"announcement_intent": "STOP"}, {"source": "camera"}):
            with self.assertRaises(ValueError):
                runtime.action({**payload, **extra})
        self.assertEqual(runtime._arm_client.commands, [])


if __name__ == "__main__":
    unittest.main()
