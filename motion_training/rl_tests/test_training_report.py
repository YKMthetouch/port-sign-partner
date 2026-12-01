"""Report tests use temporary, explicitly synthetic test fixtures only."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "motion_training"))
from render_training_report import build_report, write_report


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class InspectHTML(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.elements = []
        self.feed(content)

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="g1_report_tests_")
        self.addCleanup(self.folder.cleanup)
        self.run = Path(self.folder.name)

    def fixture(self):
        clips = [{"id": f"synthetic-test-{i+1}", "source_frames": 101, "source_fps": 100,
                  "source_duration_seconds": 1., "frames": 401, "fps": 50, "duration_seconds": 8.,
                  "time_scale": 8., "gaussian_sigma_source_seconds": .12,
                  "maximum_smoothing_change_rad": .05, "upper_body_peak_reference_speed_rad_s": .9,
                  "upper_body_peak_reference_acceleration_rad_s2": 2.5, "angle_clipping_applied": False,
                  "lower_body_reference": "first smoothed frame held constant",
                  "source_archive_sha256": str(i+1)*64, "source_reference_sha256": "a"*64}
                 for i in range(6)]
        def evaluation(error):
            return {"episodes": [{"id": c["id"], "position_rmse_rad": error,
                                   "steps": 400, "completed": True, "peak_abs_error_rad": error*3,
                                   "numerical_warnings": 0} for c in clips],
                    "position_rmse_rad": error, "environment_steps": 2400,
                    "all_clips_completed": True, "criterion_passed": error < .12,
                    "criterion": "All six complete without numerical warnings and aggregate tracking RMSE < 0.12 rad; not a hardware criterion",
                    "evaluation_seed": 84001, "robot_commands_sent": False}
        result = {"format": "g1_fixed_base_ppo_experiment/v1", "training_performed": True,
                  "parameters_changed": True, "environment_steps": 2048,
                  "physics_training_steps": 20480, "optimization_epochs": 5,
                  "optimizer_minibatch_steps": 40, "held_out_recordings": False,
                  "robot_execution_allowed": False, "elapsed_seconds": 2.,
                  "learned_policy": evaluation(.08), "initial_policy": evaluation(.2),
                  "zero_residual_baseline": evaluation(.1),
                  "learned_vs_initial_rmse_improvement_percent": 60.,
                  "learned_vs_PD_rmse_improvement_percent": 20.}
        config = {"algorithm": "PPO", "control_hz": 50, "physics_hz": 500, "base_fixed": True,
                  "ground_present": False, "trained_joint_count": 17, "robot_execution_allowed": False,
                  "environment_parallelism": "sequential DummyVecEnv", "source_model_sha256": "b"*64}
        video = {"format": "g1_tracking_video/v1", "frames": 1200, "fps": 25, "duration_seconds": 48,
                 "kinematic_pose_replay": False, "base_fixed": True,
                 "segments": [{"id": c["id"], "physics_control_steps": 400} for c in clips]}
        history = [{"environment_training_steps": 1024, "optimization_epochs": 3,
                    "position_rmse_rad": .15, "all_clips_completed": True},
                   {"environment_training_steps": 2048, "optimization_epochs": 5,
                    "position_rmse_rad": .09, "all_clips_completed": True}]
        write_json(self.run / "evaluation.json", result)
        write_json(self.run / "config.json", config)
        write_json(self.run / "dataset/dataset.json", {"clips": clips, "dataset_sha256": "c"*64})
        write_json(self.run / "validation_history.json", history)
        write_json(self.run / "learned_policy.json", video)
        # File-presence fixtures only: no report is delivered and no media is decoded.
        (self.run / "learned_policy.mp4").write_bytes(b"synthetic-test-placeholder")
        for i in range(6):
            (self.run / f"policy_preview_{i+1}.png").write_bytes(b"synthetic-test-placeholder")
        return result, config, clips, video

    def test_missing_results_are_explicit_and_never_claim_learning(self):
        content = build_report(self.run)
        self.assertIn("学習・評価結果は未取得／未確認", content)
        self.assertIn("evaluation.json：未取得", content)
        self.assertIn("各記録の元データと調整内容（未取得）", content)
        self.assertNotIn("学習済みPPOがMuJoCo", content)
        self.assertNotIn("0.0000 rad", content)
        self.assertFalse(any(tag in {"video", "img", "script"} for tag, _ in InspectHTML(content).elements))

    def test_actual_fields_are_rendered_for_all_six_without_external_dependencies(self):
        _, _, clips, _ = self.fixture()
        content = build_report(self.run)
        parsed = InspectHTML(content)
        self.assertIn("0.2000 rad", content)
        self.assertIn("0.1000 rad", content)
        self.assertIn("0.0800 rad", content)
        self.assertIn("全6記録の元データと調整内容", content)
        self.assertIn("全6記録を数値警告なしで完走", content)
        self.assertIn("元の関節角を直接代入する再生動画ではありません", content)
        self.assertEqual(sum(tag == "article" and a.get("class") == "preview-card" for tag, a in parsed.elements), 6)
        self.assertEqual(sum(tag == "img" for tag, _ in parsed.elements), 6)
        self.assertIn('href="learned_policy.mp4#t=40.000,48.000"', content)
        for clip in clips:
            self.assertIn(clip["source_archive_sha256"], content)
            self.assertIn(clip["id"], content)
        for tag, attrs in parsed.elements:
            self.assertNotEqual(tag, "script")
            for name in ["src", "href"]:
                if name in attrs:
                    self.assertFalse(attrs[name].startswith(("http:", "https:", "//", "javascript:")))

    def test_front_render_and_matching_metadata_are_preferred(self):
        _, _, _, video = self.fixture()
        (self.run / "learned_policy_front.mp4").write_bytes(b"synthetic-test-placeholder")
        write_json(self.run / "learned_policy_front.json", video)
        for i in range(6):
            (self.run / f"front_policy_preview_{i+1}.png").write_bytes(b"synthetic-test-placeholder")
        content = build_report(self.run)
        parsed = InspectHTML(content)
        self.assertEqual([a["src"] for tag, a in parsed.elements if tag == "video"], ["learned_policy_front.mp4"])
        self.assertEqual([a["src"] for tag, a in parsed.elements if tag == "img"], [f"front_policy_preview_{i+1}.png" for i in range(6)])
        self.assertIn('href="learned_policy_front.mp4#t=40.000,48.000"', content)

    def test_unattested_front_video_does_not_inherit_original_video_claim(self):
        self.fixture()
        (self.run / "learned_policy_front.mp4").write_bytes(b"synthetic-test-placeholder")
        content = build_report(self.run)
        self.assertIn("learned_policy_front.json：未取得", content)
        self.assertNotIn("学習済みPPOがMuJoCo", content)
        self.assertNotIn("#t=", content)

    def test_failed_or_incomplete_evaluation_stays_visible(self):
        result, _, _, _ = self.fixture()
        result["learned_policy"]["criterion_passed"] = False
        result["learned_policy"]["all_clips_completed"] = False
        result["learned_policy"]["episodes"][0]["completed"] = False
        result["learned_vs_PD_rmse_improvement_percent"] = -25.
        write_json(self.run / "evaluation.json", result)
        content = build_report(self.run)
        self.assertIn("未達成", content)
        self.assertIn("未完走", content)
        self.assertIn("5 / 6", content)
        self.assertIn("-25.00%", content)
        self.assertIn("誤差の大小だけで優劣を判断できません", content)

    def test_peak_pose_errors_and_observed_speed_are_not_hidden_by_average_rmse(self):
        result, _, clips, _ = self.fixture()
        result["learned_policy"]["episodes"][4]["peak_abs_error_rad"] = .701404863
        result["learned_policy"]["episodes"][4]["peak_actual_joint_speed_rad_s"] = 4.593556757
        write_json(self.run / "evaluation.json", result)
        write_json(self.run / "error_diagnostics.json", {"clips": [
            {"id": clips[4]["id"], "worst_sample": {"absolute_error_rad": .701404863,
             "joint": "left_shoulder_pitch_joint", "conditioned_time_seconds": 34.68,
             "reference_frame": 1734, "target_rad": -.80235815, "actual_rad": -.10095329}},
            {"id": clips[5]["id"], "worst_sample": {"absolute_error_rad": .449338252,
             "joint": "waist_pitch_joint", "conditioned_time_seconds": 18.24,
             "reference_frame": 912, "target_rad": -.0914892, "actual_rad": .35784905}}]})
        content = build_report(self.run)
        self.assertIn("40.19°", content)
        self.assertIn("25.75°", content)
        self.assertIn("4.594 rad/s", content)
        self.assertIn("left_shoulder_pitch_joint", content)
        self.assertIn("waist_pitch_joint", content)
        self.assertIn("平均誤差の合格は、各瞬間の姿勢が十分に一致したことを意味しません", content)
        self.assertIn("実際の関節速度がその値以下になる保証はありません", content)
        self.assertIn("50Hzの制御・評価時点", content)

    def test_json_text_is_escaped_and_invalid_results_are_unavailable(self):
        result, _, _, _ = self.fixture()
        result["learned_policy"]["criterion"] = '<script>alert("test")</script>'
        write_json(self.run / "evaluation.json", result)
        content = build_report(self.run)
        self.assertIn("&lt;script&gt;", content)
        self.assertFalse(any(tag == "script" for tag, _ in InspectHTML(content).elements))
        (self.run / "evaluation.json").write_text('{"result": NaN}', encoding="utf-8")
        self.assertIn("evaluation.json：読み取り失敗", build_report(self.run))

    def test_report_write_preserves_inputs_and_prevents_json_overwrite(self):
        self.fixture()
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.run.rglob("*") if p.is_file()}
        path = write_report(self.run)
        self.assertEqual(path, self.run / "report.html")
        self.assertTrue(path.read_text(encoding="utf-8").startswith("<!doctype html>"))
        for p, digest in original.items():
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), digest)
        with self.assertRaisesRegex(ValueError, ".html report"):
            write_report(self.run, self.run / "evaluation.json")
        with self.assertRaisesRegex(ValueError, ".html report"):
            write_report(self.run, self.run.parent / "elsewhere.html")


if __name__ == "__main__":
    unittest.main(verbosity=2)
