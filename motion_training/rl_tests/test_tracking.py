"""Independent offline checks using the six supplied, hash-bound recordings.

These tests exercise physics/state transitions and data provenance. They do not
train a policy and never import a robot transport or SDK.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "motion_training"))
from motion_contract import JOINT_NAMES
from tracking_dataset import load_dataset, prepare_dataset
from tracking_env import G1TrackingEnv, fixed_model

CATALOG = ROOT / "motion_training/runs/capsules_20261128_v2/catalog.json"
MODEL = ROOT / "integrations/motion_rl/models/unitree_g1/g1_29dof.xml"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory(prefix="g1_tracking_tests_")
        cls.base = Path(cls.workspace.name)
        cls.catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
        cls.source_paths = [CATALOG, MODEL] + [CATALOG.parent / c["candidate_reference"] for c in cls.catalog["clips"]]
        cls.source_paths += list((ROOT / "motion").glob("*.zip"))
        cls.original_hashes = {str(p): sha(p) for p in cls.source_paths}
        cls.dataset_dir = cls.base / "conditioned"
        cls.report = prepare_dataset(CATALOG, cls.dataset_dir)
        cls.loaded_report, cls.arrays = load_dataset(cls.dataset_dir)

    @classmethod
    def tearDownClass(cls):
        changed = [p for p, digest in cls.original_hashes.items() if sha(p) != digest]
        cls.workspace.cleanup()
        if changed:
            raise AssertionError(f"Original inputs were modified: {changed}")

    def env(self, **kwargs):
        env = G1TrackingEnv(MODEL, self.dataset_dir, **kwargs)
        self.addCleanup(env.close)
        return env

    def mutated_dataset(self, change_report=None, change_arrays=None):
        holder = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(holder.cleanup)
        target = Path(holder.name)
        report = deepcopy(self.report)
        arrays = {clip["array_key"]: arr.copy() for clip, arr in zip(report["clips"], self.arrays)}
        if change_arrays:
            change_arrays(arrays)
        np.savez_compressed(target / "dataset.npz", **arrays)
        report["dataset_sha256"] = sha(target / "dataset.npz")
        if change_report:
            change_report(report)
        write_json(target / "dataset.json", report)
        return target

    def test_all_six_catalog_clips_are_conditioned_without_changing_sources(self):
        self.assertEqual(len(self.report["clips"]), 6)
        self.assertEqual(self.report["source_catalog_sha256"], sha(CATALOG))
        self.assertEqual(self.report["fps"], 50)
        self.assertFalse(self.report["source_mapping_verified"])
        self.assertFalse(self.report["robot_execution_allowed"])
        self.assertFalse(self.report["training_performed"])
        for original, clip, q in zip(self.catalog["clips"], self.report["clips"], self.arrays):
            self.assertEqual(clip["id"], original["id"])
            self.assertEqual(clip["source_archive_sha256"], original["archive_sha256"])
            self.assertEqual(clip["source_reference_sha256"], original["reference_sha256"])
            self.assertEqual(clip["source_frames"], original["frame_count"])
            self.assertEqual(clip["source_fps"], original["fps"])
            self.assertGreater(clip["duration_seconds"], clip["source_duration_seconds"])
            self.assertTrue(np.isfinite(q).all())
            self.assertFalse(clip["angle_clipping_applied"])
            self.assertLessEqual(clip["upper_body_peak_reference_speed_rad_s"], 1.001)
            self.assertLessEqual(clip["upper_body_peak_reference_acceleration_rad_s2"], 4.001)
            np.testing.assert_array_equal(q[:, :12], np.broadcast_to(q[0, :12], q[:, :12].shape))
        for path, digest in self.original_hashes.items():
            self.assertEqual(sha(path), digest)

    def test_dataset_bytes_are_bound_to_manifest(self):
        target = self.mutated_dataset()
        with (target / "dataset.npz").open("ab") as stream:
            stream.write(b"unexpected mutation")
        with self.assertRaisesRegex(ValueError, "identity"):
            load_dataset(target)

    def test_loader_rejects_nonfinite_even_with_matching_file_hash(self):
        for bad in [float("nan"), float("inf")]:
            with self.subTest(value=bad):
                target = self.mutated_dataset(change_arrays=lambda a: a["clip_0"].__setitem__((1, 15), bad))
                with self.assertRaisesRegex(ValueError, "target array"):
                    load_dataset(target)

    def test_loader_rejects_joint_order_and_shape_changes(self):
        target = self.mutated_dataset(change_report=lambda r: r["joint_names"].reverse())
        with self.assertRaisesRegex(ValueError, "joint order"):
            load_dataset(target)
        target = self.mutated_dataset(change_arrays=lambda a: a.__setitem__("clip_0", a["clip_0"][:, :28]))
        with self.assertRaisesRegex(ValueError, "target array"):
            load_dataset(target)

    def test_loader_rejects_incompatible_rates_and_conditional_scope(self):
        cases = [("fps", 25), ("fps", None),
                 ("source_mapping_verified", True), ("source_mapping_verified", None),
                 ("robot_execution_allowed", True), ("robot_execution_allowed", None)]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                target = self.mutated_dataset(change_report=lambda r: r.__setitem__(field, value))
                with self.assertRaisesRegex(ValueError, "rate or conditional scope"):
                    load_dataset(target)
        for mutate in [lambda r: r["clips"][0].__setitem__("fps", 25),
                       lambda r: r["clips"][0].__setitem__("frames", 1),
                       lambda r: r.__setitem__("clips", [])]:
            target = self.mutated_dataset(change_report=mutate)
            with self.assertRaisesRegex(ValueError, "clip timing"):
                load_dataset(target)

    def test_source_hash_failure_and_existing_output_do_not_replace_data(self):
        with self.assertRaisesRegex(ValueError, "output exists"):
            prepare_dataset(CATALOG, self.dataset_dir)
        existing = sha(self.dataset_dir / "dataset.npz")
        fake_dir = self.base / "tampered_catalog"
        fake_dir.mkdir()
        catalog = deepcopy(self.catalog)
        catalog["clips"] = [catalog["clips"][0]]
        reference = CATALOG.parent / catalog["clips"][0]["candidate_reference"]
        shutil.copyfile(reference, fake_dir / "reference.json")
        catalog["clips"][0]["candidate_reference"] = "reference.json"
        catalog["clips"][0]["reference_sha256"] = "0" * 64
        write_json(fake_dir / "catalog.json", catalog)
        with self.assertRaisesRegex(ValueError, "hash/path"):
            prepare_dataset(fake_dir / "catalog.json", fake_dir / "output")
        self.assertEqual(sha(self.dataset_dir / "dataset.npz"), existing)

    def test_source_joint_names_are_used_to_reorder_not_assumed(self):
        original = json.loads(self.source_paths[2].read_text(encoding="utf-8"))
        original["frames"] = original["frames"][:31]
        original["source"] = {"capture": "synthetic permutation test", "retarget_method": "test fixture only", "synthetic": True}
        results = []
        for reverse in [False, True]:
            d = self.base / ("permuted" if reverse else "canonical")
            d.mkdir()
            reference = deepcopy(original)
            if reverse:
                reference["joint_names"].reverse()
                for frame in reference["frames"]:
                    frame["joint_positions"].reverse()
            write_json(d / "reference.json", reference)
            catalog = {"format": "g1_conditional_capsule_dataset/v1", "source_mapping_verified": False,
                       "clips": [{"id": "synthetic", "candidate_reference": "reference.json",
                                  "reference_sha256": sha(d / "reference.json"), "archive_sha256": "synthetic-test"}]}
            write_json(d / "catalog.json", catalog)
            prepare_dataset(d / "catalog.json", d / "output")
            results.append(load_dataset(d / "output")[1][0])
        np.testing.assert_array_equal(results[0], results[1])

    def test_model_is_fixed_with_gravity_and_official_named_motor_limits(self):
        model, source_sha, _ = fixed_model(MODEL)
        self.assertEqual(source_sha, sha(MODEL))
        self.assertEqual((model.nq, model.nv, model.nu), (29, 29, 29))
        self.assertFalse(np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE))
        np.testing.assert_array_equal(model.opt.gravity, [0, 0, -9.81])
        env = self.env()
        original = mujoco.MjModel.from_xml_path(str(MODEL))
        for i, name in enumerate(JOINT_NAMES):
            original_jid = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_JOINT, name)
            np.testing.assert_array_equal(env.model.jnt_range[env.jids[i]], original.jnt_range[original_jid])
            self.assertEqual(int(env.model.actuator_trnid[env.aids[i], 0]), env.jids[i])
            for clip in self.arrays:
                self.assertTrue(np.all(clip[:, i] >= env.low[i] - 1e-5))
                self.assertTrue(np.all(clip[:, i] <= env.high[i] + 1e-5))

    def test_target_outside_official_limit_is_rejected_without_clipping(self):
        env = self.env()
        bad_angle = env.high[15] + .1
        target = self.mutated_dataset(change_arrays=lambda a: a["clip_0"].__setitem__((0, 15), bad_angle))
        with self.assertRaisesRegex(ValueError, "official model limits"):
            G1TrackingEnv(MODEL, target)
        self.assertEqual(load_dataset(target)[1][0][0, 15], bad_angle)

    def test_repeat_seed_actions_produce_identical_trajectories(self):
        env = self.env(training=True)
        actions = np.random.default_rng(19).uniform(-.1, .1, (15, 17))
        def rollout():
            obs, info = env.reset(seed=182, options={"clip_index": 2, "start_frame": 30})
            states = [(obs.copy(), env.data.qpos.copy(), env.data.qvel.copy())]
            for action in actions:
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(info["robot_commands_sent"])
                self.assertLessEqual(info["peak_motor_fraction"], 1.0000001)
                states.append((obs.copy(), env.data.qpos.copy(), env.data.qvel.copy()))
                if terminated or truncated:
                    break
            return states
        first, second = rollout(), rollout()
        self.assertEqual(len(first), len(second))
        self.assertGreater(len(first), 2)
        for a, b in zip(first, second):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_step_advances_actual_physics_and_does_not_write_kinematic_state(self):
        env = self.env(training=False)
        env.reset(seed=6, options={"clip_index": 0, "start_frame": 0, "initial_noise": 0})
        q = env.data.qpos.copy()
        # A kinematic target assignment in step would move qpos even with the
        # physics call suppressed. Actual state transitions must depend on it.
        with patch("tracking_env.mujoco.mj_step", return_value=None) as stub:
            env.step(np.zeros(17))
        self.assertEqual(stub.call_count, env.substeps)
        np.testing.assert_array_equal(env.data.qpos, q)
        self.assertEqual(env.data.time, 0)
        env.reset(seed=6, options={"clip_index": 0, "start_frame": 0, "initial_noise": 0})
        real_step = mujoco.mj_step
        with patch("tracking_env.mujoco.mj_step", wraps=real_step) as calls:
            _, _, _, _, info = env.step(np.full(17, .2))
        self.assertEqual(calls.call_count, env.substeps)
        self.assertAlmostEqual(env.data.time, env.dt)
        self.assertGreater(float(np.max(np.abs(env.data.qpos - q))), 1e-5)
        self.assertEqual(info["physics_steps"], env.substeps)
        self.assertEqual(info["numerical_warnings"], 0)

    def test_invalid_actions_are_rejected_before_physics(self):
        env = self.env()
        env.reset(seed=3, options={"clip_index": 0, "start_frame": 0})
        for bad in [np.zeros(16), np.zeros(18), np.full(17, np.nan), np.full(17, np.inf)]:
            with self.subTest(shape=bad.shape, finite=bool(np.isfinite(bad).all())):
                state, time = env.data.qpos.copy(), env.data.time
                with self.assertRaisesRegex(ValueError, "policy action"):
                    env.step(bad)
                np.testing.assert_array_equal(env.data.qpos, state)
                self.assertEqual(env.data.time, time)


if __name__ == "__main__":
    unittest.main(verbosity=2)
