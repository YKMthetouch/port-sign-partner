"""Offline revision-bound model and immutable source checks."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'motion_training'))
import arms_model
import arms10_model
import rev1_model
from physics_model_reference import resolve_physics_model

RUN=ROOT/'motion_training/runs/official_rev1_transfer_20261129'

class RevisionModelTests(unittest.TestCase):
    def spec(self,part):
        return json.loads((RUN/part/'model_inherited_motor/physics_model.json').read_bytes())

    def test_native14_existing_builder_physics_matches_explicit_revision(self):
        spec=self.spec('arms14');path=resolve_physics_model(spec,profile='g1_29_arms14')
        a=arms_model.build_model(path)[0];b=rev1_model.build_model(path,profile='g1_29_arms14')[0]
        self.assertEqual((a.nq,a.nv,a.nu),(14,14,14))
        for field in ('body_pos','body_quat','body_mass','body_inertia','body_ipos','body_iquat',
                      'jnt_axis','jnt_pos','jnt_range','dof_armature','dof_damping','dof_frictionloss',
                      'actuator_trnid','actuator_ctrlrange','geom_pos','geom_quat','geom_contype','geom_conaffinity'):
            np.testing.assert_allclose(getattr(a,field),getattr(b,field),atol=1e-13,rtol=0,err_msg=field)

    def test_native10_dispatch_requires_exact_declared_revision(self):
        spec=self.spec('native10');path=resolve_physics_model(spec,profile='g1_23_arms10')
        before=hashlib.sha256(path.read_bytes()).hexdigest()
        a,meta,_=arms10_model.build_model(path);b=rev1_model.build_model(path,profile='g1_23_arms10')[0]
        self.assertEqual((a.nq,a.nv,a.nu),(10,10,10));self.assertEqual(meta['applicable_mode_machine'],[4])
        np.testing.assert_array_equal(a.body_mass,b.body_mass)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)

    def copied_model(self,directory,changes=None):
        spec=self.spec('native10');source=ROOT/spec['path'];target=Path(directory)/source.name
        shutil.copyfile(source,target)
        spec['path']=target.relative_to(ROOT).as_posix()
        spec.update(changes or {})
        (target.parent/'physics_model.json').write_text(json.dumps(spec))
        return target

    def test_model_name_without_spec_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=RUN) as directory:
            target=self.copied_model(directory);(target.parent/'physics_model.json').unlink()
            with self.assertRaisesRegex(ValueError,'specification'):arms10_model.build_model(target)

    def test_wrong_machine_type_and_false_hand_collision_rejected(self):
        for changes in ({'applicable_mode_machine':[5]},{'rubber_hand_collision_enabled':False}):
            with self.subTest(changes=changes),tempfile.TemporaryDirectory(dir=RUN) as directory:
                target=self.copied_model(directory,changes)
                with self.assertRaises(ValueError):arms10_model.build_model(target)

    def test_changed_xml_rejected(self):
        with tempfile.TemporaryDirectory(dir=RUN) as directory:
            target=self.copied_model(directory)
            target.write_bytes(target.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):arms10_model.build_model(target)

    def test_rigid_body_inertia_is_official_and_motor_assumptions_explicit(self):
        for part,profile in [('native10','g1_23_arms10'),('arms14','g1_29_arms14')]:
            with self.subTest(profile=profile):
                spec=self.spec(part);path=resolve_physics_model(spec,profile=profile)
                source=mujoco.MjModel.from_xml_path(str(ROOT/spec['official_source_path']))
                target=mujoco.MjModel.from_xml_path(str(path))
                for field in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','jnt_range'):
                    np.testing.assert_array_equal(getattr(source,field),getattr(target,field),err_msg=field)
                self.assertFalse(spec['motor_dynamics']['verified_on_target_revision'])
                self.assertFalse(spec['hardware_geometry_verified'])
                self.assertTrue(spec['rubber_hand_collision_enabled'])
                for name in rev1_model.PROFILES[profile][2]:
                    jid=mujoco.mj_name2id(target,mujoco.mjtObj.mjOBJ_JOINT,name)
                    aid=int(np.flatnonzero(target.actuator_trnid[:,0]==jid)[0])
                    np.testing.assert_array_equal(target.actuator_ctrlrange[aid],target.jnt_actfrcrange[jid])

if __name__=='__main__':unittest.main()
