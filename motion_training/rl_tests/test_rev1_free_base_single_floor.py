"""Rev1 ground normalization must preserve all robot inertia and DOFs."""
from pathlib import Path
import sys
import json
import unittest
import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arms_standing_rev1_single_floor import single_floor
from physics_model_reference import resolve_physics_model,file_sha

ROOT=Path(__file__).resolve().parents[2]


class Rev1SingleFloorTest(unittest.TestCase):
    def test_one_ground_with_robot_inertia_and_native_dofs_preserved(self):
        p=ROOT/'motion_training/runs/official_rev1_transfer_20261129/arms14/model_full29_inherited_motor/physics_model.json'
        spec=json.loads(p.read_text(encoding='utf8'));path=resolve_physics_model(spec,profile='g1_29_arms14')
        before=file_sha(path);original=mujoco.MjModel.from_xml_path(str(path))
        model,meta,_=single_floor(path,fixed_chest=False,ground=True)
        self.assertEqual(sum(int(t)==int(mujoco.mjtGeom.mjGEOM_PLANE) for t in model.geom_type),1)
        self.assertEqual((model.nq,model.nv,model.nu),(36,35,29))
        self.assertEqual(meta['source_model_sha256'],spec['sha256'])
        for name in ('body_mass','body_inertia','body_pos','body_quat','dof_armature','dof_damping','dof_frictionloss','actuator_ctrlrange'):
            np.testing.assert_array_equal(getattr(model,name),getattr(original,name),err_msg=name)
        self.assertEqual(file_sha(path),before)


if __name__=='__main__':unittest.main()
