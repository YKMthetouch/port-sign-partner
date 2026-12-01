"""A revision transfer never silently changes robot identity or source frames."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'motion_training'),str(ROOT/'gesture_lab')]
from onsite_alignment import select_alignment_model


class RevisionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.original=(Path('legacy.xml'),{'format':'source-model'},'original')
        self.source=patch('onsite_alignment.select_physics_model',return_value=self.original)
        self.source.start();self.addCleanup(self.source.stop)
        self.spec={'format':'g1_physics_model/v1','profile':'g1_29_arms14','model_builder':'rev1_model',
            'model_revision':'official_rev_1_0','applicable_mode_machine':[5],
            'rubber_hand_collision_enabled':True,'hardware_geometry_verified':False,
            'motor_dynamics':{'source':'explicitly inherited, not identified on hardware'}}
        self.loader=patch('onsite_alignment.load_json',return_value=(self.spec,'a'*64))
        self.loader.start();self.addCleanup(self.loader.stop)
        self.resolver=patch('onsite_alignment.resolve_physics_model',return_value=Path('rev1.xml'))
        self.resolve=self.resolver.start();self.addCleanup(self.resolver.stop)

    def select(self,mode=5,**options):
        return select_alignment_model({'profile':'g1_29_arms14'},{'mode_machine':mode},**options)

    def test_real_revision_requires_explicit_selection_and_legacy_stays_unchanged(self):
        with self.assertRaisesRegex(ValueError,'explicitly selected'):self.select()
        self.assertEqual(self.select(2),self.original)
        self.assertEqual(self.select(5,allow_legacy_fixture=True),self.original)

    def test_matching_explicit_model_retains_motor_assumptions(self):
        result=self.select(physics_model_path=Path('spec.json'))
        self.assertEqual(result[1],self.spec)
        self.resolve.assert_called_once_with(self.spec,profile='g1_29_arms14')

    def test_locked_waist_or_other_revision_is_not_silently_accepted(self):
        for mode in (2,3,4,6,13):
            with self.assertRaisesRegex(ValueError,'does not match'):
                self.select(mode,physics_model_path=Path('spec.json'))

    def test_hand_omission_or_unbound_revision_is_rejected(self):
        for key,value in (('rubber_hand_collision_enabled',False),('model_builder','other'),
                          ('applicable_mode_machine',[5,6]),('hardware_geometry_verified',True)):
            previous=self.spec[key];self.spec[key]=value
            with self.assertRaisesRegex(ValueError,'does not match'):
                self.select(physics_model_path=Path('spec.json'))
            self.spec[key]=previous


if __name__=='__main__':unittest.main()
