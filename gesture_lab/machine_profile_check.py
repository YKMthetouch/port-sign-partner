"""Pure rejection of known G1 machine/profile mismatches; never selects a profile.

Unitree publishes Machine Type in the official app under Device > Data >
Robot > Machine Type. A matching number proves neither the attached hand's
mass/geometry nor arm_sdk firmware compatibility. No SDK, network or file IO.
"""
from __future__ import annotations

SOURCE_COMMIT='ed3803887b2690d445b534084df0c50d7507d76a'
SOURCE_URL=('https://github.com/unitreerobotics/unitree_ros/blob/'+SOURCE_COMMIT+
            '/robots/g1_description/README.md')
SOURCE_SHA256='44b09b105d13733d726bd8535b7a6ee92045dde07a412cf7963d7604559588fa'
PROFILES=('g1_23_arms10','g1_29_arms14')

# (explicitly documented body profile, model name, wrist motor, deprecated).
_MACHINES={
    1:('g1_23_arms10','g1_23dof',None,True),
    2:('g1_29_arms14','g1_29dof','4010',True),
    3:('g1_29_arms14','g1_29dof_lock_waist','4010',True),
    4:('g1_23_arms10','g1_23dof_rev_1_0',None,False),
    5:('g1_29_arms14','g1_29dof_rev_1_0','4010',False),
    6:('g1_29_arms14','g1_29dof_lock_waist_rev_1_0','4010',False),
    10:('g1_23_arms10','g1_23dof_mode_10',None,False),
    11:('g1_29_arms14','g1_29dof_mode_11','4010',False),
    12:('g1_29_arms14','g1_29dof_mode_12','4010',False),
    13:('g1_29_arms14','g1_29dof_mode_13','5010',False),
    14:('g1_29_arms14','g1_29dof_mode_14','5010',False),
    15:('g1_29_arms14','g1_29dof_mode_15','5010',False),
    16:('g1_29_arms14','g1_29dof_mode_16','5010',False),
    18:('g1_29_arms14','g1_29dof_mode_18','5010',False),
}
_EXCLUDED={9:'g1_dual_arm',23:'g1_pl_31dof'}


class MachineProfileError(ValueError):
    def __init__(self,code,message):
        self.code=code
        super().__init__(code+': '+message)


def require_machine_profile(profile:str,mode_machine:int)->dict:
    """Validate the caller's explicit selection, or fail closed.

    Do not infer a hardware profile from 35 serialized motor slots, zero
    readings, EDU branding, or the mode number alone. The caller still makes
    and reviews the selection; this check rejects documented contradictions.
    """
    if profile not in PROFILES:
        raise MachineProfileError('invalid_selected_profile','Explicit supported G1 arm profile required')
    if type(mode_machine) is not int or not 0<=mode_machine<=255:
        raise MachineProfileError('invalid_machine_type','Machine Type must be an integer byte, not a boolean')
    if mode_machine in _EXCLUDED:
        raise MachineProfileError('unsupported_machine_variant',_EXCLUDED[mode_machine]+' is outside these two trial profiles')
    row=_MACHINES.get(mode_machine)
    if row is None:
        raise MachineProfileError('unknown_machine_type','Machine Type is not in the pinned official mapping')
    expected,model,wrist,deprecated=row
    if profile!=expected:
        raise MachineProfileError('machine_profile_mismatch','Selected profile contradicts the documented Machine Type')
    ten=profile=='g1_23_arms10'
    legacy_mode=1 if ten else 2
    return {
        'format':'g1_machine_profile_check/v1','selected_profile':profile,'mode_machine':mode_machine,
        'joint_count_compatible':True,'automatic_profile_selection':False,
        'documented_model':model,'documented_wrist_pitch_yaw_motor':wrist,
        'documented_model_deprecated':deprecated,
        'source_url':SOURCE_URL,'source_commit':SOURCE_COMMIT,'source_sha256':SOURCE_SHA256,
        'upstream_source_xml':{
            'filename':'g1_23dof.xml' if ten else 'g1_29dof.xml',
            'documented_legacy_machine_type':legacy_mode,
            'hand_geometry':'rubber hand fused with wrist-roll body' if ten else 'rubber hand visual geometry on wrist-yaw body',
            'rubber_hand_collision_enabled':ten,
            'collision_scope':('Native23 upstream XML enables rubber-hand convex collision; fingers and other attachments are absent'
                if ten else 'Unmodified upstream native29 XML has visual-only rubber hands; this does not describe a derived candidate model'),
            'terminal_body_mass_kg_per_side':.356929 if ten else .254576,
            'mass_scope':'Source XML terminal body including fixed rubber hand, not the entire arm or a payload allowance',
        },
        'same_documented_legacy_model_type':mode_machine==legacy_mode,
        'candidate_physics_model_resolved':False,
        'candidate_rubber_hand_collision_enabled':None,
        'candidate_physics_evidence_location':'artifact.physics_model and its hash-bound replay/alignment report',
        'candidate_physics_scope':'This pure DOF check does not read a candidate. A derived native29 model may explicitly enable rubber-hand collision; use its separate physics evidence.',
        'dexterous_hand_mass_and_geometry_modelled':False,
        'hardware_model_revision_verified':False,'hand_configuration_verified':False,
        'firmware_arm_sdk_verified':False,'robot_execution_allowed':False,
        'required_onsite_checks':[
            'Compare official app Machine Type with fresh read-only lowstate.mode_machine',
            'Check actual hand, payload and wrist motor/model revision against the simulation model',
            'Verify arm_sdk acquisition, tracking and release with the installed controller while stationary',
        ],
    }
