"""Pinned official rev1 physics assets, with explicit fixed-chest derivation.

Only Machine Type 4 (23 DOF) and 5 (29 DOF) are described here. This does not
identify a real robot or prove firmware/hand compatibility. No robot SDK.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from arms_model import ROOT, NEUTRAL, _quat_product, _number_text
from motion_contract import JOINT_NAMES
from physics_model_reference import make_physics_model_reference, resolve_physics_model

REFERENCE = ROOT/'motion_training/reference/official_rev1_20261129'
COMMIT = 'ed3803887b2690d445b534084df0c50d7507d76a'
PROFILES = {'g1_23_arms10':(23,4,tuple(JOINT_NAMES[i] for i in list(range(15,20))+list(range(22,27)))),
            'g1_29_arms14':(29,5,tuple(JOINT_NAMES[15:]))}

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare_model(output, profile, *, inherit_training_motor_dynamics=False):
    """Copy pinned official XML, enable official hand collision and motor bounds.

    Source joint actuatorfrcrange is copied to each unit-gear motor ctrlrange;
    this retains the official torque bound in the existing replay interface.
    No inertia, body origin, shape, joint range, or joint axis is estimated.
    """
    dof,mode,names=PROFILES[profile]
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    sources=json.loads((REFERENCE/'sources.json').read_bytes())
    for row in sources['files']:
        if digest(REFERENCE/row['path'])!=row['sha256']:raise ValueError('Pinned official source changed')
    source=REFERENCE/f'g1_{dof}dof_rev_1_0.xml'
    root=ET.fromstring(source.read_bytes())
    root.find('compiler').set('meshdir',str((REFERENCE/'meshes').resolve()))
    joints={j.get('name'):j for j in root.findall('.//joint')}
    motor_changes=[];motor_dynamics=None
    for motor in root.findall('./actuator/motor'):
        joint=joints[motor.get('joint')]; bounds=joint.get('actuatorfrcrange')
        if bounds is None:raise ValueError('Official motor torque bounds missing')
        motor.set('ctrlrange',bounds);motor.set('ctrllimited','true')
        motor_changes.append({'joint':motor.get('joint'),'ctrlrange_from_official_joint':bounds})
    if inherit_training_motor_dynamics:
        # These are official *legacy simulation* values, not rev1 measurements.
        # The otherwise unparameterized ROS XML omits rotor dynamics entirely.
        import arms10_model, arms_model
        legacy_module=arms10_model if dof==23 else arms_model
        legacy,_,_=legacy_module.build_model()
        parameters=[]
        for name in names:
            jid=mujoco.mj_name2id(legacy,mujoco.mjtObj.mjOBJ_JOINT,name)
            vid=int(legacy.jnt_dofadr[jid])
            values={'armature':float(legacy.dof_armature[vid]),
                'damping':float(legacy.dof_damping[vid]),'frictionloss':float(legacy.dof_frictionloss[vid])}
            for key,value in values.items():joints[name].set(key,format(value,'.17g'))
            parameters.append({'joint':name,**values})
        motor_dynamics={'status':'assumed_legacy_official_simulation_parameters',
            'source_path':legacy_module.MODEL_PATH.relative_to(ROOT).as_posix(),
            'source_sha256':digest(legacy_module.MODEL_PATH),
            'source_commit':'1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d',
            'verified_on_target_revision':False,'verified_on_robot':False,'joints':parameters}
    hand_added=[]
    if dof==29:
        for side in ('left','right'):
            body=root.find(".//body[@name='"+side+"_wrist_yaw_link']")
            visual=[g for g in body.findall('geom') if g.get('mesh')==side+'_rubber_hand']
            if len(visual)!=1 or visual[0].get('contype')!='0':raise ValueError('Official hand geometry contract changed')
            geom=copy.deepcopy(visual[0]);geom.set('name',side+'_rubber_hand_collision')
            geom.set('contype','1');geom.set('conaffinity','1');geom.set('group','3')
            # Explicit source inertial remains authoritative; density=0 avoids double mass.
            body.append(geom);hand_added.append(side+'_rubber_hand')
    path=output/f'g1_{dof}dof_rev1_hand_collision.xml'
    with path.open('x',encoding='utf8') as stream:stream.write(ET.tostring(root,encoding='unicode'))
    spec=make_physics_model_reference(path,output/'mesh_manifest.json',profile=profile,
        hand_model='official_unitree_rubber_hand_convex',rubber_hand_collision_enabled=True)
    spec.update(model_builder='rev1_model',model_revision='official_rev_1_0',
        applicable_mode_machine=[mode],source_repository_commit=COMMIT,
        official_source_path=source.relative_to(ROOT).as_posix(),official_source_sha256=digest(source),
        changes_from_official={'motor_ctrlrange_copied_from_joint':motor_changes,
            'added_collision_for_existing_visual_hand_meshes':hand_added,
            'rigid_body_inertia_or_geometry_modified':False,
            'motor_dynamics_assumption':motor_dynamics},
        motor_dynamics=motor_dynamics,
        hand_geometry_requires_onsite_confirmation=True)
    (output/'physics_model.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    return spec

def build_model(path, *, profile):
    dof,mode,names=PROFILES[profile];path=Path(path).resolve();raw=path.read_bytes()
    root=ET.fromstring(raw)
    if root.get('model')!=f'g1_{dof}dof_rev_1_0':raise ValueError('Expected exact official revision/profile')
    root.find('compiler').set('meshdir',str((path.parent/root.find('compiler').get('meshdir','')).resolve()))
    original=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(original)
    native_names=tuple(JOINT_NAMES[:15])+names if dof==29 else tuple(JOINT_NAMES[:13])+names
    native_indices=list(range(29)) if dof==29 else list(range(13))+list(range(15,20))+list(range(22,27))
    jids=np.array([mujoco.mj_name2id(original,mujoco.mjtObj.mjOBJ_JOINT,n) for n in native_names])
    if np.any(jids<0) or original.nu!=dof:raise ValueError('Official native model DOF mismatch')
    data.qpos[original.jnt_qposadr[jids]]=NEUTRAL[native_indices];mujoco.mj_forward(original,data)
    locked=set(native_names)-set(names)
    for body in root.findall('.//worldbody//body'):
        joints=[j for j in body if j.tag in ('joint','freejoint')]
        remove=[j for j in joints if j.tag=='freejoint' or j.get('type')=='free' or j.get('name') in locked]
        if not remove:continue
        if len(remove)!=len(joints):raise ValueError('Mixed moving/locked body')
        bid=mujoco.mj_name2id(original,mujoco.mjtObj.mjOBJ_BODY,body.get('name'))
        parent=int(original.body_parentid[bid]);rotation=data.xmat[parent].reshape(3,3)
        body.set('pos',_number_text(rotation.T@(data.xpos[bid]-data.xpos[parent])))
        inverse=data.xquat[parent].copy();inverse[1:]*=-1
        body.set('quat',_number_text(_quat_product(inverse,data.xquat[bid])))
        for joint in remove:body.remove(joint)
    for container in ('actuator','sensor'):
        element=root.find(container)
        if element is not None:
            for item in list(element):
                if item.get('joint') in locked:element.remove(item)
    for key in root.findall('keyframe'):root.remove(key)
    xml=ET.tostring(root,encoding='unicode');model=mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep=.002;model.opt.gravity[:]=[0,0,-9.81];model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if (model.nq,model.nv,model.nu)!=(len(names),)*3:raise ValueError('Unexpected fixed-chest DOF')
    metadata={'source_model_sha256':hashlib.sha256(raw).hexdigest(),
        'derived_model_sha256':hashlib.sha256(xml.encode()).hexdigest(),'model_builder':'rev1_model',
        'model_revision':'official_rev_1_0','applicable_mode_machine':[mode],'profile':profile,
        'arm_joint_names':names,'fixed_chest':True,'firmware_balance_simulated':False,
        'hardware_verified':False,'robot_commands_sent':False,
        'official_rigid_body_geometry_and_inertia_retained':True,'rubber_hand_collision_enabled':True}
    return model,metadata,xml

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--profile',choices=PROFILES,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    spec=prepare_model(args.output,args.profile)
    model,meta,_=build_model(resolve_physics_model(spec,profile=args.profile),profile=args.profile)
    print(json.dumps({'spec':spec,'metadata':meta,'nq':model.nq,'nv':model.nv,'nu':model.nu},indent=2))
