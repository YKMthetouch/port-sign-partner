"""Native official 23-DOF G1 model with exactly ten moving arm joints.

The official XML includes six index-padding bodies at z=20m. These detached
dummy bodies and their actuators/sensors are removed explicitly; all geometry,
mass and inertia on the actual 23-DOF robot are retained. Legs/waist/pelvis are
fixed geometrically for this experiment. Firmware balance is not simulated.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from motion_contract import JOINT_NAMES

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/'notes/custom_arm_api/reference/overnight/model_g1_23dof.xml'
ARM_SDK_INDICES=np.array(list(range(15,20))+list(range(22,27)))
ARM_NAMES=tuple(JOINT_NAMES[index] for index in ARM_SDK_INDICES)
NATIVE_NAMES=tuple(JOINT_NAMES[:13])+ARM_NAMES
NEUTRAL=np.array([-.1,0,0,.3,-.2,0]*2+[0,0,0]+[.3,.25,0,.97,.15,0,0]+[.3,-.25,0,.97,-.15,0,0],dtype=float)
NEUTRAL_ARM=NEUTRAL[ARM_SDK_INDICES]
DUMMY_NAMES=('waist_roll','waist_pitch','left_wrist_pitch','left_wrist_yaw','right_wrist_pitch','right_wrist_yaw')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _text(a):return ' '.join(format(float(v),'.17g') for v in a)
def _product(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def build_model(path=MODEL_PATH):
    path=Path(path).resolve();raw=path.read_bytes();root=ET.fromstring(raw)
    if root.get('model')=='g1_23dof_rev_1_0':
        # A filename/model name alone never enables an alternate revision.
        # Require the adjacent, hash-bound asset declaration and exact mode.
        from physics_model_reference import resolve_physics_model
        from rev1_model import build_model as build_rev1
        spec_path=path.parent/'physics_model.json'
        if not spec_path.is_file():raise ValueError('Explicit rev1 physics model specification required')
        spec=json.loads(spec_path.read_bytes())
        if (spec.get('model_builder')!='rev1_model' or spec.get('model_revision')!='official_rev_1_0'
                or spec.get('applicable_mode_machine')!=[4]
                or spec.get('rubber_hand_collision_enabled') is not True
                or resolve_physics_model(spec,profile='g1_23_arms10')!=path):
            raise ValueError('Rev1 native23 physics model contract mismatch')
        model,metadata,xml=build_rev1(path,profile='g1_23_arms10')
        metadata['physics_model']=spec
        return model,metadata,xml
    if root.get('model')!='g1_23dof':raise ValueError('Native official 23-DOF XML required')
    records=json.loads((ROOT/'notes/custom_arm_api/reference/overnight/sources.json').read_text(encoding='utf8'))
    expected=next(row['sha256'] for row in records if row.get('file')=='model_g1_23dof.xml')
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Pinned 23-DOF model changed')
    existing=ROOT/'integrations/motion_rl/models/unitree_g1'
    shared=json.loads((existing/'sources.json').read_text(encoding='utf8'))
    mesh_hashes={Path(row['path']).name:row['sha256'] for row in shared['files'] if row['path'].startswith('meshes/')}
    mesh_hashes.update({Path(row['file']).name:row['sha256'] for row in records if row.get('file','').startswith('meshes/')})
    used=[]
    for mesh in root.findall('./asset/mesh'):
        name=mesh.get('file')
        if path!=MODEL_PATH.resolve():
            # Explicit hash-bound models must use the XML's own mesh tree.
            # The legacy training path keeps its original shared-mesh layout.
            compiler=root.find('compiler')
            meshdir=compiler.get('meshdir','') if compiler is not None else ''
            candidate=path.parent/meshdir/name
        else:
            candidate=existing/'meshes'/name
            if not candidate.is_file():candidate=path.parent/'meshes'/name
        if not candidate.is_file() or sha(candidate)!=mesh_hashes.get(name):raise ValueError('Missing or modified pinned native mesh '+str(name))
        mesh.set('file',str(candidate.resolve()));used.append({'file':name,'sha256':mesh_hashes[name]})
    root.find('compiler').attrib.pop('meshdir',None)
    world=root.find('worldbody');removed=[];dummy_joints=[]
    for name in DUMMY_NAMES:
        body=world.find("body[@name='"+name+"']")
        if body is None or body.get('pos')!='0 0 20' or len(body.findall('joint'))!=1:
            raise ValueError('Official detached dummy-body contract changed')
        dummy_joints.append(body.find('joint').get('name'));world.remove(body);removed.append(name)
    for container in ('actuator','sensor'):
        element=root.find(container)
        if element is not None:
            for item in list(element):
                if item.get('joint') in dummy_joints:element.remove(item)
    for keyframe in root.findall('keyframe'):root.remove(keyframe)
    native=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    if (native.nq,native.nv,native.nu)!=(30,29,23):raise ValueError('Expected native free-base 23 joints')
    data=mujoco.MjData(native)
    jids=np.array([mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_JOINT,name) for name in NATIVE_NAMES])
    native_pose=np.r_[NEUTRAL[:13],NEUTRAL_ARM]
    data.qpos[native.jnt_qposadr[jids]]=native_pose;mujoco.mj_forward(native,data)
    locked=set(NATIVE_NAMES[:13])
    for body in root.findall('.//worldbody//body'):
        joints=[j for j in list(body) if j.tag in ('joint','freejoint')]
        remove=[j for j in joints if j.get('type')=='free' or j.tag=='freejoint' or j.get('name') in locked]
        if not remove:continue
        if len(remove)!=len(joints):raise ValueError('Mixed fixed and active native body')
        bid=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_BODY,body.get('name'));parent=int(native.body_parentid[bid])
        rotation=data.xmat[parent].reshape(3,3);inverse=data.xquat[parent].copy();inverse[1:]*=-1
        body.set('pos',_text(rotation.T@(data.xpos[bid]-data.xpos[parent])))
        body.set('quat',_text(_product(inverse,data.xquat[bid])))
        for joint in remove:body.remove(joint)
    for container in ('actuator','sensor'):
        element=root.find(container)
        if element is not None:
            for item in list(element):
                if item.get('joint') in locked:element.remove(item)
    ET.SubElement(world,'light',{'pos':'1 -1 3','dir':'-1 1 -2','diffuse':'.8 .8 .8'})
    xml=ET.tostring(root,encoding='unicode');model=mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep=.002;model.opt.gravity[:]=[0,0,-9.81]
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if (model.nq,model.nv,model.nu)!=(10,10,10):raise ValueError('Expected ten actual arm joints')
    metadata={'profile':'g1_23_arms10','source_model_sha256':hashlib.sha256(raw).hexdigest(),
        'source_repository_commit':'1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d',
        'derived_model_sha256':hashlib.sha256(xml.encode()).hexdigest(),'native_free_base_joint_count':23,
        'removed_detached_index_padding_bodies_at_z20m':removed,'mesh_sources':used,
        'fixed_chest':True,'locked_native_pose':native_pose[:13].tolist(),'arm_joint_names':list(ARM_NAMES),
        'native_23dof_geometry_and_inertia':True,'simulates_robot_balance_firmware':False,
        'not_29dof_wrist_zero_substitution':True,'hardware_verified':False}
    return model,metadata,xml


def named_indices(model,names=ARM_NAMES):
    jids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names])
    if np.any(jids<0):raise ValueError('Missing native arm joint')
    aids=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j)[0]) for j in jids])
    return jids,model.jnt_qposadr[jids],model.jnt_dofadr[jids],aids
