"""Offline official G1 geometry for arms-only dynamics and floating-base checks.

The fixed experiment removes base/leg/waist DOFs at an explicit pose, not via
state overwrites during simulation. Neither model reproduces robot firmware.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from motion_contract import JOINT_NAMES

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/'integrations/motion_rl/models/unitree_g1/g1_29dof.xml'
ARM_NAMES=JOINT_NAMES[15:]
ARMS=np.arange(15,29)
# SDK order, from the pinned official velocity-policy deployment default pose.
# Used as a repeatable simulation stance, not a commissioned hardware pose.
NEUTRAL=np.array([-.1,0,0,.3,-.2,0]*2+[0,0,0]+[.3,.25,0,.97,.15,0,0]+[.3,-.25,0,.97,-.15,0,0],dtype=float)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _quat_product(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def _number_text(values):return ' '.join(format(float(v),'.17g') for v in values)


def build_model(path=MODEL_PATH, *, fixed_chest=True, ground=False, locked_pose=NEUTRAL):
    path=Path(path).resolve();raw=path.read_bytes();root=ET.fromstring(raw)
    compiler=root.find('compiler');compiler.set('meshdir',str((path.parent/compiler.get('meshdir','')).resolve()))
    reference=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(reference)
    original_jids=np.array([mujoco.mj_name2id(reference,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINT_NAMES])
    pose=np.asarray(locked_pose,dtype=float)
    if pose.shape!=(29,) or not np.isfinite(pose).all():raise ValueError('Invalid locked pose')
    if np.any(pose<reference.jnt_range[original_jids,0]) or np.any(pose>reference.jnt_range[original_jids,1]):raise ValueError('Locked pose outside limits')
    data.qpos[reference.jnt_qposadr[original_jids]]=pose
    mujoco.mj_forward(reference,data)
    if fixed_chest:
        for body in root.findall('.//worldbody//body'):
            joints=[j for j in list(body) if j.tag in ('joint','freejoint')]
            remove=[j for j in joints if j.get('type')=='free' or j.tag=='freejoint' or j.get('name') in JOINT_NAMES[:15]]
            if not remove:continue
            if len(remove)!=len(joints):raise ValueError('Mixed locked/moving joints in body')
            bid=mujoco.mj_name2id(reference,mujoco.mjtObj.mjOBJ_BODY,body.get('name'))
            parent=int(reference.body_parentid[bid])
            parent_R=data.xmat[parent].reshape(3,3)
            body.set('pos',_number_text(parent_R.T@(data.xpos[bid]-data.xpos[parent])))
            inverse=data.xquat[parent].copy();inverse[1:]*=-1
            body.set('quat',_number_text(_quat_product(inverse,data.xquat[bid])))
            for joint in remove:body.remove(joint)
        for container in ('actuator','sensor'):
            element=root.find(container)
            if element is not None:
                for item in list(element):
                    if item.get('joint') in JOINT_NAMES[:15]:element.remove(item)
    for keyframe in root.findall('keyframe'):root.remove(keyframe)
    if ground:
        ET.SubElement(root.find('worldbody'),'geom',{'name':'ground','type':'plane','size':'0 0 .05',
            'rgba':'.25 .28 .3 1','friction':'.8 .005 .0001','condim':'3'})
    ET.SubElement(root.find('worldbody'),'light',{'pos':'1 -1 3','dir':'-1 1 -2','diffuse':'.8 .8 .8'})
    xml=ET.tostring(root,encoding='unicode');model=mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep=.002;model.opt.gravity[:]=[0,0,-9.81]
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    expected=(14,14,14) if fixed_chest else (36,35,29)
    if (model.nq,model.nv,model.nu)!=expected:raise ValueError('Unexpected model DOF')
    metadata={'source_model_sha256':hashlib.sha256(raw).hexdigest(),
        'derived_model_sha256':hashlib.sha256(xml.encode()).hexdigest(),
        'fixed_chest':fixed_chest,'ground_present':ground,'locked_pose_sdk':pose.tolist(),
        'geometry':'official convex collision meshes retained','simulates_robot_balance_firmware':False}
    return model,metadata,xml


def named_indices(model,names=ARM_NAMES):
    jids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names])
    if np.any(jids<0):raise ValueError('Missing named joints')
    aids=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j)[0]) for j in jids])
    return jids,model.jnt_qposadr[jids],model.jnt_dofadr[jids],aids
