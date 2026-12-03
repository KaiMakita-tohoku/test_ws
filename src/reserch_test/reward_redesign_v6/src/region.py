"""Task-specific feasible pose witnesses from kinematics, independent of PPO."""
import math
import numpy as np

from .manipulator_environment import motion_collisions, rotation
from .rl.planar_grasp.env import PlanarGraspEnv


def generate_region(config,*,grid=7,headings=32):
    env=PlanarGraspEnv(config)
    arm=env.arm
    pad=config.finger_length/2+max(config.object_size[:2])/2+.012
    inward=np.asarray(config.table_pose[:2])-np.asarray(config.object_xy)
    inward=inward/max(np.linalg.norm(inward),1e-12)
    xyz=[]
    for swivel in np.linspace(arm.lower[0],arm.upper[0],grid):
        for bend in np.linspace(arm.lower[1],arm.upper[1],grid):
            for twist in np.linspace(arm.lower[2],arm.upper[2],grid):
                try:
                    q=arm.kin.full(np.array([swivel,bend,twist]))
                except ValueError:
                    continue
                matrix=arm.model.fk(q)
                forward=matrix[:2,0]
                forward=forward/np.linalg.norm(forward)
                ee=matrix[:2,3]+config.tool_offset*matrix[:2,0]
                target=ee+pad*forward
                for yaw in np.arange(headings)*2*math.pi/headings:
                    if (rotation(yaw)@forward)@inward<.25:
                        continue
                    if forward[0]<.25:
                        continue
                    base=np.asarray(config.object_xy)-rotation(yaw)@target
                    xmin,xmax,ymin,ymax=config.workspace
                    if not (xmin<base[0]<xmax and ymin<base[1]<ymax):
                        continue
                    pose=(*base,yaw)
                    env.drive.reset(pose)
                    env.sync()
                    if motion_collisions(env.robot,env.drive,env.scene,config.minimum_grasp_speed,0.,
                                         config.arm_dt)['collision']:
                        continue
                    xyz.append(pose)
    env.close()
    if not xyz:
        raise ValueError('No collision-free kinematic pose witnesses')
    # Deterministic spatial thinning controls GPU distance cost.
    poses=np.asarray(xyz)
    keys=np.round(poses/np.array([.04,.04,.20])).astype(int)
    _,indices=np.unique(keys,axis=0,return_index=True)
    return poses[np.sort(indices)]


def mechanism_reach(env, grid=13):
    """Sample the height-constrained mechanism, independent of scene poses."""
    from itertools import product
    arm=env.references[0].arm
    root_index=next(i for i,(_,kind,_,_) in enumerate(env.geometry.chain) if kind!='fixed')
    q=[]
    for angles in product(*(np.linspace(lo,hi,grid) for lo,hi in zip(arm.lower,arm.upper))):
        try:
            q.append(arm.kin.full(np.asarray(angles)))
        except ValueError:
            continue
    if not q:
        raise ValueError('No valid mechanism samples')
    tool,_,points=env.geometry.fk(env.geometry.tensor(np.asarray(q)))
    root=points[0,root_index,:2]
    radius=float((tool[:,:2]-root).norm(dim=-1).max())
    return root,radius
