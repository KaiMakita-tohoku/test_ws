"""Task-space goal and support tests for two-table geometric transport.

No base waypoint is prescribed. The entire destination tabletop is the object
placement goal; every object corner must be supported, with an inward margin.
"""
import numpy as np
import torch

GOAL_OBSERVATION_NAMES=('destination_body_x','destination_body_y','destination_object_x','destination_object_y',
    'destination_size_x','destination_size_y','destination_yaw_sin','destination_yaw_cos','carrying','placement_progress')


def goal_state(c,object_xy,object_yaw):
    center=c.destination_table_pose[:2];yaw=c.destination_table_pose[2]
    if isinstance(object_xy,torch.Tensor):
        center=torch.as_tensor(center,device=object_xy.device,dtype=object_xy.dtype)
        offset=object_xy-center;co=np.cos(yaw);si=np.sin(yaw)
        local=torch.stack((co*offset[...,0]+si*offset[...,1],-si*offset[...,0]+co*offset[...,1]),-1)
        angle=object_yaw-yaw
        x=(angle.cos().abs()*c.object_size[0]+angle.sin().abs()*c.object_size[1])/2
        y=(angle.sin().abs()*c.object_size[0]+angle.cos().abs()*c.object_size[1])/2
        extents=torch.stack((x,y),-1)
        half=torch.as_tensor(c.table_size,device=object_xy.device,dtype=object_xy.dtype)/2-c.placement_margin
        excess=(local.abs()+extents-half).clamp_min(0)
        gap=torch.linalg.vector_norm(excess,dim=-1)
        supported=(local.abs()+extents<=half+1e-10).all(-1)
        return gap,supported,torch.exp(-gap/c.transport_reward_scale)
    offset=np.asarray(object_xy)-np.asarray(center);co=np.cos(yaw);si=np.sin(yaw)
    local=np.stack((co*offset[...,0]+si*offset[...,1],-si*offset[...,0]+co*offset[...,1]),-1)
    angle=np.asarray(object_yaw)-yaw
    extents=np.stack(((np.abs(np.cos(angle))*c.object_size[0]+np.abs(np.sin(angle))*c.object_size[1])/2,
                      (np.abs(np.sin(angle))*c.object_size[0]+np.abs(np.cos(angle))*c.object_size[1])/2),-1)
    half=np.asarray(c.table_size)/2-c.placement_margin
    excess=np.maximum(np.abs(local)+extents-half,0)
    gap=np.linalg.norm(excess,axis=-1)
    return gap,np.all(np.abs(local)+extents<=half+1e-10,axis=-1),np.exp(-gap/c.transport_reward_scale)


def goal_observation(c,pose,object_xy,carrying,settle):
    yaw=c.destination_table_pose[2]
    if isinstance(pose,torch.Tensor):
        center=torch.as_tensor(c.destination_table_pose[:2],device=pose.device,dtype=pose.dtype)
        offset=center-pose[...,:2];obj=center-object_xy;co=pose[...,2].cos();si=pose[...,2].sin()
        body=torch.stack((co*offset[...,0]+si*offset[...,1],-si*offset[...,0]+co*offset[...,1]),-1)
        object_vector=torch.stack((co*obj[...,0]+si*obj[...,1],-si*obj[...,0]+co*obj[...,1]),-1)
        size=torch.as_tensor(c.table_size,device=pose.device,dtype=pose.dtype).expand_as(body)
        angle=yaw-pose[...,2]
        return torch.cat((body,object_vector,size,angle.sin()[...,None],angle.cos()[...,None],
            carrying.to(pose.dtype)[...,None],(settle/c.placement_hold_seconds).clamp(0,1)[...,None]),-1)
    pose=np.asarray(pose);offset=np.asarray(c.destination_table_pose[:2])-pose[:2];obj=np.asarray(c.destination_table_pose[:2])-object_xy
    co,si=np.cos(pose[2]),np.sin(pose[2]);r=np.array([[co,si],[-si,co]])
    return np.r_[r@offset,r@obj,c.table_size,np.sin(yaw-pose[2]),np.cos(yaw-pose[2]),float(carrying),np.clip(settle/c.placement_hold_seconds,0,1)]
