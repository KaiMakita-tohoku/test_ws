"""Probe identical geometric paths through the actual planar LiDAR model."""
import json
import numpy as np
import torch
from check import ROOT,activate

activate()
from single_pickplace.safety import ENTRY_DISTANCES,ENTRY_WEIGHTS,entry_hazard,entry_increment
from single_pickplace.sensors import Sensors,lidar

torch.set_num_threads(1)
def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64)

sensors=Sensors(lidar_offset=(0.,0.),lidar_yaw=0.)
lo,hi=tensor([-.20,-.15]),tensor([.20,.15])
margins=tensor(ENTRY_DISTANCES)
center=tensor([[0.,.30]])
yaw=tensor([0.])
half=tensor([[3.,.05]])

def scan(poses):
    return lidar(tensor(poses),center,yaw,half,sensors,lo,hi)[1]

def evaluate(distance,dt):
    record=entry_hazard(distance[:1],margins)
    increments=[]
    for d in distance[1:]:
        record,delta=entry_increment(d[None],record,margins)
        increments.append(delta[0].numpy())
    series=np.asarray(increments)
    # Match control-step discount, regardless of physics sampling interval.
    blocks=np.arange(len(series))//round(.1/dt)
    return dict(raw=series.sum(0).tolist(),discounted=((.995**blocks)@series).tolist(),
                minimum_m=float(distance.min()),positive_events=(series>1e-12).sum(0).tolist())

result={}
for speed in (.15,.30,.60):
    for dt in (.01,.02,.05):
        t=np.linspace(0,.30/speed,round(.30/speed/dt)+1)
        u=t/t[-1]
        zeros=np.zeros(len(t))
        profiles=dict(normal=np.column_stack((zeros,-.21+.30*u,zeros)),
                      parallel=np.column_stack((-1+.30*u,zeros,zeros)),
                      rotate=np.column_stack((zeros,zeros+.04,.9*u)))
        for name,poses in profiles.items():
            result[f'{name}:{speed}:{dt}']=evaluate(scan(poses),dt)
rng=np.random.default_rng(8)
distance=scan(np.repeat([[0.,.04,0.]],450,axis=0))
result['stationary']=evaluate(distance,.02)
result['stationary_noise_1mm']=evaluate((distance+tensor(rng.uniform(-.001,.001,450))).clamp_min(0),.02)
# Hide the middle side-facing sector without moving the chassis.
rays,_=lidar(tensor([[0.,.04,0.]]),center,yaw,half,sensors,lo,hi)
angles=np.arange(sensors.lidar_beams)*(2*np.pi/sensors.lidar_beams)
directions=tensor(np.column_stack((np.cos(angles),np.sin(angles))))
for width in (1,5,11):
    scan_rays=rays.repeat(60,1)
    scan_rays[20:22,9-width//2:10+width//2]=sensors.lidar_range
    hits=scan_rays[:,:,None]*directions
    separation=torch.maximum(lo-hits,hits-hi).clamp_min(0).norm(dim=-1)
    clearance=torch.where(scan_rays<sensors.lidar_range,separation,sensors.lidar_range).amin(-1)
    result[f'sector_occlusion_{width}_rays']=evaluate(clearance,.02)
distance[20]=sensors.lidar_range
result['one_complete_scan_dropout']=evaluate(distance,.02)
(ROOT/'speed_invariance.json').write_text(json.dumps(dict(margins=ENTRY_DISTANCES,weights=ENTRY_WEIGHTS,results=result),indent=2))
