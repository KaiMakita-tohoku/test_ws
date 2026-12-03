"""Analyze pre-contact ray resolution, lead time and footprint approximation."""
import gzip
import json
from pathlib import Path
from collections import Counter

import numpy as np
from check import activate,ROOT

a=activate()
from single_pickplace.transport import TransportEnv,Reward
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump

config=TwistConfig(**a['config'])
env=TransportEnv(config,1,'cpu',None,Reward(variant='R4a'),auto_reset=False)
polys=[x.cpu().numpy() for x in env.geometry.polygons]
angles=np.arange(env.sensor_cfg.lidar_beams)*(2*np.pi/env.sensor_cfg.lidar_beams)+env.sensor_cfg.lidar_yaw
direction=np.column_stack((np.cos(angles),np.sin(angles)))
offset=np.array(env.sensor_cfg.lidar_offset)
limit=env.sensor_cfg.lidar_range
env.close()

def exact_clearance(ranges):
    points=offset+direction*ranges[:,None]
    distance=np.full(len(ranges),np.inf)
    for poly in polys:
        edge=np.roll(poly,-1,axis=0)-poly
        delta=points[:,None,:]-poly
        fraction=(delta*edge).sum(-1)/(edge**2).sum(-1).clip(1e-20)
        side=delta[...,0]*edge[:,1]-delta[...,1]*edge[:,0]
        inside=(side>=-1e-10).all(-1)|(side<=1e-10).all(-1)
        d=np.linalg.norm(delta-fraction.clip(0,1)[...,None]*edge,axis=-1).min(-1)
        distance=np.minimum(distance,np.where(inside,0.,d))
    return float(np.where(ranges<limit,distance,limit).min())

report={}
for file in sorted((ROOT/'replay').glob('*.json')):
    with file.open() as stream:
        data=json.load(stream)
    rows=[]
    for seed,trace in data['traces'].items():
        end=trace[-1]
        if not end['collision']:
            continue
        pre=trace[:-1]
        values=dict(seed=int(seed),parts=end['collision_parts'])
        for beams,key in ((36,'lidar_clearance_m'),(144,'clearance_144_m')):
            look=[r for r in pre if r[key]<=.07]
            values[f'lead_{beams}_s']=end['duration_s']-look[0]['duration_s'] if look else None
        near=pre[-20:]
        values['aabb_error_m']=[max(0.,exact_clearance(np.asarray(row['lidar_ranges_m']))-row['lidar_clearance_m']) for row in near]
        values['windows']=data['summary'][seed]
        rows.append(values)
    report[file.stem]=dict(steps=data['steps'],reasons=dict(Counter(v['reason'] for v in data['summary'].values())),
        collision_parts=data['collision_parts'],vehicles=rows)
    # Preserve all original samples without prolonged uncompressed duplication.
    with file.open('rb') as src,gzip.open(file.with_suffix('.json.gz'),'wb') as dst:
        import shutil
        shutil.copyfileobj(src,dst)
    file.unlink()
dump(ROOT/'collision_audit.json',report)
