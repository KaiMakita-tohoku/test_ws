"""Source audits, independent model geometry, and read-only policy replay."""
import csv
import hashlib
from collections import Counter
from pathlib import Path
import time
import numpy as np
import torch
from runner25 import *
from risk25 import (point_cloud, static, prediction, signed_distance, radial,
                    HORIZONS, GRID, encode)

V23=HERE.parent/'reward_redesign_v23'
SOURCE=V23/'runs/gpu/V23-D'
RESULTS=ROOT/'results'
CONFIGS=ROOT/'configs'

def table(name,rows):
    if not rows: return
    path=RESULTS/f'{name}.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as file:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def observation_elements(env):
    specs=[
      ('base_forward_speed',1,'m/s','max_speed'),('base_yaw_rate',1,'rad/s','max_yaw_rate'),
      ('wheel_sine',2,'1','identity'),('wheel_cosine',2,'1','identity'),
      ('arm_position',env.q.shape[1],'rad','pi'),('arm_velocity',env.qd.shape[1],'rad/s','joint_speed'),
      ('previous_applied_action',5,'1','normalized [-1,1]'),('known_object_base_xy',2,'m','3'),
      ('object_relative_ee_xy',2,'m','3'),('goal_base_xy',2,'m','3'),('ee_angle_sine_cosine',2,'1','identity'),
      ('ee_velocity_base_xy',2,'m/s','3'),('gripper_width',1,'m','opening'),('ir',1,'bool','identity'),
      ('held',1,'bool','identity'),('ever_grasp',1,'bool','identity'),('ever_ir',1,'bool','identity'),
      ('ever_camera',1,'bool','identity'),('ir_dwell',1,'s','configured dwell; clipped at 1'),
      ('remaining_time',1,'s','duration; floored at 0'),('camera_detection_uv',3,'1','sensor image output'),
      ('ir_tip',1,'bool','identity'),('ir_rear',1,'bool','identity'),('close_request',1,'bool','identity'),
      ('ir_missing',1,'s','.1; clipped to [0,1]'),
      ('best_progress',5,'potential','max(1, component coefficient)'),
      ('progress_or_moving_state',1,'1','transport.py dual/legacy branch'),
      ('ir_short_dwell',1,'s','.2; clipped to [0,1]'),
      ('lidar_range',env.sensor_cfg.lidar_beams,'m','lidar range max'),
      ('linear_distance_record_or_idle',int(env.linear),'m or s','variant-dependent; transport.py'),
      ('reference_q',3,'rad','pi'),('reference_qd',3,'rad/s','joint_speed'),
      ('reference_qdd',3,'rad/s²','joint_acceleration'),
      ('reference_polynomial_1',18,'rad','pi; zero for missing segment'),('reference_duration_1',1,'s','identity'),
      ('reference_polynomial_2',18,'rad','pi; zero for missing segment'),('reference_duration_2',1,'s','identity'),
      ('reference_elapsed_remaining',2,'s','identity'),('reference_fallback',1,'bool','identity'),
      ('reference_segment_count',1,'count','identity'),('task_phase_onehot',4,'bool','identity'),
      ('ir_paid',1,'bool','identity'),('grasp_paid',1,'bool','identity')]
    rows=[]
    i=0
    for name,width,unit,normalization in specs:
        if width:
            rows.append(dict(name=name,start=i,end_exclusive=i+width,dimension=width,unit=unit,normalization=normalization))
        i+=width
    assert i==147,(i,env.observation_space.shape)
    return rows

def audit():
    _,c,r,s,_=load()
    e=env_for('V22-D',c,r,s,1,'cpu',True,SPEC)
    try:
        rows=observation_elements(e)
        g=geometry(e)
        table('observation_elements',rows)
        out=dict(elements=rows,width=147,lidar=dict(beams=s.lidar_beams,spacing_deg=360/s.lidar_beams,
                 range_max=s.lidar_range,origin=list(s.lidar_offset),yaw_rad=s.lidar_yaw,plane='base frame',
                 update='at simulator sensing/physics substeps, then sampled at the policy control step',
                 explicit_delay=False),control_seconds=c.dt,physics_substep_seconds=c.arm_dt,camera_period=s.camera_period,
                 previous_command=True,footprint_explicit=False,section_clearance_explicit=False,
                 prediction_explicit=False,scalar_clearance_internal=True,
                 notes='Raw ranges, velocity and previous action partially overlap physically with derived features. Runtime scalar AABB clearance is an internal/diagnostic field.')
        write(RESULTS/'observation_audit.json',out)
        write(CONFIGS/'footprint_spec.json',dict(parts=PARTS,polygons_base_m=g.polygons.tolist(),
                 lidar_origin_m=g.origin.tolist(),axle_offset_m=g.axle.tolist(),heading_offset_rad=g.heading))
        write(CONFIGS/'observation_spec.json',dict(distance_scale_m=.5,invalid_distance=0,validity_mask=True,
             widths=dict(O0=147,O1=169,O2=166,O3=157,O4=197),dynamic_features=28,
             static='P1 part and direction [11] followed by 11 validity flags',
             dynamic='P0, constant/current command 3 parts × 3 horizons × 2 modes, then 9 candidate minima at 0.5 s and one validity flag',
             candidate_grid=GRID.tolist(),horizons=HORIZONS,step_seconds=.05))
        return out
    finally: e.close()

def world_polygons(polys,pose):
    c,s=np.cos(pose[2]),np.sin(pose[2])
    return polys@np.array([[c,s],[-s,c]])+pose[:2]

def polygon_distance(a,b):
    # Exact separations from vertices to edges. For overlap use signed minimum
    # SAT translation distance, avoiding uncertain claims about penetration depth.
    ea=np.roll(a,-1,axis=0)-a
    eb=np.roll(b,-1,axis=0)-b
    edges=np.concatenate([ea,eb])
    axes=np.stack([-edges[:,1],edges[:,0]],axis=-1)
    axes/=np.linalg.norm(axes,axis=-1)[:,None]
    x,y=a@axes.T,b@axes.T
    gap=np.maximum(x.min(0)-y.max(0),y.min(0)-x.max(0))
    if gap.max()<=0: return float(gap.max())
    def distance(u,v,edge):
        delta=u[:,None]-v[None]
        t=np.clip((delta*edge).sum(-1)/(edge*edge).sum(-1),0,1)
        return np.linalg.norm(delta-t[...,None]*edge,axis=-1).min()
    return float(min(distance(a,b,eb),distance(b,a,ea)))

def truth_distance(g,pose,obstacles):
    return np.array([min(polygon_distance(poly,wall) for wall in obstacles)
                     for poly in world_polygons(g.polygons,pose)])

def metrics(records):
    es=np.array([r['estimate'] for r in records])
    truth=np.array([r['truth'] for r in records])
    error=es-truth
    finite=np.isfinite(es)
    threshold=.07 # Existing runtime Sensors.safe_clearance, used only for diagnostics.
    alert=(es<=threshold)&finite
    hazard=truth<=threshold
    tp=int((alert&hazard).sum())
    fp=int((alert&~hazard).sum())
    fn=int((~alert&hazard).sum())
    tn=int((~alert&~hazard).sum())
    return dict(n=len(es),valid=int(finite.sum()),mae=float(abs(error[finite]).mean()) if finite.any() else None,
        rmse=float(np.sqrt((error[finite]**2).mean())) if finite.any() else None,
        max_error=float(abs(error[finite]).max()) if finite.any() else None,
        over=float((error[finite]>.001).mean()) if finite.any() else None,
        under=float((error[finite]<-.001).mean()) if finite.any() else None,
        tp=tp,fp=fp,fn=fn,tn=tn,miss=fn/(tp+fn) if tp+fn else None,
        false_positive=fp/(fp+tn) if fp+tn else None)

def scan(e,poses,centers=None,yaws=None,half=None):
    from single_pickplace.sensors import lidar
    g=e.geometry
    ranges,_=lidar(g.tensor(poses),g.table_centers if centers is None else g.tensor(centers),
           g.table_yaws if yaws is None else g.tensor(yaws),g.table_half if half is None else g.tensor(half),
           e.sensor_cfg,e.foot_min,e.foot_max)
    return ranges.cpu().numpy().astype(np.float32)

def geometry_validation():
    _,c,r,s,_=load()
    e=env_for('V22-D',c,r,s,1,'cpu',False,SPEC)
    g=geometry(e)
    try:
        # Test walls, corners, oblique surfaces, and exact component alignment.
        cases=[('front',(.31,0),0,(.04,2)),('left',(0,.41),0,(2,.04)),
               ('right',(0,-.41),0,(2,.04)),('corner',(.21,.39),0,(.12,.12)),
               ('oblique',(.28,.37),.55,(.04,.55)),
               ('left_wheel_only',(.075,.38),0,(.06,.015)),
               ('right_wheel_only',(.075,-.38),0,(.06,.015)),
               ('chassis_only',(-.46,.35),0,(.05,.02))]
        rows=[]
        for name,center,yaw,half in cases:
            corners=world_polygons(np.array([[[-1,-1],[1,-1],[1,1],[-1,1]]])*half,(*center,yaw))
            rays=scan(e,np.zeros((1,3)),[center],[yaw],[half])
            exact=truth_distance(g,np.zeros(3),corners)
            for method in ('P0','P1','P2'):
                est=static(rays,g,method)[0,:3]
                rows.extend(dict(stage='G1',case=name,part=p,method=method,truth=float(t),estimate=float(v))
                            for p,t,v in zip(PARTS,exact,est))
        rng=np.random.default_rng(25)
        count=960
        # Stratify over the existing table perimeters and sample robot heading.
        which=rng.integers(len(e.geometry.tables),size=count)
        centers=e.geometry.table_centers.cpu().numpy()
        angles=e.geometry.table_yaws.cpu().numpy()
        halves=np.broadcast_to(e.geometry.table_half.cpu().numpy(),centers.shape)
        sides=rng.integers(4,size=count)
        offset=np.zeros((count,2))
        i=np.arange(count)
        axis=sides%2
        offset[i,axis]=np.where(sides<2,1,-1)*(halves[which,axis]+rng.uniform(.12,1,count))
        offset[i,1-axis]=halves[which,1-axis]*rng.uniform(-1.3,1.3,count)
        angle=angles[which]
        x,y=offset.T
        p=centers[which]+np.stack([x*np.cos(angle)-y*np.sin(angle),x*np.sin(angle)+y*np.cos(angle)],axis=1)
        poses=np.column_stack([p,rng.uniform(-np.pi,np.pi,count)])
        rays=scan(e,poses)
        obstacles=e.geometry.tables.cpu().numpy()
        exact=np.stack([truth_distance(g,pose,obstacles) for pose in poses])
        for method in ('P0','P1','P2'):
            estimate=static(rays,g,method)[:,:3]
            for idx in range(count):
                rows.extend(dict(stage='G2',case=idx,part=name,method=method,truth=float(exact[idx,j]),estimate=float(estimate[idx,j]))
                            for j,name in enumerate(PARTS))
        # Separately exercise the existing randomized reset distribution.
        reset_env=env_for('V22-D',c,r,s,64,'cpu',False,SPEC)
        try:
            for batch in range(4):
                seeds=list(range(32500+batch*64,32564+batch*64))
                reset_env._reset_indices(list(range(64)),seeds)
                reset_poses=reset_env.pose.cpu().numpy()
                reset_rays=reset_env.rays.cpu().numpy()
                reset_truth=np.stack([truth_distance(g,pose,obstacles) for pose in reset_poses])
                for method in ('P0','P1','P2'):
                    values=static(reset_rays,g,method)[:,:3]
                    for idx,seed in enumerate(seeds):
                        rows.extend(dict(stage='G2_reset',case=seed,part=name,method=method,
                                         truth=float(reset_truth[idx,j]),estimate=float(values[idx,j]))
                                    for j,name in enumerate(PARTS))
        finally:
            reset_env.close()
        table('geometry_validation',rows)
        out={method:{part:metrics([x for x in rows if x['stage']=='G2' and x['method']==method and x['part']==part])
                     for part in PARTS} for method in ('P0','P1','P2')}
        out['actual_reset']={method:{part:metrics([x for x in rows if x['stage']=='G2_reset'
             and x['method']==method and x['part']==part]) for part in PARTS}
             for method in ('P0','P1','P2')}
        out['protocol']='G2 sampled poses around both original tables, with headings and offsets varied; balanced near-table diagnostic, not reset-distribution risk.'
        write(RESULTS/'geometry_summary.json',out)
        return out
    finally: e.close()

def replay():
    _,c,r,s,_=load()
    old=read(SOURCE/'evaluation_49152.json')['deterministic']
    archive_path=HERE.parent/'reward_redesign_v24/runs/v23_intermediate_windows.json'
    old_windows=read(archive_path)
    prior=dict(episodes=len(old),near30=sum(x['ee_min']<=.3 for x in old),
               ee_mean=float(np.mean([x['ee_min'] for x in old])),unsafe=sum(x['unsafe'] for x in old),
               parts=dict(Counter(k for x in old for k in x['collision_parts'])),
               old_cpu_terminal_outside=sum(any(abs(v)>1 for v in x[-1]['latent']) for x in old_windows.values()),
               old_cpu_terminal_c2_continuing=sum(x[-1]['reference_diagnostics']['continuing_safe_plan'] for x in old_windows.values()))
    write(RESULTS/'v23_original_audit.json',prior)
    model=StablePPO.load(SOURCE/'checkpoint_49152.zip',device='cpu')
    episodes=evaluate(model,'V25-A',SEEDS,False,c,r,s,detailed=True)
    write(ROOT/'raw/v23_replay.json',episodes)
    e=env_for('V22-D',c,r,s,1,'cpu',False,SPEC)
    try:
        g=geometry(e)
        index=next(row['start'] for row in observation_elements(e) if row['name']=='lidar_range')
        rows=[]
        for ep in episodes:
            trace=ep['trace']
            if not ep['unsafe']: continue
            terminal=trace[-1]['duration_s']
            prefix=trace[-20:]
            obs=np.array([t['obs25'] for t in prefix],np.float32)
            rays=obs[:,index:index+len(g.beams)]*g.range_max
            speed=obs[:,:2]*g.limits
            i=next(row['start'] for row in observation_elements(e) if row['name']=='previous_applied_action')
            previous=obs[:,i:i+2].copy()
            previous[:,0]=(previous[:,0]+1)/2
            p=prediction(rays,speed,previous*g.limits,g)
            st=static(rays,g)
            for k,t in enumerate(prefix):
                # The model observes the start of the step; the info timestamp is its end.
                t0=t['duration_s']-t['step_elapsed']
                cur=p[1]['clearance'][k,0]
                cmd=p[1]['clearance'][k,1]
                grid=p[1]['clearance'][k,2:].min(-1)
                rows.append(dict(seed=ep['seed'],part='|'.join(ep['collision_parts']),before_s=terminal-t0,
                    raw_min=float(rays[k].min()),static=st[k,:3].tolist(),current_05=cur.tolist(),
                    previous_command_05=cmd.tolist(),candidate_05=grid.tolist(),velocity=speed[k].tolist(),
                    candidate_positive=int((grid>0).sum())))
        table('collision_analysis',rows)
        write(RESULTS/'collision_analysis.json',rows)
    finally: e.close()
    return prior

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    print(globals()[sys.argv[1]]())
