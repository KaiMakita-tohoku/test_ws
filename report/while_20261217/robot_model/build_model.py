"""Export a top-down model from simulator geometry and one stored grasp pose."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
RESEARCH=OUT.parents[2]/'src'/'reserch_test'
sys.path.insert(0,str(RESEARCH/'reward_redesign_v25'))
import runner25 as runner


def rotate(points,theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.asarray(points) @ np.array([[c,s],[-s,c]])


def diagram(g,env,row,links,tip_yaw):
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    fig.patch.set_facecolor('#f8fafc')
    c=env.c
    poses=[np.zeros(3),np.array(row['pose'])]
    panels=['Robot coordinates and arm geometry','Recorded moving grasp at 3.20 s']
    footprints={key.lower():p.numpy() for key,p in zip(g.names,g.polygons)}
    for index,(ax,pose,title) in enumerate(zip(axes,poses,panels)):
        yaw=pose[2]; to_xy=lambda points:rotate(points,yaw)+pose[:2]
        ax.set_title(title,fontsize=12.5)
        ax.set_facecolor('white')
        if index:
            for table in g.tables:
                ax.add_patch(Polygon(table.numpy(),facecolor='#d7d9d9',edgecolor='#929a9e'))
            ax.add_patch(Circle(row['object'],.02,fc='#bc3d53',zorder=8))
            ax.annotate('Object',row['object'],(.20,-.21),color='#96273e',arrowprops=dict(arrowstyle='-',color='#96273e'))
        for name,poly in footprints.items():
            ax.add_patch(Polygon(to_xy(poly),facecolor='#2d3e52' if 'wheel' in name else '#79b6d2',
                                 edgecolor='#183b54',lw=1.25,zorder=2))
        a=to_xy(g.axle.numpy())
        ax.scatter(*a,s=26,color='white',edgecolors='#152a46',zorder=4)
        xy=to_xy(links)
        ax.plot(*xy.T,'o-',lw=4,ms=5,color='#ce752f',zorder=5)
        for sign in (-1,1):
            offset=sign*(c.opening+c.finger_thickness)/2
            finger=np.array([[-c.finger_length/2,offset],[c.finger_length/2,offset]])
            f=rotate(finger,tip_yaw+yaw)+xy[-1]
            ax.plot(*f.T,color='#9b471b',lw=2.5,zorder=6)
        if not index:
            origin=pose[:2]
            for vector,label in (([.23,0],'x_B'),([0,.19],'y_B')):
                ax.annotate('',xy=origin+vector,xytext=origin,arrowprops=dict(arrowstyle='-|>',color='#075c80',lw=1.6),zorder=7)
                ax.text(*(origin+vector),label,color='#075c80',va='bottom',zorder=8)
            ax.annotate('Axle midpoint',a,(.13,-.24),color='#263e53',arrowprops=dict(arrowstyle='-',color='#263e53'))
            ax.annotate('Tool center',xy[-1],(.12,.43),color='#964013',arrowprops=dict(arrowstyle='-',color='#964013'))
            ax.set(xlim=(-.64,.53),ylim=(-.39,.66))
        else:
            ax.set(xlim=(-.89,.53),ylim=(-1.32,-.07))
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.grid(alpha=.2)
    fig.savefig(OUT/'top_view.png',dpi=185)
    fig.savefig(OUT/'top_view.svg')
    plt.close(fig)


def main():
    _,cfg,r,s,_=runner.load()
    env=runner.env_for('V22-D',cfg,r,s,1,'cpu',False,runner.SPEC)
    try:
        g=env.geometry
        drive=env.references[0].drive
        source=RESEARCH/'reward_redesign_v29'/'results'/'dynamic_traces.json'
        rows=json.loads(source.read_text())['normal_A']
        row=next(x for x in rows if x['grasp'])
        q=g.tensor([row['q']])
        tool,yaw,links=g.fk(q)
        pose=g.tensor([row['pose']])
        v=g.tensor([[.4,.3]])
        h=1e-6
        next_pose=g.predict(pose,v,h)
        def world(p):
            return g.rotate(tool[:,:2],p[:,2])+p[:,:2]
        finite=(world(next_pose)-world(pose))/h
        offset=tool[:,:2]-g.axle
        tangent=torch.stack((-offset[:,1],offset[:,0]),dim=1)
        comp=v[:,0,None]*g.tensor([np.cos(g.heading),np.sin(g.heading)])+v[:,1,None]*tangent
        analytic=g.rotate(comp,pose[:,2])
        error=float((finite-analytic).abs().max())
        assert error<2e-6,error
        reconstructed=world(pose)[0].numpy()
        pose_error=float(np.max(np.abs(reconstructed-row['ee'])))
        assert pose_error<1e-8,pose_error
        data=dict(length_unit='m',angle_unit='rad',wheel_radius=float(drive.wheel_radius),
                  track_width=float(drive.track),axle_offset=g.axle.tolist(),heading_offset_rad=g.heading,
                  wheel_signs=drive.wheel_signs,
                  body_footprints={name:p.tolist() for name,p in zip(g.names,g.polygons)},
                  joint_indices=dict(independent=[0,1,3],height_dependent=2,fixed_in_motion=4),
                  independent_joint_lower=env.lower.tolist(),independent_joint_upper=env.upper.tolist(),
                  control_period_s=cfg.dt,physics_substep_s=cfg.arm_dt,base_v_max_m_s=cfg.max_speed,
                  base_yaw_max_rad_s=cfg.max_yaw_rate,joint_velocity_max_rad_s=cfg.joint_speed,
                  joint_acceleration_max_rad_s2=cfg.joint_acceleration,tool_height_m=cfg.height,
                  finger_length_m=cfg.finger_length,nominal_opening_m=cfg.opening,
                  illustration=dict(seed=90016,source=str(source.relative_to(RESEARCH)),saved_time_s=row['time'],
                                    base_pose=row['pose'],joint_angles=row['q'],tool_position_world=row['ee']),
                  verification=dict(world_tool_error_m=pose_error,base_contribution_fd_max_error_m_s=error))
        (OUT/'geometry.json').write_text(json.dumps(data,indent=2)+'\n')
        diagram(g,env,row,links[0,:,:2].numpy(),float(yaw[0]))
    finally:
        env.close()


if __name__=='__main__':
    main()
