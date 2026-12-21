def model_geometry():
    env=make_env()
    env.reset(seed=42)
    e=env.e
    d=e.drive
    b=d.base_pose
    result=dict(footprints=[((p-b[:2])@rotation(b[2])).tolist() for p in e.robot.collision_footprints().values()],
        tables=[t.polygon().tolist() for t in e.tables],axle_offset=d.axle_offset.tolist(),
        heading_offset=d.heading_offset,track=d.track,wheel_signs=list(d.wheel_signs.values()),
        wheel_radius=d.wheel_radius)
    env.close()
    return result


GEOMETRY=model_geometry()


def make_batch(n,device,mode,seed=42):
    return BatchedMobileManipEnv(n,device,cfg,ArmKinematics(ARM_MODEL_DATA).to(device),
                                GEOMETRY,mode,seed)


def render_trace(env,trace,path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from tempfile import TemporaryDirectory
    from single_pickplace.rl.whole_body.video_encoder import encode_ffmpeg
    from pathlib import Path
    kin=ArmKinematics(ARM_MODEL_DATA)
    joints=torch.tensor([r['joints'] for r in trace],dtype=torch.float64)
    _,_,frames=kin(joints)
    points=frames.detach().numpy()[...,:2,3]
    transforms=kin(joints)[0].detach().numpy()
    bases=np.array([r['base'] for r in trace])
    ees=np.array([r['ee'] for r in trace])
    all_xy=np.vstack((bases[:,:2],ees,*[np.asarray(t) for t in GEOMETRY['tables']]))
    lo=all_xy.min(0)-.65
    hi=all_xy.max(0)+.65
    with TemporaryDirectory() as d:
        fig,ax=plt.subplots(figsize=(8,6))
        images=[]
        try:
            for i,row in enumerate(trace):
                ax.clear()
                b=bases[i]
                r=rotation(b[2])
                for t in GEOMETRY['tables']:
                    ax.add_patch(Polygon(t,facecolor='tan',alpha=.4))
                for footprint in GEOMETRY['footprints']:
                    ax.add_patch(Polygon(np.asarray(footprint)@r.T+b[:2],facecolor='#416788',edgecolor='black'))
                links=np.vstack((points[i]@r.T+b[:2],ees[i]))
                ax.plot(*links.T,'-o',color='orange')
                hand_yaw=b[2]+np.arctan2(transforms[i,1,0],transforms[i,0,0])
                hand_rotation=rotation(hand_yaw)
                half=row['opening']/2
                tip=env.c.finger_length/2
                thick=env.c.finger_thickness
                for low,high in (((-tip,half),(tip,half+thick)),
                                  ((-tip,-half-thick),(tip,-half)),
                                  ((-tip-thick,-half-thick),(-tip,half+thick))):
                    lx,ly=low
                    hx,hy=high
                    fingers=np.array(((lx,ly),(hx,ly),(hx,hy),(lx,hy)))
                    ax.add_patch(Polygon(fingers@hand_rotation.T+ees[i],color='black'))
                if row.get('grasped') and 'grasp_base' in row:
                    ax.scatter(*row['grasp_base'][:2],marker='x',color='green')
                obj=row['object_pose']
                ox,oy=env.c.object_size[:2]
                shape=np.array([[-ox,-oy],[ox,-oy],[ox,oy],[-ox,oy]])/2
                ax.add_patch(Polygon(shape@rotation(obj[2]).T+obj[:2],color='firebrick'))
                ax.plot(*bases[:i+1,:2].T,color='navy')
                ax.plot(*ees[:i+1].T,color='darkorange')
                ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',
                       title=f"t={row['time']:.1f}s  v={row['velocity'][0]:+.2f} m/s  held={row.get('held', row['grasped'])}\n"
                       f"pick v={row['pick_speed']:.2f}  retreat={row['displacement']:.2f}  clearance={row['clearance']:.2f}  {env.REASONS[row['reason']]}")
                frame=Path(d)/f'{i:05d}.png'
                fig.savefig(frame,dpi=100)
                images.append(frame)
        finally:
            plt.close(fig)
        encode_ffmpeg(images,path,1/env.c.dt)
