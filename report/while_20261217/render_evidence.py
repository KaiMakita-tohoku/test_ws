"""Generate the report's figures and deterministic CPU replay from saved results."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'src'/'reserch_test'
RUN=ROOT/'reward_redesign_v31'/'results'/'gpu'
MEDIA=HERE/'media'
MEDIA.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def charts():
    with (RUN.parent/'stage1_analysis'/'comparison.csv').open() as f:
        rows=list(csv.DictReader(f))
    time=np.array([int(x['t'])/1024 for x in rows])
    metrics=[('mean_min_ee_m','v25_ee','Mean minimum EE distance (m)'),
             ('mean_speed','v25_speed','Mean forward speed (m/s)'),
             ('stop_fraction','v25_stop','Stopped fraction (%)')]
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for ax,(key,prev,label) in zip(axes,metrics):
        scale=100 if key=='stop_fraction' else 1
        for k,name,col in [(key,'Current run','#087E81'),(prev,'Earlier run (same setup)','#7C8594')]:
            ax.plot(time,[float(r[k])*scale for r in rows],marker='o',label=name,color=col,linewidth=2.3)
        ax.axvspan(48,64,color='#E5A65C',alpha=.16)
        ax.set(xlabel='Training transitions (×1024)',ylabel=label,xticks=time,ylim=(0,None))
        ax.grid(alpha=.23)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(MEDIA/'stage1_curves.png',dpi=170)
    plt.close(fig)
    points=range(4096,65537,4096)
    stats=[read(RUN/f'validation_{t}.json') for t in points]
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    x=np.array(list(points))/1024
    axes[0].plot(x,[r['forward_mean'] for r in stats],marker='.',color='#087E81')
    axes[0].axhline(-1,color='#B33E39',linestyle='--',label='Stop command (−1)')
    axes[0].set(ylabel='Actor forward action mean',xlabel='Training transitions (×1024)')
    axes[0].legend(frameon=False)
    for key,label in [('stopped','Base stopped'),('fallback','New arm trajectory not adopted')]:
        axes[1].plot(x,[r[key]*100 for r in stats],marker='.',label=label)
    axes[1].set(ylabel='Fraction of rollout (%)',xlabel='Training transitions (×1024)')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.axvspan(48,64,color='#E5A65C',alpha=.16)
        ax.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(MEDIA/'actor_late.png',dpi=170)
    plt.close(fig)


def replay():
    import torch
    from matplotlib.animation import FFMpegWriter
    from imageio_ffmpeg import get_ffmpeg_exe
    from matplotlib.patches import Polygon, Circle
    sys.path.insert(0,str(ROOT/'reward_redesign_v25'))
    import runner25 as base
    _,cfg,r,s,_=base.load()
    tracks=[]
    seed=31004
    for t in (32768,65536):
        m=base.StablePPO.load(RUN/f'checkpoint_{t}.zip',device='cpu')
        env=base.env_for('V22-D',cfg,r,s,1,'cpu',False,base.SPEC)
        try:
            env.reset()
            env._reset_indices([0],[seed])
            env.auto_reset=False
            obs=env.observation().numpy()
            g=env.geometry
            footprints=[p.numpy() for name,p in zip(g.names,g.polygons) if 'wheel' in name or 'chassis' in name]
            tables=[p.numpy() for p in g.obstacles] if hasattr(g,'obstacles') else []
            rows=[]
            for _ in range(round(cfg.duration/cfg.dt)+1):
                with torch.no_grad():
                    a=m.policy.get_distribution(m.policy.obs_to_tensor(obs)[0]).get_actions(deterministic=True).numpy()
                obs,_,done,info=env.step(a)
                i=info[0]
                local_links=env.state()[2][0,:,:2]
                links=g.rotate(local_links,env.pose[0,2])+env.pose[0,:2]
                rows.append(dict(t=i['duration_s'],pose=env.pose[0].tolist(),ee=i['ee_xyz'][:2],
                                 obj=env.object_xy[0].tolist(),goal=env.goal.tolist(),links=links.tolist(),speed=i['base_speed'],
                                 ee_distance=i['ee_distance_m'],reason=i['reason'],ir=bool(i['ir_break_detected'])))
                if done[0]:
                    break
            old=next(x for x in read(RUN/f'evaluation_{t}_common_deterministic.json') if x['seed']==seed)
            tracks.append(dict(step=t,rows=rows,logged_min=old['ee_min'],logged_reason=old['reason']))
        finally:
            env.close()
    (MEDIA/'replay_verification.json').write_text(json.dumps(
        [dict(checkpoint=t['step'],seed=seed,logged_min_ee_m=t['logged_min'],
              replay_min_ee_m=min(r['ee_distance'] for r in t['rows']),
              logged_reason=t['logged_reason'],replay_reason=t['rows'][-1]['reason']) for t in tracks],indent=2)+'\n')
    matplotlib.rcParams['animation.ffmpeg_path']=get_ffmpeg_exe()
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    fig.suptitle('Learned policy · same initial conditions · CPU replay')
    n=min(160,max(len(t['rows']) for t in tracks))
    points=np.array([v for t in tracks for row in t['rows'][:n] for v in
                     (row['pose'][:2],row['obj'],row['ee'])])
    with FFMpegWriter(fps=10,codec='libx264',extra_args=['-pix_fmt','yuv420p','-movflags','+faststart']).saving(fig,MEDIA/'learned_policy_comparison.mp4',100) as writer:
        for i in range(n):
            for ax,track in zip(axes,tracks):
                k=min(i,len(track['rows'])-1)
                row=track['rows'][k]
                x,y,q=row['pose']
                rot=np.array([[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]])
                ax.clear()
                for t in tables:
                    ax.add_patch(Polygon(t,color='#aeb4bd',alpha=.5))
                for foot in footprints:
                    ax.add_patch(Polygon(foot@rot.T+[x,y],color='#095F70',alpha=.65))
                xy=np.array([v['pose'][:2] for v in track['rows'][:k+1]])
                ax.plot(*xy.T,color='#288FA4')
                ax.plot(*np.array(row['links']).T,'o-',color='#E69943',markersize=3)
                ax.scatter(*row['ee'],color='#E67036',s=24,label='EE')
                ax.scatter(*row['obj'],marker='x',color='#AE3447',s=45,label='Object')
                ax.add_patch(Circle(row['goal'],env.reward_cfg.radius,fill=False,linestyle=':'))
                ax.set(xlim=(points[:,0].min()-.28,points[:,0].max()+.28),
                       ylim=(points[:,1].min()-.28,points[:,1].max()+.28),aspect='equal',
                       xlabel='x (m)',ylabel='y (m)',
                       title=f"{track['step']:,} | {row['t']:.1f}s | {row['reason']}\nEE {row['ee_distance']:.2f} m · base {row['speed']:.2f} m/s")
            writer.grab_frame()
    plt.close(fig)


if __name__=='__main__':
    charts()
    replay()
