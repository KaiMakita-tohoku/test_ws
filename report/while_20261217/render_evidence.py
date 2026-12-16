"""Generate the report's figures and deterministic trajectory movies from saved results."""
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


def _rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(xy) @ np.array([[c, s], [-s, c]])


def show_robot(filename, tracks, env, *, headline=''):
    """Draw the original simulator footprints and joint kinematics from above."""
    import matplotlib as mpl
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, Polygon
    from matplotlib.font_manager import FontProperties
    from imageio_ffmpeg import get_ffmpeg_exe

    font_path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font=FontProperties(fname=font_path) if font_path.exists() else FontProperties()
    g,c=env.geometry,env.c
    bodies=[(name.lower(),p.numpy()) for name,p in zip(g.names,g.polygons)]
    assert len(bodies)==3 and sum('wheel' in name for name,_ in bodies)==2
    tables=[p.numpy() for p in g.tables]
    fig,axes=plt.subplots(2 if len(tracks)>2 else 1,min(len(tracks),2),
                         figsize=(11,7.1 if len(tracks)>2 else 5.1),squeeze=False)
    fig.patch.set_facecolor('#f7fafc')
    fig.subplots_adjust(left=.065,right=.97,bottom=.07,top=.83,wspace=.15,hspace=.41)
    fig.suptitle(headline,fontproperties=font,fontsize=18,y=.982)
    fig.text(.5,.912,'青：車体・進行方向　 橙：アーム・グリッパ　 赤：対象物　 灰：机　 緑の円：目的領域',
             ha='center',fontproperties=font,fontsize=10)
    frames=max(len(t['rows']) for t in tracks)
    assert all(t['rows'][0]['t']==0 for t in tracks)
    poster_frame=0
    points=[]
    for track in tracks:
        for row in track['rows'][:frames]:
            pose=np.asarray(row['pose'])
            points.extend([row['obj'],row['ee'],*row['links']])
            for _,body in bodies:
                points.extend(_rotate(body,pose[2])+pose[:2])
    points=np.asarray(points)
    low,high=points.min(0)-.12,points.max(0)+.12
    end={'running':'動作中','success':'搬送成功','body_collision':'車体衝突',
         'finger_penetration':'指が貫通','out_of_bounds':'範囲外','timeout':'時間切れ','holding_failure':'把持喪失','comparison_end':'比較区間の終わり（未達）','initial':'開始位置'}
    mpl.rcParams['animation.ffmpeg_path']=get_ffmpeg_exe()
    tmp=MEDIA/f'.{filename}.mp4'
    with FFMpegWriter(fps=10,codec='libx264',extra_args=['-pix_fmt','yuv420p','-movflags','+faststart']).saving(fig,tmp,100) as writer:
        for k in range(frames+10):
            for ax,t in zip(axes.flat,tracks):
                i=min(k,len(t['rows'])-1)
                r=t['rows'][i]
                pose=np.asarray(r['pose'])
                xy,yaw=pose[:2],pose[2]
                ax.clear()
                ax.set_facecolor('#fbfdff')
                for table in tables:
                    ax.add_patch(Polygon(table,facecolor='#d2d8dc',edgecolor='#768390',linewidth=1.1))
                ax.add_patch(Circle(r['goal'],env.reward_cfg.radius,fill=False,edgecolor='#26895b',lw=1.4,ls='--'))
                history=np.array([j['pose'][:2] for j in t['rows'][:i+1]])
                ax.plot(*history.T,color='#61afca',linewidth=1,alpha=.7,zorder=2)
                for name,body in bodies:
                    wheel='wheel' in name
                    ax.add_patch(Polygon(_rotate(body,yaw)+xy,facecolor='#344556' if wheel else '#7bb9d7',
                                 edgecolor='#153e59',linewidth=1.2,zorder=3 if wheel else 2))
                axle=_rotate(g.axle.numpy(),yaw)+xy
                arrow=_rotate([.13,0],yaw+g.heading)
                ax.annotate('',xy=axle+arrow,xytext=axle,
                            arrowprops=dict(arrowstyle='-|>',color='#135782',linewidth=2),zorder=6)
                links=np.asarray(r['links'])
                ax.plot(*links.T,color='#9e4e15',lw=5,zorder=4,solid_capstyle='round')
                ax.plot(*links.T,'o-',color='#f1a648',lw=2.6,ms=3.5,zorder=5)
                center=np.asarray(r['ee'])
                opening=r.get('opening',c.opening)
                half=opening/2
                for sign in (-1,1):
                    y=sign*(half+c.finger_thickness/2)
                    finger=np.array([[-c.finger_length/2,y-c.finger_thickness/2],
                                     [ c.finger_length/2,y-c.finger_thickness/2],
                                     [ c.finger_length/2,y+c.finger_thickness/2],
                                     [-c.finger_length/2,y+c.finger_thickness/2]])
                    ax.add_patch(Polygon(_rotate(finger,r['ee_yaw'])+center,color='#ac4f20',zorder=7))
                ax.scatter(*center,s=14,color='#ffcc74',edgecolors='#9e4e15',zorder=8)
                oyaw=r.get('object_yaw')
                if oyaw is None:
                    ax.add_patch(Circle(r['obj'],c.object_size[0]/2,color='#bc3750',zorder=9))
                else:
                    ax.add_patch(Polygon(_rotate(g.object_corners.numpy(),oyaw)+r['obj'],
                                 facecolor='#bc3750',edgecolor='#7b1e37',zorder=9))
                finished=k>=len(t['rows'])-1
                reason=r['reason']
                if reason=='running' and finished:
                    reason='comparison_end'
                event=end.get(reason,reason)
                if finished:
                    ax.text(.5,.075,f"{r['t']:.2f} 秒で終了｜{event}",transform=ax.transAxes,
                            ha='center',va='center',fontproperties=font,fontsize=10,color='white',zorder=10,
                            bbox=dict(boxstyle='round,pad=.35',facecolor='#17374b',edgecolor='none',alpha=.9))
                held='　保持中' if r.get('held') else ''
                ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect='equal')
                ax.grid(lw=.5,alpha=.23)
                ax.tick_params(labelsize=8)
                ax.set_title(f"{t['label']}\n{r['t']:.1f} s｜台車 {r['speed']:.2f} m/s｜手先距離 {r['ee_distance']:.2f} m\n{event}{held}",
                             fontproperties=font,fontsize=10,pad=2)
            if k==poster_frame:
                fig.savefig(MEDIA/f'{filename}.jpg',dpi=100)
            writer.grab_frame()
    plt.close(fig)
    tmp.replace(MEDIA/f'{filename}.mp4')


def project_saved(rows, env, legacy=False):
    """Apply forward kinematics to stored joint angles without rerunning physics."""
    g=env.geometry
    q=g.tensor([r['q'] if legacy else r['after']['q'] for r in rows])
    _,ee_yaws,links=g.fk(q)
    projected=[]
    for i,row in enumerate(rows):
        state=row if legacy else row['after']
        pose=state['pose']
        projected.append(dict(t=row['time'] if legacy else state['t'],pose=pose,
            ee=state['ee'][:2],ee_yaw=float(ee_yaws[i])+pose[2],
            obj=state['object'],goal=state['goal'],
            links=(_rotate(links[i,:,:2].numpy(),pose[2])+pose[:2]).tolist(),
            speed=row['speed'] if legacy else state['velocity'][0],
            ee_distance=row['ee_distance'] if legacy else row['distance'],
            held=row['held'],reason=row['reason']))
    first=rows[0]
    if legacy:
        pose=first['before_pose']
        joint=first['before_q']
        obj=first['before_object']
        speed=first['before_velocity'][0]
    else:
        before=first['before']
        pose=before['pose']
        joint=before['q']
        obj=before['object']
        speed=before['velocity'][0]
    tool,yaw,links=g.fk(g.tensor([joint]))
    ee=_rotate(tool[0,:2].numpy(),pose[2])+pose[:2]
    initial=dict(t=0.,pose=pose,ee=ee.tolist(),ee_yaw=float(yaw[0])+pose[2],
        obj=obj,goal=projected[0]['goal'],links=(_rotate(links[0,:,:2].numpy(),pose[2])+pose[:2]).tolist(),
        held=False,speed=speed,ee_distance=float(np.linalg.norm(np.asarray(obj)-ee)),reason='initial')
    return [initial,*projected]


def diagnostic_videos(env):
    v29=read(ROOT/'reward_redesign_v29'/'results'/'dynamic_traces.json')
    tracks=[dict(label='通常初期状態・関節目標角指令',rows=project_saved(v29['normal_A'],env,True))]
    show_robot('transport_diagnostic',tracks,env,headline='移動把持・搬送の成立確認｜診断用指令')
    v30=read(ROOT/'reward_redesign_v30'/'results'/'replay_traces.json')
    tracks=[dict(label=label,rows=project_saved(v30[key],env)) for key,label in (
            ('A_R0','関節目標角・保存指令の再生'),('B_R2','手先速度・従来の範囲'),
            ('C_R2','手先速度・指令範囲を拡大'),('D_R2','手先速度・範囲拡大と認証候補選択'))]
    show_robot('control_method_comparison',tracks,env,headline='通常初期状態からの動作再現｜制御方式の比較')


def replay():
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'reward_redesign_v25'))
    import runner25 as base
    _,cfg,r,s,_=base.load()
    tracks=[]
    seed=31004
    render_env=base.env_for('V22-D',cfg,r,s,1,'cpu',False,base.SPEC)
    try:
        diagnostic_videos(render_env)
        for t in (32768,65536):
            m=base.StablePPO.load(RUN/f'checkpoint_{t}.zip',device='cpu')
            env=base.env_for('V22-D',cfg,r,s,1,'cpu',False,base.SPEC)
            try:
                env.reset()
                env._reset_indices([0],[seed])
                env.auto_reset=False
                obs=env.observation().numpy()
                g=env.geometry
                def frame(t,speed,reason,held,distance=None):
                    _,_,local_links,ee,ee_yaw,_=env.state()
                    links=g.rotate(local_links[0,:,:2],env.pose[0,2])+env.pose[0,:2]
                    if distance is None:
                        distance=float(torch.linalg.vector_norm(env.object_xy[0]-ee[0]))
                    return dict(t=t,pose=env.pose[0].tolist(),ee=ee[0].tolist(),
                        ee_yaw=float(ee_yaw[0]),opening=float(env.opening[0]),object_yaw=float(env.object_yaw[0]),
                        obj=env.object_xy[0].tolist(),goal=env.goal.tolist(),links=links.tolist(),
                        speed=speed,ee_distance=distance,reason=reason,held=held)
                rows=[frame(0.,float(env.velocity[0,0]),'initial',False)]
                for _ in range(round(cfg.duration/cfg.dt)+1):
                    with torch.no_grad():
                        a=m.policy.get_distribution(m.policy.obs_to_tensor(obs)[0]).get_actions(deterministic=True).numpy()
                    obs,_,done,info=env.step(a)
                    i=info[0]
                    rows.append(frame(i['duration_s'],i['base_speed'],i['reason'],
                                      bool(i['sensor_grasp']),i['ee_distance_m']))
                    if done[0]:
                        break
                old=next(x for x in read(RUN/f'evaluation_{t}_common_deterministic.json') if x['seed']==seed)
                tracks.append(dict(step=t,label=f'{t:,}遷移後の方策',rows=rows,logged_min=old['ee_min'],logged_reason=old['reason']))
            finally:
                env.close()
        show_robot('learned_policy_comparison',tracks,render_env,headline='学習途中と最終の方策｜同じ開始位置から比較')
        (MEDIA/'replay_verification.json').write_text(json.dumps(
            [dict(checkpoint=t['step'],seed=seed,logged_min_ee_m=t['logged_min'],
                  replay_min_ee_m=min(r['ee_distance'] for r in t['rows'][1:]),
                  start_s=t['rows'][0]['t'],end_s=t['rows'][-1]['t'],
                  logged_reason=t['logged_reason'],replay_reason=t['rows'][-1]['reason']) for t in tracks],indent=2)+'\n')
    finally:
        render_env.close()


if __name__=='__main__':
    charts()
    replay()
