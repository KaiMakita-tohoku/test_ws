"""Render the recorded tracking and exploration trials with velocity vectors."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon
import numpy as np

HERE=Path(__file__).resolve().parent
book=json.loads((HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
scope={}
for cell in book['cells']:
    exec(''.join(cell['source']),scope)
from single_pickplace.rl.planar_grasp.twist_kinematics import TwistKinematics
config=scope['CONFIG']
model=TwistKinematics(config).model
if os.environ.get('PLANAR_FFMPEG_EXE'):
    matplotlib.rcParams['animation.ffmpeg_path']=os.environ['PLANAR_FFMPEG_EXE']


def draw(ax,rows,index,name):
    ax.clear()
    row=rows[min(index,len(rows)-1)]
    pose=np.array(row['pose'])
    tool=np.array(row['ee'][:2])
    yaw=pose[2]
    def rot(y):
        return np.array([[np.cos(y),np.sin(y)],[-np.sin(y),np.cos(y)]])
    table=np.array(config.table_pose)
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.asarray(config.table_size)/2
    ax.add_patch(Polygon(corners@rot(table[2])+table[:2],alpha=.3,color='gray'))
    ax.add_patch(Polygon(np.array([[-.2,-.14],[.2,-.14],[.2,.14],[-.2,.14]])@rot(yaw)+pose[:2],
                         alpha=.35,color='steelblue'))
    _,points=model.fk(pose[3:8],True)
    ax.plot(*(np.asarray(points)[:,:2]@rot(yaw)+pose[:2]).T,'o-',color='steelblue',ms=3)
    ax.plot(*np.array([r['pose'][:2] for r in rows[:index+1]]).T,color='steelblue',alpha=.6)
    ax.plot(*np.array([r['ee'][:2] for r in rows[:index+1]]).T,color='darkviolet',alpha=.6)
    ax.plot(*row['obj'],'ko',ms=4)
    ax.plot(*np.vstack((tool,tool+.08*np.array([np.cos(row['yaw']),np.sin(row['yaw'])]))).T,'k-')
    for key,color in (('request','firebrick'),('actual','forestgreen')):
        xy=np.asarray(row[key][:2])@rot(yaw)*.6
        ax.quiver(*tool,*xy,angles='xy',scale_units='xy',scale=1,color=color)
    ax.set(xlim=(-2,2.5),ylim=(-2.7,1.8),aspect='equal',
           title=f"{name} | {row['t']:.2f}s | fallback={row['fallback']}",
           xlabel='World x (m)',ylabel='World y (m)')


def movie(series,output):
    size=len(series)
    fig,ax=plt.subplots(1,size,figsize=(6*size,5),squeeze=False)
    writer=FFMpegWriter(fps=10,codec='libx264')
    fig.suptitle('Base-frame EE commands rotated into world | arrows: red command, green actual | 0.6 s scale')
    with writer.saving(fig,str(HERE/output),100):
        for i in range(max(len(rows) for _,rows in series)):
            for (name,rows),axis in zip(series,ax[0]):
                draw(axis,rows,i,name)
            writer.grab_frame()
    plt.close(fig)


if __name__=='__main__':
    tracking=json.loads((HERE/'velocity_tracking_validation.json').read_text())
    movie([(m,tracking['modes'][m]['rows'][7]) for m in ('qp','jerk')],'tracking_comparison.mp4')
    paths=list(HERE.glob('explore_*gaussian_0.json'))
    if paths:
        series=[]
        for path in sorted(paths):
            data=json.loads(path.read_text())[0]
            rows=[dict(r,pose=r['position'],ee=r['ee_world'],yaw=r['ee_yaw'],actual=r['ee_speed'],
                       request=(np.array(r['action'][2:])*[.38,.38,1.15]).tolist(),t=(i+1)*config.dt)
                  for i,r in enumerate(data['trace'])]
            series.append((data['controller'],rows))
        movie(series,'exploration_cpu.mp4')
