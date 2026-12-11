"""Summarize comparable samples and preserve the v20 study in the history notebook."""
import base64
from collections import Counter, defaultdict
import hashlib
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)


def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(name,data):
    (HERE/f'{name}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def save(name,fig):
    fig.tight_layout()
    fig.savefig(FIG/f'{name}.png',dpi=120)
    plt.close(fig)


def v19_audit():
    previous=ROOT/'reward_redesign_v19'
    p=read(previous/'paired_differences.json')
    def wins(name):
        return sum(row['R19-1']>0 for row in p[name].values())
    cases=read(previous/'cpu_out_of_bounds.json')['trajectories']['out_of_bounds']
    stop=read(previous/'cpu_initial_stop.json')['trajectories']['initial_stop']
    stop={row['seed']:row['reward']['R19-1']['discounted'] for row in stop}
    rows=[dict(seed=row['seed'],reason=row['end'],
        task=row['reward']['R19-1']['discounted']-stop[row['seed']],
        training=row['reward']['R19-1']['with_penalty']['20']-stop[row['seed']]) for row in cases]
    archive=[]
    for f in (ROOT/'planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb',
              previous/'reward_diagnostics.json',previous/'paired_differences.json'):
        with f.open('rb') as stream:
            archive.append(dict(path=str(f.relative_to(ROOT)),sha256=hashlib.file_digest(stream,'sha256').hexdigest(),
                                bytes=f.stat().st_size))
    write('archive_verification',dict(moved=False,files=archive))
    write('v19_audit',dict(safe_above_stop=wins('safe_approach_minus_initial_stop'),
        front_above_side=wins('front_approach_minus_side_approach'),
        out_of_bounds_task_wins=sum(r['task']>0 for r in rows),
        out_of_bounds_training_wins=sum(r['training']>0 for r in rows),rows=rows))


def physical():
    observed=defaultdict(dict)
    by_name={}
    for path in sorted([*HERE.glob('physical_*.json'),*HERE.glob('physical_*.json.gz')]):
        record=read(path)
        kind=record['kind']
        by_name[kind]=record['episodes']
        for summary,history in zip(record['episodes'],record['histories']):
            for row in history:
                if row['unsafe'] or row['task_phase']>=2 or row['step_elapsed']<.099999:
                    continue
                x,y=row['grasp_relative_xy']
                d=float(np.hypot(x,y))
                angle=abs(np.degrees(np.arctan2(y,x)))
                sector=('front' if angle<=30 else 'side' if 60<=angle<=120 else
                        'rear' if angle>=150 else None)
                if sector is None:
                    continue
                key=(summary['seed'],int(d/.05),int(abs(row['base_speed'])/.10),int(row['ee_speed']/.10))
                # At most one sample per seed and matching bin, preventing
                # long-dwelling trajectories from providing repeated votes.
                observed[key].setdefault(sector,dict(distance=d,y=y,base_speed=row['base_speed'],
                    ee_speed=row['ee_speed'],dt=row['step_elapsed'],source=kind,
                    entry=row['current_entry'],broad=float(sum(row['broad_integral'])/row['step_elapsed']),
                    old=float((row['legacy']['pre_dense']+row['legacy']['grasp_dense'])/row['step_elapsed'])))
    triplets=[dict(bin=list(key),**members) for key,members in observed.items()
              if {'front','side','rear'}<=members.keys()]
    duo={}
    for target in ('side','rear'):
        duo[target]=[dict(bin=list(key),front=rows['front'],other=rows[target]) for key,rows in observed.items()
                     if {'front',target}<=rows.keys()]
    write('matched_approach',dict(d_bin=.05,base_velocity_bin=.10,ee_velocity_bin=.10,dt=.1,
         triplets=triplets,pairs=duo,occupied_bins=len(observed),
         per_sector_bins={k:sum(k in v for v in observed.values()) for k in ('front','side','rear')}))
    compact={}
    for name,episodes in by_name.items():
        compact[name]=dict(reasons=dict(Counter(row['reason'] for row in episodes)),
            success=sum(row['success'] for row in episodes),
            min_ee=float(np.mean([row['ee_min'] for row in episodes])),scores={})
        for key in episodes[0]['scores']:
            compact[name]['scores'][key]={}
            for candidate in episodes[0]['scores'][key]:
                fields=episodes[0]['scores'][key][candidate]
                metrics={field:float(np.mean([row['scores'][key][candidate][field] for row in episodes]))
                         for field in fields if np.isscalar(fields[field])}
                if 'initial_stop' in by_name:
                    baseline={r['seed']:r['scores'][key][candidate] for r in by_name['initial_stop']}
                    diffs=[row['scores'][key][candidate]['discounted_training']-
                           baseline[row['seed']]['discounted_training'] for row in episodes]
                    metrics.update(paired_training_difference=diffs,wins=sum(delta>1e-8 for delta in diffs),
                        median_paired_difference=float(np.median(diffs)),
                        std_paired_difference=float(np.std(diffs)))
                compact[name]['scores'][key][candidate]=metrics
    write('trajectory_summary',compact)
    return compact,triplets,duo


def figures(summary):
    data=read(HERE/'geometry.json')
    angles=['front','side','rear']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for label in angles:
        rows=[r for r in data if r['weight']=='W2' and r['beta']==5 and r['smooth']
              and r['sector']==label and abs(r['opening']-.09)<1e-8 and r['size_factor']==1]
        axes[0].plot([r['distance'] for r in rows],[r['total'] for r in rows],'.-',label=label)
        if label=='front':
            axes[1].stackplot([r['distance'] for r in rows],np.array([r['rates'] for r in rows]).T,
                              labels=['Distance','Wide direction','Entry'])
    for ax in axes:
        ax.legend();ax.set_xlabel('EE to object distance (m)');ax.set_ylabel('Reward rate')
    save('direction_and_connection',fig)

    x,y=np.meshgrid(np.linspace(-.55,.55,240),np.linspace(-.45,.45,180))
    d=np.hypot(x,y)
    distance=.5*np.exp(-2*d*d)+.5*np.exp(-100*d*d)
    dx=np.maximum(.02-x,0)+np.maximum(x-.09,0)
    dy=np.maximum(abs(y)-.025,0)
    entry=np.exp(-(dx/(.07/3))**2-(y/.025)**2-(dy/(.07/3))**2)
    u=np.clip((.20-d)/.05,0,1)
    u=u*u*(3-2*u)
    g=entry*entry*(3-2*entry)
    front=(1+x/np.sqrt(d*d+1e-6))/2*np.exp(-5*d*d)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for label,z,ax in (('R19-1',distance*(1-u)+entry*u,axes[0]),
                       ('R20-1',.4*distance+.3*(1-g)*front+.3*g*entry,axes[1])):
        contour=ax.contourf(x,y,z,levels=np.linspace(0,1,21),cmap='viridis')
        ax.set(title=label,xlabel='Gripper x (m)',ylabel='Gripper y (m)',aspect='equal')
    fig.colorbar(contour,ax=axes)
    fig.savefig(FIG/'gripper_field.png',dpi=120)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3))
    t=np.arange(450)*.1
    for gamma in (.995,.998,.999):
        powers=gamma**np.arange(len(t))
        axes[0].plot(t,60*powers,label=f'{gamma}')
        axes[1].plot(t,.1*np.cumsum(powers),label=f'{gamma}')
        axes[2].plot(t,(gamma*.95)**np.arange(len(t)),label=f'{gamma}')
    for ax,title in zip(axes,('Discounted success bonus','Dense reward ceiling','GAE weight')):
        ax.set(xlabel='Time (s)',title=title);ax.legend()
    save('discount',fig)
    if summary:
        fig,ax=plt.subplots(figsize=(12,4))
        cases=list(summary)
        for i,name in enumerate(('R20-0','R20-1','R20-2','R20-3')):
            ax.bar(np.arange(len(cases))+(i-1.5)*.2,[summary[c]['scores']['0.995/30'][name]['discounted_training']
                             for c in cases],width=.18,label=name)
        ax.set_xticks(np.arange(len(cases)),cases,rotation=55,ha='right')
        ax.set_ylabel('Discounted training return (kappa 30)');ax.legend()
        save('training_returns',fig)
    path=HERE/'controller.json'
    if path.exists():
        data=read(path)
        fig,axes=plt.subplots(1,2,figsize=(8,3))
        for ax,field,title in zip(axes,('fallback','ee_rms'),('Fallback rate','Realized EE RMS (m/s)')):
            ax.bar(list(data),[r[field] for r in data.values()]);ax.set_title(title)
        save('controller',fig)
    comparison=HERE/'matched_motion.json'
    if comparison.exists():
        data=read(comparison)
        modes=('velocity','angle')
        fig,axes=plt.subplots(1,2,figsize=(8,3))
        for ax,field,title in zip(axes,('planar_rmse','yaw_rmse'),('Translation RMSE (m/s)','Rotation RMSE (rad/s)')):
            ax.bar(modes,[np.mean([case[field] for case in data[mode]['metrics'].values()]) for mode in modes])
            ax.set_title(title)
        save('matched_motion',fig)
    path=HERE/'branches.json'
    if path.exists():
        branch=read(path)['branch']
        names=list(branch)
        vals=[branch[k]['episode']['scores']['0.995/30']['R20-1']['discounted_training'] for k in names]
        fig,ax=plt.subplots(figsize=(10,3))
        ax.bar(names,vals)
        ax.tick_params(axis='x',rotation=20)
        ax.set_ylabel('Post-branch discounted training return')
        save('branches',fig)
    path=HERE/'witness.json'
    if path.exists():
        rows=read(path)['fast_success']['rows']
        times=np.array([x['duration_s'] for x in rows])
        xy=np.array([x['ee_xyz'][:2] for x in rows])
        fig,ax=plt.subplots(figsize=(9,4))
        ax.plot(times,[r['base_speed'] for r in rows],label='Base m/s')
        ax.plot(times,[r['base_angular_velocity'] for r in rows],label='Base yaw rad/s')
        ax.plot(times[1:],np.linalg.norm(np.diff(xy,axis=0),axis=1)/np.diff(times),label='World EE m/s')
        ax.plot(times,[r['sensor_grasp'] for r in rows],label='Hold flag')
        ax.set_xlabel('Episode time (s)');ax.legend()
        save('grasp_timing',fig)


def history():
    path=ROOT/'planar_grasp_research_history.ipynb'
    book=read(path)
    book['cells']=[c for c in book['cells'] if c.get('id') not in ('v20-study','v20-figures')]
    text='\n\n'.join((HERE/f).read_text() for f in ('v20_design.md','validation_report.md'))
    files=[(f.stem,base64.b64encode(f.read_bytes()).decode()) for f in sorted(FIG.glob('*.png'))]
    code='from IPython.display import Image, display\nimport base64\nfor name, encoded in '+repr(files)+':\n    print(name)\n    display(Image(data=base64.b64decode(encoded)))\n'
    book['cells'] += [dict(cell_type='markdown',metadata={},id='v20-study',source=text.splitlines(True)),
        dict(cell_type='code',metadata={},id='v20-figures',source=code.splitlines(True),execution_count=None,
             outputs=[dict(output_type='display_data',metadata={},data={'image/png':a,'text/plain':[n]}) for n,a in files])]
    path.write_text(json.dumps(book,ensure_ascii=False))


if __name__=='__main__':
    v19_audit()
    summary,_,_=physical()
    figures(summary)
    if (HERE/'validation_report.md').exists():
        history()
