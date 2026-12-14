"""Derive portable GPU comparison tables and plots from existing run artifacts."""
import json
from collections import Counter
import numpy as np
from common import read,write
from telemetry25 import approach_advantage

def average(values):
    valid=[v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None

def summarize_gpu(root,conditions):
    out={}
    for condition in conditions:
        folder=root/'gpu'/condition
        if not folder.exists(): continue
        path=folder/'rollouts.jsonl'
        rollouts=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        evaluations=[]
        for file in sorted(folder.glob('evaluation_*.json')):
            name=file.stem.removeprefix('evaluation_')
            if not name.isdigit(): continue
            timing=folder/f'evaluation_timing_{name}.json'
            for mode,episodes in read(file).items():
                n=len(episodes)
                if not n: continue
                parts=Counter(part for e in episodes for part in set(e['collision_parts']))
                approach={}
                for distance in (.30,.15,.10):
                    key=str(distance)
                    windows=[e['safe_windows'][key] for e in episodes]
                    records=[e.get('approach',{}).get(key,{}) for e in episodes]
                    reached=sum(w['reached_before_violation'] for w in windows)
                    approach[key]=dict(reached_before_violation=reached,
                        reached_any=sum(e['ee_min']<=distance for e in episodes),
                        safe={str(w):sum(v.get('windows',{}).get(str(w))=='safe' for v in windows) for w in (.5,1.,2.)},
                        censored={str(w):sum(v.get('windows',{}).get(str(w))=='censored' for v in windows) for w in (.5,1.,2.)},
                        safe_departure=sum(v.get('safe_departure',False) for v in records),
                        collision_after=sum(v.get('collision_after',False) for v in records),
                        approach_speed_change=average([v.get('approach_speed_change') for v in records]),
                        near_speed=average([v.get('mean_near_speed') for v in records]),
                        depart_speed=average([v.get('leave_speed') for v in records]))
                evaluations.append(dict(steps=int(name),mode=mode,n=n,
                    elapsed_all_modes_s=read(timing)['seconds'] if timing.exists() else None,
                    collision_parts=dict(parts),unsafe=sum(e['unsafe'] for e in episodes),
                    endings=dict(Counter(e['reason'] for e in episodes)),
                    average={k:average([e.get(k) for e in episodes]) for k in
                             ('ee_min','speed','stop_fraction','still','yaw','base_distance','hold_seconds','post_grasp_distance')},
                    task={k:sum(bool(e.get(k)) for e in episodes) for k in ('entry','ir','valid_moving_grasp','success')},
                    approach=approach,risk_responses=dict(Counter(e['risk_response']['category'] for e in episodes
                                                                if e.get('risk_response')))))
        keys=('distance','elapsed','episode_starts','safety','done','entry','grasp','advantages')
        packets={k:[] for k in keys}
        for file in sorted((folder/'rollouts').glob('*.npz')):
            with np.load(file) as payload:
                for k in keys: packets[k].append(payload[k])
        out[condition]=dict(evaluations=evaluations,rollouts=rollouts,
            approach_advantage=approach_advantage(packets) if packets['distance'] else {})
    if out:
        write(root/'results/gpu_comparison.json',out)
    return out


def plot_gpu(root,folder):
    path=root/'results/gpu_comparison.json'
    if not path.exists(): return
    import matplotlib.pyplot as plt
    out=read(path)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for condition,values in out.items():
        rows=[r for r in values['evaluations'] if r['mode']=='deterministic']
        if not rows: continue
        x=[r['steps'] for r in rows]
        series=[
            [r['average']['ee_min'] for r in rows],
            [[r['collision_parts'].get(part,0)/r['n'] for r in rows] for part in
             ('Left_Wheel_Tire_Link','Right_Wheel_Tire_Link','Chasis_Link')],
            [r['approach']['0.3']['safe']['0.5']/r['n'] for r in rows],
            [r['average']['speed'] for r in rows],
            [r['average']['stop_fraction'] for r in rows],
            [r['unsafe']/r['n'] for r in rows]]
        labels=('Minimum EE distance (m)','Part collision fractions','30 cm + safe 0.5 s fraction',
                'Forward speed (m/s)','Translational stop fraction','Unsafe fraction')
        for i,(ax,y,label) in enumerate(zip(axes.flat,series,labels)):
            if i==1:
                for values,part in zip(y,('left','right','chassis')):
                    ax.plot(x,values,'.-',label=f'{condition} {part}')
            else: ax.plot(x,y,'.-',label=condition)
            ax.set(xlabel='Transitions',title=label)
    axes.flat[0].legend()
    if axes.flat[1].lines: axes.flat[1].legend(fontsize=5,ncol=2)
    fig.tight_layout()
    fig.savefig(folder/'gpu_eval_progress.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for condition,data in out.items():
        rows=[r for r in data['evaluations'] if r['mode']=='deterministic']
        if rows:
            xs=[r['average']['ee_min'] for r in rows]
            axes[0].plot(xs,[r['unsafe']/r['n'] for r in rows],'.-',label=condition)
            axes[1].plot(xs,[r['average']['speed'] for r in rows],'.-',label=condition)
    for ax,label in zip(axes,('Unsafe fraction','Forward speed (m/s)')):
        ax.set(xlabel='Minimum EE distance (m)',ylabel=label)
        if ax.lines: ax.legend()
    fig.tight_layout()
    fig.savefig(folder/'gpu_distance_tradeoffs.png',dpi=150)
    plt.close(fig)
    for condition in out:
        traces=root/'gpu'/condition/'traces'
        files=sorted(traces.glob('*_deterministic.json'),key=lambda p:int(p.stem.split('_')[0]))
        if not files: continue
        fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
        counts=0
        for episode in read(files[-1]):
            t=episode['trace']
            first=next((i for i,r in enumerate(t) if any(v is not None and v<=.07
                         for v in r['risk25']['predicted_parts_m'])),None)
            if first is None: continue
            counts+=1
            start=max(0,first-10)
            stop=min(len(t),first+11)
            x=[r['duration_s']-t[first]['duration_s'] for r in t[start:stop]]
            for i,ax in enumerate(axes):
                ax.plot(x,[r['action_vector'][i] for r in t[start:stop]],alpha=.35)
                ax.axvline(0,color='gray',alpha=.1)
        axes[0].set(ylabel='Forward action',title=f'{condition}, first warning, n={counts}')
        axes[1].set(xlabel='Seconds from warning',ylabel='Yaw action')
        fig.tight_layout()
        fig.savefig(folder/f'{condition}_warning_commands.png',dpi=150)
        plt.close(fig)
    for condition,values in out.items():
        r=values['rollouts']
        if not r: continue
        fig,ax=plt.subplots(2,2,figsize=(10,7))
        x=[row['steps'] for row in r]
        for key in ('actor','critic'):
            ax[0,0].plot(x,[row['ppo'].get('input_norms_existing_added',{}).get(key,[None,None])[1] for row in r],label=key)
        ax[0,0].set_title('Added input weight norms')
        ax[0,0].legend()
        for i,name in enumerate(('Approach','Grasp','Transport','Safety / Time')):
            ax[1,0].plot(x,[(row.get('gradient') or {}).get('norm',[None]*4)[i] for row in r],label=name)
        ax[1,0].set_title('Head gradient norms')
        ax[1,0].legend(fontsize=7)
        for key in ('actor','critic'):
            ax[0,1].plot(x,[average([average(v) for v in row['ppo'].get('observation_sensitivity',{}).get(key,[])]) for row in r],label=key)
        ax[0,1].set_title('Absolute added-input sensitivity')
        ax[0,1].legend()
        for mode,data in values['approach_advantage'].get('0.3',{}).items():
            if data['n']:
                ax[1,1].plot(range(4),data['head_advantage_mean'],'.-',label=f"{mode} n={data['n']}")
        ax[1,1].set_title('Head advantages, EE ≤ 30 cm')
        if ax[1,1].lines: ax[1,1].legend(fontsize=6)
        fig.savefig(folder/f'{condition}_observation_gradients.png',dpi=150)
        plt.close(fig)

def gpu_videos(root,video_settings):
    from single_pickplace.diagnostics_v20 import video
    from runner25 import load
    files=[]
    specifications=(
        ('safe_approach',lambda e:e['safe_windows']['0.3'].get('windows',{}).get('0.5')=='safe'),
        ('maintained_speed_turn',lambda e:(e.get('risk_response') or {}).get('category')=='steering_with_speed_maintained'),
        ('left_wheel',lambda e:'Left_Wheel_Tire_Link' in e['collision_parts']),
        ('stopping',lambda e:e['stop_fraction']>=.75),('entry',lambda e:e['entry']),
        ('moving_grasp',lambda e:e['valid_moving_grasp']),('success',lambda e:e['success']))
    for folder in sorted((root/'gpu').glob('V25-*')):
        choices={}
        for ev in sorted(folder.glob('evaluation_*.json')):
            step=ev.stem.removeprefix('evaluation_')
            if not step.isdigit(): continue
            for mode,rows in read(ev).items():
                path=folder/'traces'/f'{step}_{mode}.json'
                if not path.exists(): continue
                for label,allowed in specifications:
                    examples=[e for e in rows if allowed(e)]
                    if examples:
                        best=min(examples,key=lambda e:e['ee_min'])
                        if label not in choices or best['ee_min']<choices[label][0]:
                            choices[label]=(best['ee_min'],best['seed'],path)
        if not choices: continue
        target=root/'videos'/'gpu'/folder.name
        target.mkdir(parents=True,exist_ok=True)
        _,cfg,*_=load()
        traces={name:next(e['trace'] for e in read(f) if e['seed']==seed)
                for name,(_,seed,f) in choices.items()}
        with video_settings(): video({'traces':traces},cfg,target,label=folder.name)
        write(target/'selection.json',{name:dict(seed=choices[name][1],file=str(choices[name][2]))
                                      if name in choices else None for name,_ in specifications})
        files.extend(target.glob('*.mp4'))
    return files
