"""Aggregate physical receipts and render CPU evidence."""
from collections import Counter
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/f'{name}.png',dpi=130)
    plt.close(fig)


def collect():
    results={}
    traces={}
    for file in sorted(HERE.glob('cpu_*.json')):
        packet=json.loads(file.read_text())
        results.update(packet.get('trajectories',{}))
        traces.update(packet.get('traces',{}))
    payload=dict(trajectories=results,traces=traces)
    (HERE/'reward_diagnostics.json').write_text(json.dumps(payload))
    summary={}
    for case,rows in results.items():
        forms=rows[0]['reward']
        metrics={}
        for name in forms:
            values=np.array([r['reward'][name]['discounted'] for r in rows])
            paired=values-np.array([r['reward']['legacy']['discounted'] for r in rows])
            metrics[name]=dict(mean=float(values.mean()),median=float(np.median(values)),
                std=float(values.std()),paired_mean=float(paired.mean()),wins=int((paired>1e-8).sum()),
                tied=int((abs(paired)<=1e-8).sum()),losses=int((paired< -1e-8).sum()),
                penalized_mean={str(k):float(np.mean([r['reward'][name]['with_penalty'][str(k)] for r in rows]))
                                for k in (5,10,20)})
        summary[case]=dict(n=len(rows),ends=dict(Counter(r['end'] for r in rows)),
            successes=sum(r['goal'] for r in rows),grasps=sum(r['grasp'] for r in rows),
            ee_min=float(np.mean([r['ee_min'] for r in rows])),metrics=metrics)
    (HERE/'reward_summary.json').write_text(json.dumps(summary,indent=2))
    pairs={}
    for left,right in (('safe_approach','initial_stop'),('front_approach','side_approach'),
        ('front_approach','rear_approach'),('early_collision','initial_stop'),
        ('out_of_bounds','initial_stop'),('transport_success','grasp_then_stop'),
        ('transport_success','grasp_then_collision'),('transport_faster_witness','transport_slower_witness')):
        if left not in results or right not in results:
            continue
        reference={row['seed']:row for row in results[right]}
        compared={}
        for row in results[left]:
            if row['seed'] not in reference or (left=='transport_success' and not row['goal']):
                continue
            other=reference[row['seed']]
            compared[str(row['seed'])]={name:float(score['discounted']-other['reward'][name]['discounted'])
                                         for name,score in row['reward'].items()}
        pairs[f'{left}_minus_{right}']=compared
    (HERE/'paired_differences.json').write_text(json.dumps(pairs,indent=2))

    return summary,traces


def plots(summary,traces):
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    d=np.linspace(0,1.8,361)
    pre=.5*np.exp(-2*d*d)+.5*np.exp(-100*d*d)
    axes[0].plot(d,pre,label='Pre-grasp')
    axes[0].plot(d,np.exp(-2*d*d),label='Carry')
    axes[0].set(xlabel='Distance (m)',ylabel='Reward rate');axes[0].legend()
    xx,yy=np.meshgrid(np.linspace(-.08,.15,221),np.linspace(-.08,.08,161))
    longitudinal=np.maximum(.02-xx,0)+np.maximum(xx-.09,0)
    grid=np.exp(-(longitudinal/(.07/3))**2-(yy/.025)**2-(np.maximum(abs(yy)-.025,0)/(.07/3))**2)
    axes[1].contourf(xx,yy,grid,levels=16)
    axes[1].set(xlabel='Gripper x (m)',ylabel='Gripper y (m)',title='Grasp score')
    t=np.clip((.2-d)/.05,0,1)
    t=t*t*(3-2*t)
    axes[2].plot(d,pre*(1-t),label='Pre weight × rate')
    axes[2].plot(d,t*np.exp(-(np.maximum(d-.09,0)/(.07/3))**2),label='Grasp weight × rate')
    axes[2].set(xlim=(0,.3),xlabel='Front distance (m)');axes[2].legend(fontsize=8)
    save(fig,'reward_geometry')
    if summary:
        fig,ax=plt.subplots(figsize=(12,5))
        cases=list(summary)
        for i,mode in enumerate(('legacy','R19-1','R19-2','R19-3','R19-4')):
            ax.bar(np.arange(len(cases))+(i-2)*.17,[summary[k]['metrics'][mode]['mean'] for k in cases],
                   width=.16,label=mode)
        ax.set_xticks(np.arange(len(cases)),cases,rotation=54,ha='right')
        ax.set_ylabel('Discounted task return'); ax.legend()
        save(fig,'paired_rewards')
    transport=traces.get('transport_faster_witness',traces.get('transport_success'))
    if transport:
        rows=transport
        times=np.array([r['duration_s'] for r in rows])
        ee=np.asarray([r['ee_xyz'][:2] for r in rows])
        speed=np.linalg.norm(np.diff(ee,axis=0),axis=1)/np.diff(times)
        fig,ax=plt.subplots(figsize=(9,4))
        ax.plot(times,[r['base_speed'] for r in rows],label='Base m/s')
        ax.plot(times,[r['base_angular_velocity'] for r in rows],label='Base yaw rad/s')
        ax.plot(times[1:],speed,label='World EE m/s')
        ax.plot(times,[int(r['sensor_grasp']) for r in rows],label='Hold')
        ax.set_xlabel('Time (s)');ax.legend()
        save(fig,'grasp_velocity')
    p=HERE/'advantage_updates.json'
    if p.exists():
        fig,ax=plt.subplots()
        values=json.loads(p.read_text())
        for k,v in values.items():
            ax.plot([r['steps'] for r in v],[r['phase_means']['0']['reward'] for r in v],'.-',label=k+' reward')
            ax.plot([r['steps'] for r in v],[r['phase_means']['0']['cost'] for r in v],'--',label=k+' cost')
        ax.legend(fontsize=7);ax.set(xlabel='Transitions',ylabel='Mean phase-0 advantage')
        save(fig,'advantages')


def history():
    path=HERE.parent/'planar_grasp_research_history.ipynb'
    nb=json.loads(path.read_text())
    nb['cells']=[c for c in nb['cells'] if c.get('id') not in ('v19-study','v19-evidence')]
    text='\n\n'.join((HERE/name).read_text() for name in
          ('v19_design.md','phase_specification.md','validation_report.md'))
    pictures=[(p.stem,base64.b64encode(p.read_bytes()).decode()) for p in sorted(FIG.glob('*.png'))]
    code="from IPython.display import display, Image\nimport base64\nfor title,encoded in "+repr(pictures)+":\n    print(title)\n    display(Image(data=base64.b64decode(encoded)))\n"
    nb['cells'] += [dict(cell_type='markdown',id='v19-study',metadata={},source=text.splitlines(True)),
                    dict(cell_type='code',id='v19-evidence',metadata={},execution_count=None,source=code.splitlines(True),
                      outputs=[dict(output_type='display_data',metadata={},data={'image/png':a,'text/plain':[n]}) for n,a in pictures])]
    path.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    plots(*collect())
    if (HERE/'validation_report.md').exists():
        history()
