"""Generate figures and append v18 evidence to the research notebook."""
import base64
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


def read(name):
    return json.loads((HERE/f'{name}.json').read_text())


def plot(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/f'{name}.png',dpi=130)
    plt.close(fig)


def draw():
    archive=read('v17_gpu_analysis')
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for name,v in archive.items():
        for ax,label,key in zip(axes,('EE closest (m)','Base speed (m/s)','Fallback'),
                                ('ee_min','speed','fallback')):
            ax.plot((32768,65536),[v['evaluation'][str(t)][key] for t in (32768,65536)],'.-',label=name)
            ax.set_title(label)
    axes[-1].legend()
    plot(fig,'v17_gpu')
    event=read('v17_grasp_event')
    fig,axes=plt.subplots(1,3,figsize=(11,3))
    rows=event['window']['rows']
    for label,key in (('base','exploration_state'),('EE','ee_xyz'),('object','object_sensor_xy')):
        xy=np.array([r['info'][key][:2] for r in rows])
        axes[0].plot(*xy.T,'.-',label=label)
    axes[0].legend();axes[0].axis('equal')
    t=[r['info']['duration_s'] for r in rows]
    axes[1].plot(t,[r['reward'] for r in rows],label='Task reward')
    axes[1].plot(t,[r['cost'] for r in rows],label='Cost')
    axes[1].legend()
    rr=event['rare_replay']
    for key in ('reward_td','reward_q','log_probability'):
        axes[2].plot([r['uses'] for r in rr],[r[key] for r in rr],label=key)
    axes[2].set_xlabel('Replay draw');axes[2].legend(fontsize=8)
    plot(fig,'v17_grasp_reuse')
    results=read('velocity_tracking_validation')
    old=results['modes']['qp']['profiles']
    new=results['modes']['jerk']['profiles']
    def average(rows,key):
        return float(np.mean([row[key] for row in rows if row[key] is not None]))
    decision=dict(recommend_gpu=['V18-B'],defer=['V18-C','V18-D'],
        mean_planar_rmse={name:average(rows,'planar_rmse') for name,rows in (('old',old),('jerk',new))},
        mean_fallback={name:average(rows,'fallback') for name,rows in (('old',old),('jerk',new))},
        reversal_worse=new[7]['planar_rmse']>old[7]['planar_rmse'],
        random_direction_worse=new[9]['mean_cosine']<old[9]['mean_cosine'],
        protocol='comparison of paired normal-A trials, all profiles')
    (HERE/'controller_decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for ax,index in zip(axes.flat,(0,5,6,7)):
        select=2 if index==7 else 1
        cmd=np.array([r['request'][select-1] for r in results['modes']['qp']['rows'][index]])
        ax.plot(np.arange(len(cmd))*.1,cmd,'--',color='black',label='Command')
        for mode,v in results['modes'].items():
            a=v['rows'][index]
            ax.plot(np.arange(len(a))*.1,[r['actual'][select-1] for r in a],label=mode)
        ax.set(title=results['profiles'][index],xlabel='Time (s)',ylabel='EE speed (m/s)')
    axes[0,0].legend(fontsize=7)
    plot(fig,'tracking')
    fig,axes=plt.subplots(2,1,figsize=(12,6))
    x=np.arange(len(results['profiles']))
    for offset,(name,v) in enumerate(results['modes'].items()):
        for ax,key,title in zip(axes,('planar_rmse','fallback'),('Planar RMSE (m/s)','Fallback fraction')):
            ax.bar(x+(offset-1)*.25,[r[key] for r in v['profiles']],width=.23,label=name)
            ax.set(ylabel=title,xticks=x,xticklabels=results['profiles'])
            ax.tick_params(axis='x',rotation=25)
    axes[1].legend()
    plot(fig,'tracking_errors')
    fig,ax=plt.subplots()
    detail=results['modes']['qp']['witnessed_certificate_rejections']
    ax.barh(list(detail),list(detail.values()))
    ax.set_xlabel('Rejected certification attempts (multi-label)')
    plot(fig,'legacy_rejections')
    figs,axes=plt.subplots(1,2,figsize=(9,3))
    for mode,data in read('action_sensitivity_validation').items():
        h=(1,2,4,5,10)
        values=[np.median([s[str(n)]['singular'] for s in data if str(n) in s],axis=0) for n in h]
        axes[0].plot(h,[v[0] for v in values],'.-',label=mode)
        axes[1].plot(h,[v[-1] for v in values],'.-',label=mode)
    for ax,title in zip(axes,('Largest singular value','Smallest singular value')):
        ax.set(title=title,xlabel='Control periods');ax.legend()
    plot(figs,'action_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    bench=read('controller_benchmark')
    axes[0].bar(list(bench),[d['transitions_per_s'] for d in bench.values()])
    axes[0].set_ylabel('CPU transitions/s (64 lanes)')
    axes[1].bar(list(bench),[d['arm_plan_s']['p95']*1000 for d in bench.values()])
    axes[1].set_ylabel('Arm planning p95 (ms)')
    plot(fig,'controller_benchmark')
    fig,ax=plt.subplots(figsize=(10,3))
    ax.axis('off')
    for row,labels in enumerate((('Actor','Constrained velocity IK','Ramp + certified brake','Retain certified plan'),
                                 ('Actor','Constrained velocity IK','One-period C2 + certified brake','Retain safe stop'))):
        y=.7-row*.45
        for x,label in zip((.06,.32,.61,.89),labels):
            ax.text(x,y,label,ha='center',va='center',bbox=dict(boxstyle='round',fc='#e6effc'))
        for l,r in ((.11,.19),(.44,.48),(.75,.78)):
            ax.annotate('',(r,y),(l,y),arrowprops={'arrowstyle':'->'})
    plot(fig,'controller_structure')

    limit=read('feasibility_validation')['data']['0']['boundary_path']
    fig,axes=plt.subplots(2,2,figsize=(9,5))
    for ax,key,unit in zip(axes.flat,('q','qd','qdd','audit'),('rad','rad/s','rad/s²','rad/s³')):
        if key=='audit':
            ax.plot([x[key].get('peak_independent_jerk') for x in limit],'.-')
            ax.plot([x[key]['jerk_limit'] for x in limit],'--',label='Limit')
            ax.legend()
        else:
            ax.plot([x[key][0] for x in limit],'.-')
        ax.set(xlabel='Control interval',ylabel=unit,title='Near angle limit')
    plot(fig,'boundary_and_jerk')



def exploration():
    rows=[r for path in sorted(HERE.glob('explore_*.json')) for r in json.loads(path.read_text())]
    (HERE/'exploration_validation.json').write_text(json.dumps(rows))
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    prefixes=[r for r in rows if r['horizon_s'] is not None]
    for mode in sorted({r['controller'] for r in prefixes}):
        tests=[r for r in prefixes if r['controller']==mode]
        speeds=[e['full']['ee_speed'] for r in tests for e in r['episodes']]
        axes[0].hist(speeds,bins=15,alpha=.5,label=mode)
        for row in tests:
            if row['exploration']=='gaussian':
                xy=np.array([r['ee_world'][:2] for r in row['trace']])
                axes[1].plot(*xy.T,label=f"{mode}/{row['trial']}")
    axes[0].set(xlabel='Mean local EE speed (m/s)',ylabel='Episodes')
    axes[1].axis('equal')
    for ax in axes:
        ax.legend()
    plot(fig,'exploration')


def append_history():
    path=ROOT/'planar_grasp_research_history.ipynb'
    book=json.loads(path.read_text())
    markdown='\n\n'.join((HERE/file).read_text() for file in (
        'v17_gpu_analysis.md','v17_grasp_event_analysis.md','v18_design.md','velocity_controller_design.md',
        'constrained_kinematics_design.md','feasibility_and_safety_design.md','markov_state_analysis.md',
        'action_sensitivity_analysis.md','velocity_tracking_analysis.md',
        'exploration_analysis.md','validation_report.md'))
    # The persisted charts supply the visual content without local paths.
    markdown='\n'.join(line for line in markdown.splitlines() if not line.startswith('!['))
    pictures=[(f.stem,base64.b64encode(f.read_bytes()).decode()) for f in sorted(FIG.glob('*.png'))]
    sources='from IPython.display import Image,display\nimport base64\nfor title, encoded in '+repr(pictures)+':\n    print(title)\n    display(Image(data=base64.b64decode(encoded)))\n'
    book['cells']=[cell for cell in book['cells'] if cell.get('id') not in ('v18-summary','v18-figures')]
    book['cells'] += [dict(cell_type='markdown',id='v18-summary',metadata={},source=markdown.splitlines(True)),
        dict(cell_type='code',id='v18-figures',metadata={},execution_count=None,source=sources.splitlines(True),
             outputs=[dict(output_type='display_data',metadata={},data={'image/png':a,'text/plain':[n]}) for n,a in pictures])]
    path.write_text(json.dumps(book,ensure_ascii=False))


if __name__=='__main__':
    draw()
    exploration()
    append_history()
