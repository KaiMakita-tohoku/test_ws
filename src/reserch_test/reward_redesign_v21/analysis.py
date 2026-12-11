import json
import time
import glob
from collections import Counter
from pathlib import Path
import numpy as np

from common import HERE, PREVIOUS, BASE, read, write


def gpu_root():
    return next(HERE.parent.glob('reward_redesign_v20_20*/comparison'))


def audit(out):
    root=gpu_root()
    output={}
    for folder in sorted(root.glob('V20-*')):
        evaluations={}
        for file in sorted(folder.glob('evaluation_*.json')):
            data=read(file)
            evaluations[file.stem.removeprefix('evaluation_')]={
                **{k:float(np.mean([r[k] for r in data])) for k in
                    ('ee_min','base_speed','stop_fraction','fallback','grasp','success','entry','ir')},
                'n':len(data),'reasons':dict(Counter(r['reason'] for r in data))}
        logs=[json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines()]
        events=[r for line in logs for r in line['events']]
        near={}
        for threshold in (.3,.15,.1):
            rows=[r for r in events if r['ee']<=threshold]
            nonterminal_cost=[r for r in rows if not r['cost']]
            near[str(threshold)]=dict(nonviolation_n=len(nonterminal_cost),
                nonviolation_normalized=float(np.mean([r['rollout_normalized'] for r in nonterminal_cost])) if nonterminal_cost else None,
                n=len(rows),normalized=float(np.mean([r['rollout_normalized'] for r in rows])) if rows else None,
                unsafe=sum(bool(r['cost']) for r in rows))
        output[folder.name]=dict(evaluations=evaluations,transitions=logs[-1]['steps'],
            grasping=sum(r['phase_means'].get('1',{}).get('count',0) for r in logs),
            near=near,checkpoints=sorted(p.name for p in folder.glob('*.zip')))
    write(out/'audit.json',output)
    return output


def validation(out):
    import torch
    from runtime import load
    from reward import environment, coefficients
    _,config,region,sensors,_=load()
    from single_pickplace.experiment_v20 import environment as v20
    from single_pickplace.terminal import time_settlement
    new=BASE|dict(time=.43,obstacle=0.,distance=3.,safety=15)
    errors=[]
    earned=[]
    for name,weights in [('baseline',BASE),('changed',new)]:
        models=[v20(config,region,sensors,4,'cpu',True,'angle'),
                environment(config,region,sensors,4,'cpu',weights)]
        compare=[]
        try:
            for env in models:
                env.reset()
                env._reset_indices(range(4),[20001,20002,20003,20004])
            for k in range(32):
                actions=np.zeros((4,5))
                actions[:,0]=[1.,-1.,.3,0.]
                actions[:,1]=[0.,.8,0.,0.]
                a,b=(env.step(actions) for env in models)
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(a[2],b[2])
                for j,(i0,i1) in enumerate(zip(a[3],b[3])):
                    assert i0['reason']==i1['reason']
                    expected=np.asarray(i1['v21_features'])@coefficients(weights)
                    compare.append([float(expected),float(b[1][j]),float(a[1][j])])
                    if name=='baseline':
                        for key,value in i0['reward_components'].items():
                            np.testing.assert_allclose(value,i1['reward_components'][key],atol=1e-9)
                    if i1['reason']!='running':
                        earned.append(dict(reason=i1['reason'],settlement=i1['reward_components']['remaining_time_settlement']))
                if np.all(b[2]):
                    break
        finally:
            for env in models:
                env.close()
        matrix=np.asarray(compare).reshape(-1,4,3)
        dif=matrix[:,:,0]-matrix[:,:,1]
        discount=.995**np.arange(len(matrix))
        err=float(np.abs(dif).max())
        np.testing.assert_allclose(dif,0.,atol=3e-6)
        if name=='baseline':
            np.testing.assert_array_equal(matrix[:,:,1],matrix[:,:,2])
        errors.append(dict(mode=name,steps=len(compare),max_step_error=err,
            max_discounted_error=float(np.abs(discount@dif).max()),max_undiscounted_error=float(np.abs(dif.sum(0)).max())))
    c=np.asarray(time_settlement(.02,.995,.5,100.))
    np.testing.assert_allclose(time_settlement(.043,.995,.5,100.),c*2.15,atol=1e-12)
    write(out/'reward_validation.json',dict(errors=errors,terminals=earned,tolerance=3e-6,
          time_settlement_linearity=True,physical_equivalence=True))


def report(database,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import optuna
    from optuna.importance import get_param_importances
    out.mkdir(parents=True,exist_ok=True)
    reports={}
    for summary in optuna.get_all_study_summaries(storage=database):
        study=optuna.load_study(study_name=summary.study_name,storage=database)
        trials=[t for t in study.trials if t.values is not None and t.state.name=='COMPLETE']
        if not trials:
            continue
        x=[t.number for t in trials]
        values=np.array([t.values for t in trials])
        fig,axes=plt.subplots(1,values.shape[1],figsize=(5*values.shape[1],3),squeeze=False)
        for i,ax in enumerate(axes[0]):
            ax.scatter(x,values[:,i],s=8)
            ax.set(xlabel='Trial',ylabel=('Physical score' if values.shape[1]==1 else
                    ('Ranking loss','Exploration return / 60','Hack loss')[i]))
        fig.tight_layout()
        fig.savefig(out/(study.study_name+'_history.png'))
        plt.close(fig)
        statistics=dict(states=dict(Counter(t.state.name for t in study.trials)),importance={})
        if len(trials)>=12:
            for i in range(values.shape[1]):
                try:
                    statistics['importance'][str(i)]=get_param_importances(study,target=lambda t:t.values[i])
                except (ValueError,RuntimeError) as exc:
                    statistics['importance'][str(i)]={'unavailable':str(exc)}
        if values.shape[1]>1:
            fig,ax=plt.subplots()
            plotted=ax.scatter(values[:,0],values[:,1],c=[t.user_attrs['hack_max'] for t in trials],s=10)
            front=[t for t in study.best_trials if t.user_attrs.get('hack_max',1.)<=1e-10]
            if front:
                ax.scatter([t.values[0] for t in front],[t.values[1] for t in front],marker='x',label='Feasible Pareto')
                ax.legend()
            fig.colorbar(plotted,label='Constraint violation')
            ax.set(xlabel='Ranking loss',ylabel='Exploration return / 60')
            fig.savefig(out/(study.study_name+'_pareto.png'))
            plt.close(fig)
        if values.shape[1]>1:
            distance=[t.params['distance'] for t in trials]
            safety=[t.params['safety'] for t in trials]
            fig,axes=plt.subplots(1,2,figsize=(9,3.5))
            for ax,metric,label in zip(axes,(values[:,1],values[:,0]),('Exploration return','Ranking loss')):
                dots=ax.scatter(distance,safety,c=metric,s=12)
                ax.set(xscale='log',xlabel='Distance weight',ylabel='Safety cost')
                fig.colorbar(dots,ax=ax,label=label)
            fig.tight_layout()
            fig.savefig(out/(study.study_name+'_interactions.png'))
            plt.close(fig)
        else:
            measured=[t for t in trials if 'evaluation' in t.user_attrs]
            if measured:
                metrics=[t.user_attrs['evaluation'] for t in measured]
                front=[i for i,a in enumerate(metrics) if not any(
                    b['collision']<=a['collision'] and b['score']>=a['score']
                    and (b['collision']<a['collision'] or b['score']>a['score']) for b in metrics)]
                statistics['physical_pareto']=[measured[i].number for i in front]
                fig,axes=plt.subplots(1,3,figsize=(12,3.5))
                axes[0].scatter([m['collision'] for m in metrics],[m['score'] for m in metrics])
                axes[0].set(xlabel='Safety violation fraction',ylabel='Physical score')
                axes[1].scatter([t.params['distance'] for t in measured],[m['stop'] for m in metrics])
                axes[1].set(xscale='log',xlabel='Distance weight',ylabel='Stopped fraction')
                axes[2].scatter([t.params['safety'] for t in measured],[m['ee_min'] for m in metrics])
                axes[2].set(xscale='log',xlabel='Safety cost',ylabel='Min EE distance (m)')
                fig.tight_layout()
                fig.savefig(out/(study.study_name+'_physical.png'))
                plt.close(fig)
        reports[study.study_name]=statistics
    write(out/'importance.json',reports)
