"""Plot the measured quantities together with their source tables."""
import json
from pathlib import Path
import numpy as np
from runner23 import CONDITIONS, read, write


def training_figures(root):
    import matplotlib.pyplot as plt
    folder=root/'figures'
    folder.mkdir(exist_ok=True)
    data={}
    for suite in ('cpu','gpu','extended'):
        for condition in CONDITIONS:
            run=root/suite/condition
            summary=run/'rollouts.jsonl'
            if not summary.exists():
                continue
            rows=[json.loads(s) for s in summary.read_text().splitlines()]
            evals={int(f.stem.split('_')[-1]):read(f) for f in run.glob('evaluation_*.json')}
            data[f'{suite}/{condition}']=dict(rollouts=rows,evaluations=evals)
    write(folder/'training_data.json',data)
    if data:
        fig,axes=plt.subplots(2,3,figsize=(14,7))
        keys=('success','valid_moving_grasp','ee_min','mean_base_speed','stop_fraction','unsafe')
        units=('rate','rate','m','m/s','fraction','rate')
        for label,values in data.items():
            series=[(step,rows['deterministic']) for step,rows in sorted(values['evaluations'].items()) if rows.get('deterministic')]
            for ax,k,unit in zip(axes.flat,keys,units):
                if series:
                    ax.plot([step for step,_ in series],[np.mean([x[k] for x in rows]) for _,rows in series],
                            marker='o',label=f'{label} ({len(series[-1][1])} seeds)')
                ax.set(xlabel='Transitions',ylabel=unit,title=k)
        axes[0,0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder/'evaluation.png')
        plt.close(fig)

        labels=('Approach','Grasp','Transport','Safety/Time')
        for measure in ('rmse','ev'):
            fig,axes=plt.subplots(2,2,figsize=(10,7))
            for label,values in data.items():
                rows=values['rollouts']
                for idx,ax in enumerate(axes.flat):
                    for stage,style in [('critic_before','--'),('critic_after','-')]:
                        pts=[(r['steps'],r['ppo'][stage][measure][idx]) for r in rows if stage in r['ppo']]
                        if pts:
                            ax.plot(*zip(*pts),style,marker='.',label=f'{label} {stage}')
                    ax.set(xlabel='Transitions (4096/rollout)',ylabel=measure,title=labels[idx])
            axes[0,0].legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(folder/f'critic_{measure}.png')
            plt.close(fig)

        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for label,value in data.items():
            for key,ax in zip(('mean_forward','forward_std','forward_saturation','stopped_fraction'),axes.flat):
                ax.plot([r['steps'] for r in value['rollouts']],[r[key] for r in value['rollouts']],marker='.',label=label)
                ax.set(xlabel='Transitions',title=key)
        axes[0,0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder/'stopping.png')
        plt.close(fig)

    importances={}
    for name in 'KNG':
        source=root/'optuna'/f'{name}_trials.json'
        if not source.exists():
            continue
        spec=read(source)
        good=[t for t in spec['trials'] if t['state']=='COMPLETE']
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        front={t['number'] for t in good if t['number'] in spec['pareto']}
        for t in good:
            axes[0].scatter(*t['values'],c='tab:red' if t['number'] in front else 'tab:blue',s=14)
        axes[0].set(xlabel='Objective 1',ylabel='Objective 2',title=f'{name} Pareto ({len(good)} trials)')
        axes[1].plot([t['number'] for t in good],[t['values'][0] for t in good],'.-')
        axes[1].set(xlabel='Trial',ylabel='Objective 1')
        fig.tight_layout()
        fig.savefig(folder/f'optuna_{name}.png')
        plt.close(fig)

        import optuna
        import warnings
        store=root/'optuna'/'studies.sqlite3'
        study=optuna.load_study(study_name=name,storage=f'sqlite:///{store.resolve()}')
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always')
            scores=optuna.importance.get_param_importances(study,
                evaluator=optuna.importance.PedAnovaImportanceEvaluator(),
                target=(lambda t:t.values[0]) if name=='K' else (lambda t:-t.values[0]))
        importances[name]=dict(objective='validation mean RMSE' if name=='K' else 'fixed actor near log-prob change',
                               trials=len(good),scores=scores,warnings=[str(x.message) for x in notices])
        fig,ax=plt.subplots(figsize=(8,4))
        ax.barh(list(scores),list(scores.values()))
        ax.set(xlabel='PED-ANOVA importance',title=f'Study {name}, objective 1, n={len(good)} completed trials')
        fig.tight_layout()
        fig.savefig(folder/f'importance_{name}.png')
        plt.close(fig)
    write(folder/'importance.json',importances)
