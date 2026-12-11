"""Re-score fixed trajectories with physical stop controls in a separate Study."""
from pathlib import Path
from collections import Counter
import gzip
import json

import numpy as np
from scipy.optimize import linprog
import optuna

from common import BASE, CONFIG, GAMMA, HERE, PREVIOUS, digest, read, write
from dataset import split
from offline import propose
from reward import GROUPS, coefficients, features

NAME='v21_stage1_physical_stop'


def histories(path):
    with gzip.open(path,'rt') as file:
        data=json.load(file)
    return {e['seed']:r for e,r in zip(data['episodes'],data['histories'],strict=True)}


def discounted(rows, transform=features):
    matrix=np.array([transform(row) for row in rows])
    return (GAMMA**np.arange(len(rows)))@matrix


def individual(row):
    legacy=row['legacy']
    return [*row['broad_integral'],-30.*row['cost'],legacy['obstacle_entry'],
            legacy['time'],legacy['remaining_time_settlement'],legacy['ir_first'],
            legacy['grasp'],legacy['carry_dense'],legacy['goal'],
            features(row)[-1]]


COMPONENTS=('distance','direction','entry','safety','obstacle','time','settlement',
            'ir','grasp','carry','goal','fixed')


def collect_evidence(root):
    paths=root/'stage2_diagnostics'
    stops=histories(paths/'collection_initial_stop.json.gz')
    if any(len(rows)!=450 or rows[-1]['reason']!='timeout' or
           any(abs(r['base_speed'])>1e-5 or abs(r['base_angular_velocity'])>1e-5 for r in rows)
           for rows in stops.values()):
        raise ValueError('Expected stopped bases throughout 45 s')
    groups={}
    contributions={}
    manifests=[paths/'collection_initial_stop.json.gz']
    for horizon in (5,45):
        parent=root/'datasets' if horizon==5 else paths
        for actor,file in [('initial','collection_initial_stochastic.json.gz'),
                           ('final','collection_V20-D_final_stochastic.json.gz')]:
            manifest=parent/file
            actual=histories(manifest)
            manifests.append(manifest)
            assert set(actual)==set(stops)
            key=f'{actor}_{horizon}s'
            groups[key]={}
            contributions[key]={}
            for tag in ('optimization','validation','test','all'):
                seeds=[s for s in sorted(actual) if tag=='all' or split(s)==tag]
                pairs=[(actual[s],stops[s][:horizon*10]) for s in seeds]
                groups[key][tag]=np.array([discounted(a)-discounted(b) for a,b in pairs])
                part=np.array([discounted(a,individual)-discounted(b,individual) for a,b in pairs])
                contributions[key][tag]=dict(n=len(seeds),seeds=seeds,
                    mean=dict(zip(COMPONENTS,part.mean(axis=0).tolist())),
                    by_seed={str(seed):dict(zip(COMPONENTS,row.tolist())) for seed,row in zip(seeds,part)},
                    terminal_reasons=dict(Counter(actual[s][-1]['reason'] for s in seeds)))
    pstop=PREVIOUS/'physical_initial_stop.json.gz'
    approach=PREVIOUS/'physical_safe_approach.json.gz'
    manifests.extend([pstop,approach])
    historical=histories(pstop)
    if any(any(abs(r['base_speed'])>1e-5 or abs(r['base_angular_velocity'])>1e-5 for r in rows)
           for rows in historical.values()):
        raise ValueError('Historic safe-approach control is moving')
    safe={s:rows for s,rows in histories(approach).items() if not any(r['cost'] for r in rows)
          and min(r['ee_distance_m'] for r in rows)<min(r['ee_distance_m'] for r in historical[s])}
    branch=PREVIOUS/'branches.json'
    manifests.append(branch)
    data=read(branch)
    assert len(set(data['hashes'].values()))==1
    b={k:v['rows'] for k,v in data['branch'].items()}
    hit=next(i+1 for i,r in enumerate(b['entry']) if r['current_entry'])
    ranks={tag:{
        'safe_approach_minus_stop':np.array([discounted(r)-discounted(historical[s]) for s,r in safe.items()
                                             if tag=='all' or split(s)==tag]),
        'entry_minus_near_stop_matched_prefix':np.array([discounted(b['entry'][:hit])-discounted(b['stop'][:hit])]),
        'transport_minus_near_stop':np.array([discounted(b['entry'])-discounted(b['stop'])]),
        'near_stop_minus_grasp_collision':np.array([discounted(b['stop'])-discounted(b['collision'])])
    } for tag in ('optimization','all')}
    if not all(x.size for x in ranks['optimization'].values()):
        raise ValueError('Missing rank evidence')
    write(paths/'corrected_component_deltas.json',contributions)
    return groups,ranks,{str(p.relative_to(HERE.parent)):digest(p) for p in manifests}


def diagnostics(groups,ranks,w,tag):
    vector=coefficients(w)
    def stats(rows):
        result=rows@vector
        return dict(n=len(result),mean=float(result.mean()),p10=float(np.quantile(result,.1)),
                    minimum=float(result.min()))
    explored={k:stats(v[tag]) for k,v in groups.items()}
    ranking={k:stats(v) for k,v in ranks[tag].items()}
    return dict(exploration=explored,ranking=ranking,
                dense_upper=.1*(1-GAMMA**450)/(1-GAMMA)*sum(w[k] for k in ('distance','direction','entry')))


def linear(groups,ranks,space,tag,cap=None,include_ranking=True):
    # Maximize common slack. Only linear necessary conditions enter this certificate.
    rows=[v[tag].mean(axis=0) for v in groups.values()]
    if include_ranking:
        rows.extend(row for subset in ranks[tag].values() for row in subset)
    A=np.column_stack((-np.asarray(rows),np.ones(len(rows))))
    B=np.zeros(len(rows))
    if cap is not None:
        dense=[float(k in ('distance','direction','entry')) for k in GROUPS]+[0.,0.]
        A=np.vstack((A,dense))
        B=np.append(B,cap/(.1*(1-GAMMA**450)/(1-GAMMA)))
    bounds=[space[k][:2] if k in space else (BASE[k],BASE[k]) for k in GROUPS]+[(1.,1.),(None,None)]
    result=linprog([0.]*(len(bounds)-1)+[-1.],A_ub=A,b_ub=B,bounds=bounds,method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    weights=dict(zip(GROUPS,map(float,result.x[:-2])))
    return dict(max_joint_slack=float(result.x[-1]),feasible_necessary=bool(result.x[-1]>=-1e-8),
                weights=weights,**diagnostics(groups,ranks,weights,tag))


def absolute_returns(root,result):
    """Report absolute exploration P10 alongside paired-difference P10."""
    values={}
    for t in ('5','45'):
        folder=root/('datasets' if t=='5' else 'stage2_diagnostics')
        for actor,file in [('initial','collection_initial_stochastic.json.gz'),
                           ('final','collection_V20-D_final_stochastic.json.gz')]:
            values[f'{actor}_{t}s']=np.stack([discounted(rows) for rows in histories(folder/file).values()])
    references=read(CONFIG/'stage2_initial.json')
    options=[(r['label'],r['weights']) for r in references]
    options.extend((f"corrected_trial_{r['trial']}",r['weights']) for r in result['frontier'])
    output={}
    def stats(array):
        return dict(n=len(array),mean=float(array.mean()),p10=float(np.quantile(array,.1)))
    for label,weights in options:
        w=coefficients(weights)
        scores={k:v@w for k,v in values.items()}
        output[label]={k:stats(v) for k,v in scores.items()}
        for t in ('5','45'):
            output[label][f'combined_{t}s']=stats(np.r_[scores[f'initial_{t}s'],scores[f'final_{t}s']])
    write(root/'stage2_diagnostics'/'corrected_absolute_returns.json',output)
    return output


def run_corrected(root,trials=160):
    groups,ranks,manifest=collect_evidence(root)
    space=read(CONFIG/'search_space_weights.json')
    out=root/'stage2_diagnostics'
    bounds={}
    for tag in ('optimization','all'):
        bounds[tag]={k:linear(groups,ranks,space,tag,cap,ranking)
                     for k,cap,ranking in [('means_only',None,False),('means_and_ranking',None,True),
                                           ('with_dense_cap_60',60.,True)]}
        for label,keys in [('pooled_5_and_45s',list(groups)),
                           ('pooled_45s',[k for k in groups if k.endswith('45s')])]:
            merged={label:{tag:np.vstack([groups[k][tag] for k in keys])}}
            for require_ranking in (False,True):
                suffix='with_ranking' if require_ranking else 'mean_only'
                bounds[tag][label+'_'+suffix]=linear(merged,ranks,space,tag,include_ranking=require_ranking)
    # A negative bound proves no solution even before imposing the P10 condition.
    write(out/'corrected_linear_program.json',bounds)
    db=f'sqlite:///{out/"corrected_stage1.sqlite3"}'
    sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=20,
                        constraints_func=lambda t:(t.user_attrs['ranking_violation'],))
    study=optuna.create_study(storage=db,study_name=NAME,load_if_exists=True,
                              directions=['minimize','maximize','maximize'],sampler=sampler)
    signature=dict(files=manifest,space=space,version=1)
    if study.user_attrs.get('signature',signature)!=signature:
        raise ValueError('Evidence changed; choose a new Study')
    study.set_user_attr('signature',signature)
    for r in read(CONFIG/'stage2_initial.json'):
        study.enqueue_trial({k:r['weights'][k] for k in space},user_attrs={'reference':r['label']},
                            skip_if_exists=True)
    def objective(trial):
        w=propose(trial,space)
        d=diagnostics(groups,ranks,w,'optimization')
        margins=np.concatenate([v@coefficients(w) for v in ranks['optimization'].values()])
        violation=max(0.,-float(margins.min()))
        trial.set_user_attr('ranking_violation',violation)
        return (float(np.maximum(0.,1.2-margins).mean())/60,
                min(v['mean'] for v in d['exploration'].values()),
                min(v['p10'] for v in d['exploration'].values()))
    n=sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    study.optimize(objective,n_trials=max(0,trials-n))
    completed=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    front=study.best_trials
    def evidence(t):
        w=BASE|t.params
        return dict(trial=t.number,weights=w,objectives=t.values,ranking_violation=t.user_attrs['ranking_violation'],
                    optimization=diagnostics(groups,ranks,w,'optimization'),
                    all_data=diagnostics(groups,ranks,w,'all'))
    result=dict(study=NAME,completed=len(completed),
        all_conditions=sum(t.user_attrs['ranking_violation']<1e-8 and min(t.values[1:])>=0 for t in completed),
        frontier=[evidence(t) for t in front],
        reference={r['label']:diagnostics(groups,ranks,r['weights'],'all') for r in read(CONFIG/'stage2_initial.json')},
        data_manifest=manifest)
    write(out/'corrected_stage1_summary.json',result)
    absolute_returns(root,result)
    return result
