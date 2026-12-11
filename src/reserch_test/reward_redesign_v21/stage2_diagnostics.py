"""45 s fixed trajectory diagnostics before Stage 2."""
from collections import Counter
import gzip
import hashlib
import json

import numpy as np

from common import CONFIG, PREVIOUS, GAMMA, read, write
from reward import coefficients, features


def returns(rows, weights):
    matrix=np.asarray([features(row) for row in rows])
    return float((GAMMA**np.arange(len(rows)))@(matrix@coefficients(weights)))


def summary(values):
    return dict(mean=float(np.mean(values)),p10=float(np.quantile(values,.10)),n=len(values))


def near_occupancy(rows):
    time=aligned=dense=0.
    for r in rows:
        x,y=r['grasp_relative_xy']
        dt=r['step_elapsed']
        if r['ee_distance_m']<=.20 and r['task_phase']<2:
            time+=dt
            aligned+=dt*(x>0 and abs(y)<=x/np.sqrt(3))
            dense+=r['broad_integral'][1]/.3
    return dict(pregrasp_near_s=time,front_near_s=aligned,unweighted_direction=dense)


def assess(directory):
    queue=read(CONFIG/'stage2_initial.json')
    study={}
    for name,file,keys in (
        ('matched_prefix','branches.json',('stop','entry','collision')),
        ('witness','witness.json',('entry_no_grasp','hold_stop','fast_success','slow_success'))):
        data=read(PREVIOUS/file)
        if name=='matched_prefix':
            if len(set(data['hashes'].values()))!=1:
                raise ValueError('The saved branch states disagree')
            data=data['branch']
        study[name]={k:dict(elapsed=data[k]['rows'][-1]['duration_s'],
            first_elapsed=data[k]['rows'][0]['duration_s'],reason=data[k]['rows'][-1]['reason'],
            **near_occupancy(data[k]['rows']),
            scores={item['label']:returns(data[k]['rows'],item['weights']) for item in queue}) for k in keys}
    # Compare branch-relative returns only against the matching branch origin.
    risks={}
    for item in queue:
        k=item['label']
        match=study['matched_prefix']
        witness=study['witness']
        risks[k]=dict(
            matched_stop_over_success=match['stop']['scores'][k]>=match['entry']['scores'][k],
            matched_collision_over_stop=match['collision']['scores'][k]>=match['stop']['scores'][k],
            ungrasped_hold_over_success=witness['entry_no_grasp']['scores'][k]>=witness['fast_success']['scores'][k],
            grasped_hold_over_success=witness['hold_stop']['scores'][k]>=witness['fast_success']['scores'][k])
    study['risks']=risks
    write(directory/'near_dwell.json',study)
    files={'stop':'collection_initial_stop.json.gz',
           'initial':'collection_initial_stochastic.json.gz',
           'final':'collection_V20-D_final_stochastic.json.gz'}
    if not all((directory/path).exists() for path in files.values()):
        return None
    traces={}
    for name,file in files.items():
        with gzip.open(directory/file,'rt') as stream:
            data=json.load(stream)
        traces[name]={episode['seed']:(episode,rows)
                      for episode,rows in zip(data['episodes'],data['histories'],strict=True)}
    seeds=sorted(traces['stop'])
    if any(set(series)!=set(seeds) for series in traces.values()):
        raise ValueError('45 s diagnostics require paired seeds')
    if any(max(abs(float(r['base_speed'])) for r in traces['stop'][seed][1])>1e-5 for seed in seeds):
        raise ValueError('Expected a physically stopped base; check the normalized forward command')
    values={}
    for name,series in traces.items():
        episodes=[series[seed][0] for seed in seeds]
        if any(series[seed][1][-1]['truncated'] or series[seed][1][-1]['reason']=='running' for seed in seeds):
            raise ValueError('Censored paths cannot enter the 45 s comparison')
        unsafe=np.array([any(r['cost'] for r in series[seed][1]) for seed in seeds])
        numbers={}
        for item in queue:
            weights=item['weights']
            actual=[returns(series[seed][1],weights) for seed in seeds]
            stopped=[returns(traces['stop'][seed][1],weights) for seed in seeds]
            numbers[item['label']]=dict(returns=summary(actual),delta_vs_stop=summary(np.subtract(actual,stopped)),
                by_seed=[dict(seed=seed,value=value,delta=value-stop,unsafe=bool(bad),reason=ep['reason'])
                         for seed,value,stop,bad,ep in zip(seeds,actual,stopped,unsafe,episodes,strict=True)])
        values[name]=dict(safety_rate=float(unsafe.mean()),reasons=dict(Counter(ep['reason'] for ep in episodes)),
                           elapsed=summary([ep['elapsed'] for ep in episodes]),weights=numbers)
    write(directory/'exploration_45s.json',values)
    return values


def short_horizon_correction(directory):
    """Re-score the archived Stage 1 exploration against the corrected stop prefix."""
    from dataset import split
    stop_file=directory/'collection_initial_stop.json.gz'
    with gzip.open(stop_file,'rt') as stream:
        stop=json.load(stream)
    stopped={ep['seed']:rows[:50] for ep,rows in zip(stop['episodes'],stop['histories'],strict=True)}
    queue=read(CONFIG/'stage2_initial.json')
    from common import HERE
    original=HERE/'runs'/'datasets'
    figures={}
    for actor,source in (('initial','collection_initial_stochastic.json.gz'),
                         ('final','collection_V20-D_final_stochastic.json.gz')):
        with gzip.open(original/source,'rt') as stream:
            trial=json.load(stream)
        with gzip.open(original/source.replace('_stochastic','_stop'),'rt') as stream:
            legacy=json.load(stream)
        legacy_stop={ep['seed']:rows for ep,rows in zip(legacy['episodes'],legacy['histories'],strict=True)}
        trial_rows={ep['seed']:rows for ep,rows in zip(trial['episodes'],trial['histories'],strict=True)
                    if split(ep['seed']) in ('optimization','validation')}
        figures[actor]={}
        for item in queue:
            weights=item['weights']
            output={}
            for split_name in ('optimization','validation'):
                seeds=[seed for seed in trial_rows if split(seed)==split_name]
                actual=np.array([returns(trial_rows[seed],weights) for seed in seeds])
                corrected=np.array([returns(stopped[seed],weights) for seed in seeds])
                old=np.array([returns(legacy_stop[seed],weights) for seed in seeds])
                output[split_name]=dict(corrected=summary(actual-corrected),legacy=summary(actual-old))
            figures[actor][item['label']]=output
    write(directory/'stage1_short_horizon_correction.json',figures)
    return figures


def verify_resets(directory,checkpoint):
    import torch
    from stable_baselines3 import PPO
    from common import BASE
    from reward import environment
    from runtime import load
    _,config,region,sensors,_=load()
    seeds=list(range(21000,21020))
    signatures={}
    for name in ('stop','initial','final'):
        # The saved policy load precedes environment construction in collect().
        if name=='final':
            PPO.load(checkpoint,device='cpu')
        env=environment(config,region,sensors,len(seeds),'cpu',BASE)
        try:
            env.reset()
            env._reset_indices(list(range(len(seeds))),seeds)
            obs=env.observation().cpu().numpy()
            values=[env.pose.cpu().numpy(),env.u.cpu().numpy(),obs]
            signatures[name]=[hashlib.sha256(b''.join(np.ascontiguousarray(v[lane]).tobytes()
                                    for v in values)).hexdigest() for lane in range(len(seeds))]
        finally:
            env.close()
    assert signatures['stop']==signatures['initial']==signatures['final']
    write(directory/'paired_resets.json',dict(seeds=seeds,fields=['base_pose','independent_arm_q','observation'],
                                             hashes=signatures,match=True))


def display_values(data):
    return {name:dict(safety_rate=group['safety_rate'],reasons=group['reasons'],
        by_weight={k:w['delta_vs_stop'] for k,w in group['weights'].items()})
        for name,group in data.items()}


def collect_45s(directory,checkpoint):
    from dataset import collect
    verify_resets(directory,checkpoint)
    collect(directory,steps=450,kinds=('stop','stochastic'))
    collect(directory,checkpoint,steps=450,kinds=('stochastic',))
    return assess(directory)
