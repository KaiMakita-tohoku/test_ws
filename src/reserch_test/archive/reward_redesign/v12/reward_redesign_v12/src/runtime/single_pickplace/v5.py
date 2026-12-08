"""Fine pickup resets, monotone mastery and scheduled evaluation."""
from dataclasses import dataclass, field, asdict, replace
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .env import DEFAULT_PHASES
from .pickup_curriculum import PickupEnv, PickupDiagnostics, evaluation_for, validate_bank
from .state import dump
from .training import train, summarize, rng_snapshot, rng_restore, model_hash
from .adaptive import corrected_probabilities, load_checkpoint
from .experiment_logs import append_jsonl


BINS=('1','2','3-4','5-8','9-16','17-32','33+')
NORMAL='A3'


def step_bin(steps):
    if steps<1:
        raise ValueError('Positive remaining control step count required')
    return BINS[sum(steps>edge for edge in (1,2,4,8,16,32))]


@dataclass
class Settings:
    minimum_rollouts: int=8
    consecutive: int=2
    target_interval: int=4
    mastered_interval: int=8
    normal_interval: int=8
    full_interval: int=16
    promotion: float=.8
    retention: float=.5
    retention_checks: int=2
    allocation: str='lanes'
    rehearsal_lanes: int=8
    target_lanes: int=40
    preview_lanes: int=8
    normal_lanes: int=8

    def __post_init__(self):
        counts=(self.minimum_rollouts,self.consecutive,self.target_interval,self.mastered_interval,
                self.normal_interval,self.full_interval,self.retention_checks)
        if any(type(x) is not int or x<1 for x in counts):
            raise ValueError('Evaluation intervals and streaks must be positive integers')
        lanes=(self.rehearsal_lanes,self.target_lanes,self.preview_lanes,self.normal_lanes)
        if any(type(x) is not int or x<0 for x in lanes) or sum(lanes)!=64 or not self.target_lanes or not self.normal_lanes:
            raise ValueError('Lane allocations must sum to 64, with target and normal lanes')
        if not 0<=self.retention<self.promotion<=1 or self.allocation not in ('lanes','length'):
            raise ValueError('Invalid thresholds or allocation')


@dataclass
class Mastery:
    levels: tuple
    settings: Settings
    index: int=0
    entered: int=0
    high: int=0
    mastered: list=field(default_factory=list)
    low: dict=field(default_factory=dict)

    @property
    def current(self):
        return self.levels[self.index]

    def review(self, rates, rollout):
        for kind in self.mastered:
            if kind in rates:
                self.low[kind]=self.low.get(kind,0)+1 if rates[kind]<self.settings.retention else 0
        if self.current in rates:
            self.high=self.high+1 if rates[self.current]>=self.settings.promotion else 0
        if self.current in rates and self.high>=self.settings.consecutive and rollout-self.entered>=self.settings.minimum_rollouts:
            if self.current not in self.mastered:
                self.mastered.append(self.current)
            if self.index+1<len(self.levels):
                self.index+=1
                self.entered=rollout
                self.high=0

    def lanes(self):
        mastered=[k for k in self.mastered if k!=self.current]
        weak=[k for k in mastered if self.low.get(k,0)>=self.settings.retention_checks]
        next_kind=self.levels[self.index+1] if self.index+1<len(self.levels) else self.current
        # A persistent retention failure replaces preview with rehearsal.
        rehearsal=weak or mastered or [self.current]
        preview=weak or [next_kind]
        return ([rehearsal[i%len(rehearsal)] for i in range(self.settings.rehearsal_lanes)]
                +[self.current]*self.settings.target_lanes
                +[preview[i%len(preview)] for i in range(self.settings.preview_lanes)]
                +[NORMAL]*self.settings.normal_lanes)


class FineEnv(PickupEnv):
    def __init__(self,*args,mastery,**kwargs):
        self.mastery=mastery
        self.lengths={k:1. for k in mastery.levels}
        self.plan=mastery.lanes()
        super().__init__(*args,**kwargs)

    def choose_kind(self,index,rng,weights):
        if self.mastery.settings.allocation=='lanes':
            return self.plan[index]
        kinds=self.mastery.levels
        p=corrected_probabilities([self.plan.count(k)/64 for k in kinds],[self.lengths[k] for k in kinds])
        return str(rng.choice(kinds,p=p))


class FineDiagnostics(PickupDiagnostics):
    def _on_step(self):
        result=super()._on_step()
        env=self.training_env
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if not done:
                continue
            meta=info['initial_state']
            k=meta['pickup_difficulty']
            size=info['episode']['l']
            env.lengths[k]=.98*env.lengths[k]+.02*size
        return result


def evaluate_kind(model,config,phase,rows,seeds,kind,device,deterministic=True):
    context=SimpleNamespace(phase=phase,eval_pickup_bank={'A0':rows or []})
    return evaluation_for(context,model,config,seeds,'A3' if kind==NORMAL else 'A0',device,deterministic)


def evaluate_distinct(model,config,phase,rows,seeds,kind,device):
    if kind==NORMAL:
        return evaluate_kind(model,config,phase,rows,seeds,kind,device)
    # A restored snapshot fully determines a deterministic rollout. Evaluate
    # each distinct snapshot at most once, regardless of the seed count.
    distinct={}
    for row in rows:
        distinct.setdefault((row['origin'],row['action_offset']),row)
    groups={}
    for row in distinct.values():
        groups.setdefault(row['group'],[]).append(row)
    balanced=[group[i] for i in range(max(map(len,groups.values()),default=0))
              for group in groups.values() if i<len(group)]
    episodes=[]
    for seed,row in zip(seeds,balanced):
        result=evaluate_kind(model,config,phase,[row],[seed],kind,device)
        episodes.extend(result['episodes'])
    return dict(metrics=summarize(episodes),episodes=episodes)


def check_groups(bank):
    groups=[{row['group'] for rows in bank[split].values() for row in rows} for split in ('train','eval')]
    if groups[0]&groups[1]:
        raise ValueError('Initial-state generation groups overlap between train and evaluation')


def compare_policy(model,config,phase,bank,device,*,repeats=4,seed=510000,normal_seeds=(20000,20001),kinds=None):
    """Force the same template for both policy modes; pair policy RNG seeds."""
    saved=rng_snapshot()
    mode=model.policy.training
    initial_hash=model_hash(model)
    records=[]
    try:
        items=[(split,kind,row) for split in ('train','eval') for kind,rows in bank[split].items() if kinds is None or kind in kinds for row in rows]
        items.extend(('normal',NORMAL,None) for _ in normal_seeds)
        normal_iter=iter(normal_seeds)
        for i,(split,kind,row) in enumerate(items):
            evaluation_seed=int(next(normal_iter) if row is None else seed+i)
            for deterministic in (True,False):
                for repeat in range(1 if deterministic else repeats):
                    policy_seed=seed+i*repeats+repeat
                    torch.manual_seed(policy_seed)
                    episode=evaluate_kind(model,config,phase,[row] if row else [],[evaluation_seed],kind,device,deterministic)['episodes'][0]
                    records.append(dict(split=split,kind=kind,mode='deterministic' if deterministic else 'stochastic',
                       source=None if row is None else row['origin'],remaining_steps=None if row is None else len(row['replay_actions']),
                       snapshot=None if row is None else row['action_offset'],
                       seed=evaluation_seed,policy_seed=policy_seed,episode=episode))
        return records
    finally:
        rng_restore(saved)
        model.policy.set_training_mode(mode)
        if model_hash(model)!=initial_hash:
            raise AssertionError('Diagnostic changed policy parameters')


def policy_summary(records):
    groups={}
    for row in records:
        state=f'{row["source"]}/{row["snapshot"]}' if row['source'] else str(row['seed'])
        episode=row['episode']
        for key in ((row['split'],row['kind'],row['mode']),
                    (row['split'],row['kind'],row['mode'],state),
                    (row['split'],row['kind'],row['mode'],f'remaining:{row["remaining_steps"]}')):
            stats=groups.setdefault('/'.join(key),dict(trials=0,detected=0,normal_entry=0,geometric=0,success=0,
                                                       closest_ee_sum_m=0.,end_reasons={}))
            stats['trials']+=1
            stats['detected']+=int(bool(episode['ever_detected']))
            stats['normal_entry']+=int(bool(episode['ever_normal_entry']))
            stats['geometric']+=int(bool(episode['geometric_grasp']))
            stats['success']+=int(bool(episode['normal_pickup_new']))
            stats['closest_ee_sum_m']+=episode['min_ee_distance']
            reason=episode['reason']
            stats['end_reasons'][reason]=stats['end_reasons'].get(reason,0)+1
    for stats in groups.values():
        stats['success_rate']=stats['success']/stats['trials']
        stats['closest_ee_mean_m']=stats.pop('closest_ee_sum_m')/stats['trials']
    return groups


def run_fine(config,bank,directory,*,device,seed=42,settings=None,smoke=False,allow_fast=False,
             _test_steps=64,_rollouts=None,selection_seeds=None,confirm_seeds=None):
    settings=settings or Settings()
    standard=Settings()
    fast=any(getattr(settings,key)<getattr(standard,key) for key in
             ('minimum_rollouts','consecutive','target_interval','mastered_interval','normal_interval','full_interval'))
    if not smoke and not allow_fast and fast:
        raise ValueError('Smoke settings require explicit ALLOW_FAST_COMPARISON in full runs')
    check_groups(bank)
    levels=tuple(k for k in BINS if bank['train'].get(k) and bank['eval'].get(k))
    if not levels:
        raise ValueError('No common verified fine bins')
    mastery=Mastery(levels+(NORMAL,),settings)
    rollouts=_rollouts if _rollouts is not None else (8 if smoke else 97)
    selection=list(selection_seeds or (range(20000,20002) if smoke else range(20000,20020)))
    confirmation=list(confirm_seeds or (range(100000,100002) if smoke else range(100000,100100)))
    config=replace(config,learning_rate=1e-4,n_epochs=3)
    phase=replace(DEFAULT_PHASES[0],name='fine',min_steps=0,max_steps=rollouts*64*_test_steps,advance_rule='steps')
    directory=Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    protocol=dict(settings=asdict(settings),levels=mastery.levels,rollouts=rollouts,
       transitions=phase.max_steps,seed=seed,smoke=smoke,allow_fast=allow_fast,
       selection_seeds=selection,confirmation_seeds=confirmation,
       bank_sha256=hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest(),
       snapshots={split:{k:len(v) for k,v in bank[split].items()} for split in ('train','eval')},
       trajectories={split:len({x['origin'] for rows in bank[split].values() for x in rows}) for split in ('train','eval')})
    print(json.dumps(protocol,indent=2),flush=True)
    dump(directory.with_name(directory.name+'_launch.json'),protocol)
    active=None
    safety_rank=None

    def factory(*args,**kwargs):
        nonlocal active
        active=FineEnv(*args,pickup_bank=bank['train'],mixtures={},mastery=mastery,**kwargs)
        return active

    def assess(model,c,held,seeds,dev,**kwargs):
        nonlocal safety_rank
        update=model.num_timesteps//(64*_test_steps)
        target_due=update%settings.target_interval==0
        mastered_due=update%settings.mastered_interval==0
        normal_due=update%settings.normal_interval==0 or update==rollouts
        full_due=update%settings.full_interval==0
        kinds=set(mastery.levels if full_due else ())
        if target_due:kinds.add(mastery.current)
        if mastered_due:kinds.update(mastery.mastered)
        if normal_due:kinds.add(NORMAL)
        evaluated={k:evaluate_distinct(model,c,phase,bank['eval'].get(k,[]),seeds,k,dev)
                   for k in mastery.levels if k in kinds}
        rates={k:result['metrics']['normal_pickup_rate'] for k,result in evaluated.items()}
        before=mastery.current
        review={k:rate for k,rate in rates.items() if (k==before and target_due) or (k in mastery.mastered and mastered_due)}
        mastery.review(review,update)
        active.plan=mastery.lanes()
        append_jsonl(directory/'fine_decisions.jsonl',dict(rollout=update,current=before,next=mastery.current,
            mastered=mastery.mastered,rates=rates,lane_targets={k:active.plan.count(k) for k in mastery.levels},length_ema=active.lengths))
        result={f'fine_{k}':value for k,value in evaluated.items() if k!=NORMAL}
        if NORMAL in evaluated:
            normal=evaluated[NORMAL]
            result['pickup_probe']=normal
            m=normal['metrics']
            rank=(m['normal_pickup_rate'],-m['body_collision_rate'],-m['finger_penetration_rate'])
            if safety_rank is None or rank>safety_rank:
                safety_rank=rank
                model.save(directory/'best_normal_A_safety_single_ppo')
                dump(directory/'best_normal_A_safety_selection.json',dict(rank=rank,steps=model.num_timesteps,evaluation=normal))
        return result

    model,report=train(config,[],[],[phase],directory,seed=seed,device=device,rollout_steps=_test_steps,
        eval_updates=1,selection_seeds=selection,confirmation_seeds=confirmation,
        environment_factory=factory,diagnostics_factory=FineDiagnostics,evaluation_factory=assess)
    confirmation_start=time.perf_counter()
    final={}
    cache={}
    for label,filename in [('success','best_pickup_probe_single_ppo.zip'),('safety','best_normal_A_safety_single_ppo.zip')]:
        chosen,conf=load_checkpoint(directory/filename,device)
        key=model_hash(chosen)
        if key not in cache:
            cache[key]=evaluate_kind(chosen,conf,phase,[],confirmation,NORMAL,device)
        final[label]=cache[key]
    dump(directory/'normal_A_confirmation.json',final)
    curve=json.loads((directory/'learning_curve.json').read_text())
    selection_seconds=sum(row['selection_evaluation_seconds'] for row in curve)
    updates=[json.loads(row) for row in (directory/'stability_updates.jsonl').read_text().splitlines()]
    dump(directory/'timing.json',dict(wall_training_loop_seconds=report['wall_seconds'],
        selection_evaluation_seconds=selection_seconds,
        training_loop_excluding_selection_seconds=report['wall_seconds']-selection_seconds,
        collection_seconds=sum(row['collection_seconds'] for row in updates),
        ppo_update_seconds=sum(row['ppo_update_seconds'] for row in updates),
        final_confirmation_seconds=time.perf_counter()-confirmation_start))
    return model,report
