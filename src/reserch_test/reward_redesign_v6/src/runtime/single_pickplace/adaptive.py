"""Evaluation-driven resets for a single on-policy PPO."""
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from .env import DEFAULT_PHASES
from .experiment_logs import append_jsonl
from .pickup_curriculum import KINDS, PickupEnv, PickupDiagnostics, evaluation_for
from .state import dump
from .training import train


@dataclass
class Schedule:
    up: float = .8
    hold: float = .5
    down: float = .3
    minimum_rollouts: int = 4
    consecutive: int = 2
    interval: int = 4
    levels: int = 4
    level: int = 0
    entered: int = 0
    direction: int = 0
    streak: int = 0
    support: float = .15

    def __post_init__(self):
        if not 0 <= self.down < self.hold < self.up <= 1:
            raise ValueError('Thresholds must be ordered probabilities')
        for value in (self.minimum_rollouts,self.consecutive,self.interval):
            if not isinstance(value,int) or value<1:
                raise ValueError('Positive integer rollout intervals required')

    def update(self, rate, rollout):
        direction = 1 if rate>=self.up else -1 if rate<self.down else 0
        self.streak = self.streak+1 if self.direction==direction else 1
        self.direction = direction
        self.support = .35 if self.down<=rate<self.hold else .15
        if direction and self.streak>=self.consecutive and rollout-self.entered>=self.minimum_rollouts:
            level = min(self.levels-1,max(0,self.level+direction))
            if level!=self.level:
                self.level,self.entered,self.streak = level,rollout,0

    def targets(self, indices=(0,1,2,3)):
        result=np.zeros(4)
        result[indices[self.level]]=1.
        if self.level:
            result[indices[self.level-1]]+=self.support
            result[indices[self.level]]-=self.support
        return result


def corrected_probabilities(targets,lengths):
    reset=np.asarray(targets,dtype=float)/np.maximum(1.,lengths)
    return tuple((reset/reset.sum()).tolist())


class AdaptiveDiagnostics(PickupDiagnostics):
    def _on_step(self):
        result=super()._on_step()
        env=self.training_env
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if done:
                kind=info['initial_state']['pickup_difficulty']
                index=KINDS.index(kind)
                length=info['episode']['l']
                env.lengths[index]=.98*env.lengths[index]+.02*length
                initial=info['initial_state']
                append_jsonl(self.directory/'pickup_episode_outcomes.jsonl',dict(
                    kind=kind, steps=int(length), success=bool(info['normal_pickup_new']),
                    duration=float(info['duration_s'])-float(initial['initial_time_s']),
                    reason=info['reason'],return_value=float(info['episode_return'])))
        return result

    def _on_rollout_end(self):
        env=self.training_env
        append_jsonl(self.directory/'adaptive_mixture.jsonl',dict(
            steps=self.model.num_timesteps, target_transitions=env.schedule.targets(env.indices).tolist(),
            reset_probabilities=env.mixtures[env.phase.name],length_ema=env.lengths.tolist()))
        super()._on_rollout_end()
        env.refresh()


class AdaptiveEnv(PickupEnv):
    def __init__(self,*args,settings,**kwargs):
        self.full_bank=kwargs['pickup_bank']
        expanded=all(any('sublevel' in item for item in self.full_bank[k]) for k in KINDS[:3])
        self.level_names=('A0','A0–A1','A1','A1–A2','A2','A3') if expanded else KINDS
        self.indices=(0,1,1,2,2,3) if expanded else (0,1,2,3)
        self.schedule=Schedule(**settings,levels=len(self.indices))
        self.lengths=np.ones(4)
        super().__init__(*args,**kwargs)
        self.refresh()

    def refresh(self):
        self.mixtures[self.phase.name]=corrected_probabilities(self.schedule.targets(self.indices), self.lengths)
        self.pickup_bank=self.bank_for_level(self.full_bank)

    def bank_for_level(self, bank):
        name=self.level_names[self.schedule.level]
        if name not in KINDS:
            kind=KINDS[self.indices[self.schedule.level]]
            rows=[row for row in bank[kind] if row.get('sublevel',1.)<=.5]
            if not rows:
                raise ValueError(f'No bridge states for {name}')
            return {**bank,kind:rows}
        return bank


def run_adaptive(config,bank,directory,*,device,seed=42,settings=None,rollouts=97,
                 selection_seeds=tuple(range(20000,20020)),confirmation_seeds=tuple(range(100000,100100)),
                 _test_steps=64):
    if bank is None or any(not bank[split][kind] for split in ('train','eval') for kind in KINDS[:3]):
        raise ValueError('A validated train/eval pickup bank is required')
    config=replace(config,learning_rate=1e-4,n_epochs=3)
    settings=dict(settings or {})
    schedule=Schedule(**settings)
    phase=replace(DEFAULT_PHASES[0],name='adaptive',min_steps=0,max_steps=rollouts*64*_test_steps,advance_rule='steps')
    directory=Path(directory)
    active=None
    def factory(*args,**kwargs):
        nonlocal active
        active=AdaptiveEnv(*args,settings=settings,pickup_bank=bank['train'],mixtures={'adaptive':(1,0,0,0)},**kwargs)
        active.eval_pickup_bank=bank['eval']
        return active
    def assess(model,c,held,seeds,dev,**kwargs):
        label=active.level_names[active.schedule.level]
        current=KINDS[active.indices[active.schedule.level]]
        by_kind={kind:evaluation_for(active,model,c,seeds,kind,dev) for kind in KINDS}
        target=by_kind[current]
        if label!=current:
            from types import SimpleNamespace
            context=SimpleNamespace(phase=active.phase,eval_pickup_bank=active.bank_for_level(active.eval_pickup_bank))
            target=evaluation_for(context,model,c,seeds,current,dev)
        rate=target['metrics']['normal_pickup_rate']
        before=active.schedule.level
        active.schedule.update(rate,model.num_timesteps//(64*_test_steps))
        active.refresh()
        append_jsonl(directory/'adaptive_decisions.jsonl',dict(steps=model.num_timesteps,target=label,
            rate=rate,previous_level=before,next_level=active.schedule.level,settings=vars(active.schedule)))
        # pickup_probe always means deterministic normal A in checkpoint selection.
        return dict(pickup_probe=by_kind['A3'],target_difficulty=target,**by_kind)
    import hashlib
    metadata=dict(seed=seed,rollouts=rollouts,rollout_steps=_test_steps,settings=settings,
        bank_sha256=hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest(),
        train_trajectories=len({row['origin'] for rows in bank['train'].values() for row in rows}),
        eval_trajectories=len({row['origin'] for rows in bank['eval'].values() for row in rows}))
    def record_protocol(record,model):
        path=directory/'adaptive_protocol.json'
        if not path.exists():
            dump(path,metadata)
    model,report=train(config,[],[],[phase],directory,seed=seed,device=device,rollout_steps=_test_steps,
        eval_updates=schedule.interval,selection_seeds=selection_seeds,confirmation_seeds=confirmation_seeds,
        environment_factory=factory,diagnostics_factory=AdaptiveDiagnostics,evaluation_factory=assess,evaluation_hook=record_protocol)
    index=json.loads((directory/'best_checkpoints.json').read_text())
    import shutil
    shutil.copyfile(directory/'best_pickup_probe_single_ppo.zip',directory/'best_normal_A_single_ppo.zip')
    best,_=load_checkpoint(directory/'best_normal_A_single_ppo.zip',device)
    confirmation=evaluation_for(active,best,config,confirmation_seeds,'A3',device)
    dump(directory/'normal_A_confirmation.json',dict(best_index=index,evaluation=confirmation))
    return model,report


def load_checkpoint(path,device):
    from .video import load_video_model
    return load_video_model(path,device)


def assess_phase_models(root,bank,output,device,seeds):
    from types import SimpleNamespace
    context=SimpleNamespace(phase=DEFAULT_PHASES[0],eval_pickup_bank=bank['eval'])
    results={}
    for path in sorted(Path(root).glob('[1-4]_1[a-d]_single_ppo.zip')):
        model,config=load_checkpoint(path,device)
        results[path.name]={kind:evaluation_for(context,model,config,seeds,kind,device) for kind in KINDS}
        dump(output,results)
    if not results:
        raise ValueError('No v3 phase-ending checkpoints found')
    return results
