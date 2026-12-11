import math

BASELINE=dict(form='baseline')
DEFAULT=dict(form='hybrid',shape='exp',beta=.5,scale=.5,progress=2.,dense=.20)


def distance_rate(distance,spec):
    beta=spec.get('beta',.5)
    scale=spec.get('scale',1.)
    shape=spec.get('shape','exp')
    if shape=='reciprocal':
        return 1/(1+distance/scale)
    if shape=='linear':
        return max(0.,1-distance/scale)
    return math.exp(-beta*distance**2)


class DistanceReward:
    def __init__(self,spec):
        self.spec=spec
        self.previous=None
        self.record=None
        self.phi=None

    def amount(self,previous,current,elapsed,phase,terminated,unsafe):
        if self.previous is None:
            self.previous=self.record=previous
        spec=self.spec
        kind=spec['form']
        delta=self.previous-current
        improvement=max(0.,self.record-current)
        self.record=min(self.record,current)
        potential=2*distance_rate(self.previous,spec) if self.phi is None else self.phi
        after=0. if terminated or phase>=2 else 2*distance_rate(current,spec)
        self.previous=current
        self.phi=after
        if kind=='pbrs':
            return .995*after-potential
        if phase>=2 or unsafe:
            return 0.
        dense=2*elapsed*distance_rate(current,spec)
        factor=spec.get('progress',2.)
        if kind=='wide':
            return dense
        if kind=='signed':
            return factor*delta
        if kind=='record':
            return factor*improvement
        return spec.get('dense',.2)*dense+factor*delta


def install(env,spec):
    if spec['form']=='baseline':
        return env
    import numpy as np
    original=env.step_wait
    reset=env.reset
    states=[DistanceReward(spec) for _ in range(env.num_envs)]
    def wrapped_reset():
        states[:]=[DistanceReward(spec) for _ in states]
        return reset()
    def step():
        prior=env.relative_cache.norm(dim=-1).cpu().numpy().copy()
        obs,rewards,dones,infos=original()
        for lane,info in enumerate(infos):
            parts=info['reward_components']
            old=parts['broad_distance']
            phase=info['task_phase']
            revised=states[lane].amount(float(prior[lane]),info['ee_distance_m'],info['step_elapsed'],
                phase,bool(dones[lane] and not info.get('TimeLimit.truncated')),bool(info['safety_cost']))
            if spec['form']=='pbrs':
                revised+=old
            parts['broad_distance']=revised
            rewards[lane]+=revised-old
            if dones[lane]:
                states[lane]=DistanceReward(spec)
        return obs,rewards,dones,infos
    env.reset=wrapped_reset
    env.step_wait=step
    return env
