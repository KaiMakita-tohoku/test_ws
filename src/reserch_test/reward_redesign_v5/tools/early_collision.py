"""Matched CPU rollouts with a separate optional failure-annuity condition."""
from check import activate,ROOT
import numpy as np
a=activate()
from single_pickplace.transport import TransportEnv,Reward
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.workflow import rollout,action_controller
from single_pickplace.exploration import controller
from single_pickplace.state import dump

c=TwistConfig(**a['config'])
w=next(w for w in a['witnesses'] if w['seed']==90016)
out={}
for fee in (0.,.02):
    out[str(fee)]={}
    for mode in ('stop','early_collision','late_collision','safe_move','success'):
        e=TransportEnv(c,1,'cpu',None,Reward(variant='R4a',failure_time_cost=fee),auto_reset=False,evaluation=True)
        try:
            e._reset_indices([0],[w['seed']])
            rng=np.random.default_rng(42)
            collision=action_controller('collision')
            succeed=action_controller('goal',w)
            stop=action_controller('stop')
            def act(obs,k,env):
                if mode=='success':
                    return succeed(obs,k,env)
                if mode=='stop':
                    return stop(obs,k,env)
                if mode=='safe_move' or (mode=='late_collision' and k<100):
                    return controller(e,'avoid',rng)[0] if k<50 else controller(e,'turn',rng)[0]
                return collision(obs,k,env)
            trace=rollout(e,act,c.gamma)
            comps={k:sum(r['reward_components'][k] for r in trace) for k in e.reward_names}
            discounted={k:sum(c.gamma**i*r['reward_components'][k] for i,r in enumerate(trace)) for k in e.reward_names}
            out[str(fee)][mode]=dict(reason=trace[-1]['reason'],seconds=trace[-1]['duration_s'],
                total=sum(comps.values()),discounted=sum(discounted.values()),components=comps,discounted_components=discounted)
            print(fee,mode,out[str(fee)][mode]['reason'],out[str(fee)][mode]['discounted'],flush=True)
        finally:
            e.close()
dump(ROOT/'early_collision.json',out)
