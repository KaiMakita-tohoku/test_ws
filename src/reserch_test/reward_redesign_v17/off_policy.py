"""v17 collection, training and evaluation using the preserved V16-D adapter."""
from collections import Counter, deque
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .integration_v15 import settings, SEEDS
from .replay_v17 import EVENTS, Replay, transition_end
from .sac_v17 import SAC
from .state import dump
from .transport import TransportEnv

CONDITIONS = ('V17-A', 'V17-B', 'V17-C', 'V17-D')


def make_env(config, region, sensors, lanes, device, training):
    gamma, reward, _, _, _ = settings('V15-B')
    return TransportEnv(replace(config, gamma=gamma), lanes, device, region, reward, sensors,
                        evaluation=not training, auto_reset=training, seed=42, capture_trace=True,
                        settle_failure_time=True, velocity_mode='qp')


def flags(info):
    d = info['ee_distance_m']
    reason = info['reason']
    return (info['region_reached'], d<=.30, d<=.15, d<=.10, info['current_entry'],
            info['ir_break_detected'], info['sensor_grasp_this_step'], reason=='holding_failure',
            reason=='success', info['collision'], bool(info['finger_penetration']), reason=='out_of_bounds')


def fingerprint(net):
    digest = hashlib.sha256()
    for weight in net.state_dict().values():
        digest.update(weight.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, config, region, sensors, device, stochastic=False, seeds=SEEDS, cap=None,
             exploration=None, trial=0, representative=False):
    env = make_env(config, region, sensors, len(seeds), device, False)
    rng = np.random.default_rng(200000 + trial)
    traces = [[] for _ in seeds]
    done = np.zeros(len(seeds), bool)
    try:
        env._reset_indices(list(range(len(seeds))), list(seeds))
        obs = env.observation().cpu().numpy()
        step = 0
        while not done.all() and (cap is None or step<cap):
            if exploration=='uniform':
                action = rng.uniform(-1,1,(len(seeds),5)).astype(np.float32)
            elif exploration=='hold4':
                if step%4==0:
                    noise = rng.standard_normal((len(seeds),5))
                action = model.action(obs, noise=noise)
            elif exploration=='gsde4':
                if step%4==0:
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(int(rng.integers(2**31)))
                        model.reset_noise(len(seeds))
                action = model.predict(obs,deterministic=False)[0]
            else:
                action = model.action(obs, deterministic=not stochastic,
                                      noise=rng.standard_normal((len(seeds),5)) if stochastic else None)
            obs, rewards, ended, infos = env.step(action)
            for lane in np.flatnonzero(~done):
                info = infos[lane]
                audit = info['reference_diagnostics']
                traces[lane].append(dict(flags=flags(info), ee=info['ee_distance_m'],
                    grasp=info['grasp_distance_m'], front=info['object_in_front'], speed=info['base_speed'],
                    ee_speed=info['action_adapter']['actual_ee'], position=info['exploration_state'],
                    ee_world=info['ee_xyz'], obj=info['object_sensor_xy'], ee_yaw=info['ee_yaw_rad'],
                    projected=audit.get('goal_projection_scale',1.)<.999,
                    fallback=audit.get('reference_fallback',False),grasp_speed=info['grasp_speed_m_s'],
                    reason=info['reason'],reward=float(rewards[lane]),action=action[lane].tolist()))
            done |= ended
            step += 1
    finally:
        env.close()

    def stats(rows, terminal):
        distances = [r['ee'] for r in rows]
        speed = np.abs([r['speed'] for r in rows])
        ee_speed = np.linalg.norm([r['ee_speed'][:2] for r in rows], axis=1)
        xy = np.asarray([r['position'][:2] for r in rows])
        delta = xy - rows[0]['obj']
        angles = np.unwrap(np.arctan2(delta[:,1], delta[:,0]))
        action = np.asarray([r['action'] for r in rows])
        centered = action-action.mean(0)
        variance=(centered**2).sum(0)
        cov=centered.T@centered
        return dict(steps=len(rows),reason=rows[-1]['reason'] if terminal else 'running',
                    ee_min=min(distances), grasp_min=min(r['grasp'] for r in rows),
                    front=rows[int(np.argmin(distances))]['front'],
                    speed=float(speed.mean()), ee_speed=float(ee_speed.mean()),
                    ee_motion_m=float(ee_speed.sum()*config.dt),
                    base_motion_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
                    orbit_turns=float(abs(angles[-1]-angles[0])/(2*np.pi)),
                    departure=float(distances[-1]-min(distances)), stop=float((speed<.01).mean()),
                    projection=float(np.mean([r['projected'] for r in rows])),
                    fallback=float(np.mean([r['fallback'] for r in rows])),
                    grasp_speed=rows[-1]['grasp_speed'],task_return=float(sum(r['reward'] for r in rows)),
                    safety=float(rows[-1]['reason'] in ('body_collision','finger_penetration','out_of_bounds')) if terminal else None,
                    lag1=(np.sum(centered[:-1]*centered[1:],axis=0)/variance.clip(1e-12)).tolist(),
                    correlation=(cov/np.sqrt(np.outer(variance,variance)).clip(1e-12)).tolist(),
                    **dict(zip(EVENTS,np.any([r['flags'] for r in rows],axis=0).tolist())))
    output = dict(stochastic=stochastic, exploration=exploration, trial=trial,
        episodes=[dict(seed=seed, full=stats(rows, done[i]),prefixes={
            str(t):stats(rows[:round(t/config.dt)],done[i] and len(rows)<=round(t/config.dt))
            for t in (.5,1.,2.,5.)}) for i,(seed,rows) in enumerate(zip(seeds,traces))])
    if representative:
        selected = min(traces, key=lambda rows:min(r['ee'] for r in rows))
        output['trace'] = [dict(row,pose=row['position'][:3],object_world=row['obj']) for row in selected]
    return output


class EventWindows:
    def __init__(self, lanes, destination):
        self.history = [deque(maxlen=20) for _ in range(lanes)]
        self.pending = [[] for _ in range(lanes)]
        self.destination = destination
        self.counts = Counter()

    def append(self,lane,row,rising,done):
        for window in self.pending[lane]:
            window['rows'].append(row)
        if rising:
            self.counts.update(rising)
            self.pending[lane].append(dict(events=rising,center=row['step'],
                rows=[*self.history[lane],row],post=50 if 'grasp' in rising else 5))
        self.history[lane].append(row)
        for window in self.pending[lane][:]:
            if done or row['step']>=window['center']+window['post']:
                self.write(window)
                self.pending[lane].remove(window)
        if done:
            self.history[lane].clear()

    def write(self, window):
        with gzip.open(self.destination,'at') as stream:
            stream.write(json.dumps(window,default=lambda value:value.tolist())+'\n')

    def finish(self):
        for queue in self.pending:
            for window in queue:
                self.write(dict(window,budget_cutoff=True))


def save(path, model, replay, counters):
    torch.save(dict(model=model.state(), replay=vars(replay), counters=counters,
                    constrained=model.constrained, penalty=model.penalty),path)


def load(path, device):
    state = torch.load(path,map_location=device,weights_only=False)
    data=state['replay']
    replay=Replay(data['capacity'], data['data']['obs'].shape[1], 42, data['exponent'])
    vars(replay).update(data)
    model=SAC(obs_dim=replay.data['obs'].shape[1],constrained=state['constrained'],
              penalty=state['penalty'],device=device)
    model.restore(state['model'])
    return model,replay,state['counters']


def train(name, config, region, sensors, output, device='cpu', *, steps=65536, lanes=64,
          warmup=4096, capacity=262144, batch_size=256, utd=.25, dual_interval=4096,
          checkpoints=(32768,65536), smoke=False):
    if name not in CONDITIONS[1:] or steps%lanes or dual_interval%lanes:
        raise ValueError('invalid condition or transition budget')
    out = Path(output)
    out.mkdir(parents=True,exist_ok=False)
    model = SAC(constrained=name!='V17-B',penalty=20. if name=='V17-B' else 0.,device=device)
    prioritized = name=='V17-D'
    replay = Replay(capacity,90,43)
    windows = EventWindows(lanes,out/'event_windows.jsonl.gz')
    env = make_env(config,region,sensors,lanes,device,True)
    initial = dict(actor=fingerprint(model.actor), reward=fingerprint(model.reward))
    episodes = np.zeros(lanes,np.int64)
    positions = np.zeros(lanes,np.int64)
    previous = np.zeros((lanes,len(EVENTS)),bool)
    completed = []
    ends = Counter()
    first_events={}
    evaluations=[]
    timings=Counter()
    samples=Counter()
    window_control=[]
    window_lengths=[]
    try:
        obs=env.reset()
        assert obs.shape==(lanes,90)
        initial_obs=obs.copy()
        for start in range(0,steps,lanes):
            tick=perf_counter()
            action=model.action(obs)
            following,rewards,done,infos=env.step(action)
            ended=[transition_end(following[i],done[i],info) for i,info in enumerate(infos)]
            next_obs,terminated,truncated,mask=map(np.asarray,zip(*ended))
            active=np.asarray([flags(i) for i in infos],bool)
            rising=active & ~previous
            previous=active & ~done[:,None]
            bits=rising @ (1 << np.arange(len(EVENTS)))
            cost=np.asarray([info['safety_cost'] for info in infos])
            transitions=start+np.arange(1,lanes+1)
            replay.add(obs=obs,next_obs=next_obs,action=action,reward=rewards,cost=cost,mask=mask,
                terminated=terminated,truncated=truncated,episode=episodes,lane=np.arange(lanes),
                step=positions,transition=transitions,multiplier=model.multiplier,update=model.updates,events=bits)
            for i,info in enumerate(infos):
                kinds=[key for key,flag in zip(EVENTS,rising[i]) if flag]
                for key in kinds:
                    first_events.setdefault(key,int(transitions[i]))
                windows.append(i,dict(episode=int(episodes[i]),lane=i,step=int(positions[i]),
                    transition=int(transitions[i]),observation=obs[i],next_observation=next_obs[i],
                    action=action[i],reward=float(rewards[i]),cost=float(cost[i]),info=info),
                    kinds,done[i])
                audit=info['reference_diagnostics']
                adapter=info['action_adapter']
                window_control.append([audit.get('goal_projection_scale',1.)<.999,
                    audit.get('reference_fallback',False),np.linalg.norm(adapter['actual_ee'][:2]),
                    abs(info['base_speed']),abs(info['base_speed'])<.01])
                if done[i]:
                    ends[info['reason']]+=1
                    window_lengths.append(dict(reason=info['reason'],steps=int(positions[i])+1,
                        lane=i,episode=int(episodes[i])))
                    if not truncated[i]:
                        completed.append(float(cost[i]))
            positions=np.where(done,0,positions+1)
            episodes+=done
            obs=following
            stop=start+lanes
            timings['collection_s']+=perf_counter()-tick
            if stop%dual_interval==0:
                projection,fallback,ee_speed,base_speed,stopped=np.mean(window_control,axis=0)
                append(out/'control_updates.jsonl',dict(steps=stop,projected=projection,
                    fallback=fallback,mean_ee_speed=ee_speed,mean_base_speed=base_speed,stop_fraction=stopped,
                    episode_lengths=window_lengths,unfinished=int(np.count_nonzero(positions))))
                window_lengths.clear()
                window_control.clear()
            if model.constrained and stop%dual_interval==0:
                old=model.multiplier
                model.dual(completed)
                with torch.no_grad():
                    initial_tensor=model.tensor(initial_obs)
                    initial_action=model.actor(initial_tensor,deterministic=True)[0]
                    estimate=model.cost(initial_tensor,initial_action).mean().item()
                append(out/'constraint_updates.jsonl',dict(steps=stop,before=old,after=model.multiplier,
                    measurements=len(completed), unfinished=int(np.count_nonzero(positions)),
                    cost=float(np.mean(completed)) if completed else None,limit=.30,
                    cost_initial_mean_action=estimate))
                completed.clear()
            tick=perf_counter()
            desired=int(max(0,stop-warmup)*utd)
            while model.updates<desired and replay.size>=batch_size:
                beta=.4+.6*stop/steps
                ids,batch,weights,prob=replay.sample(batch_size,beta,prioritized,track=True)
                _,uniform,_,_=replay.sample(batch_size)
                for k,key in enumerate(EVENTS):
                    samples[key]+=int(np.count_nonzero(batch['events'] & (1<<k)))
                special=(1<<4)|(1<<6)|(1<<8)
                special_ids=np.flatnonzero(batch['events'] & special)
                priority,metrics=model.update(batch,weights,uniform['obs'],
                    log_metrics=model.updates%16==0 or smoke,event_indices=special_ids.tolist())
                if prioritized:
                    replay.priorities(ids,priority)
                if metrics is not None:
                    append(out/'sac_updates.jsonl',dict(steps=stop,beta=beta,
                        weight=dict(min=float(weights.min()),mean=float(weights.mean())),
                        weight_ess=float(weights.sum()**2/(weights**2).sum()),
                        min_probability=float(prob.min()),max_probability=float(prob.max()),
                        priority_quantiles=np.quantile(priority,[0,.5,.95,1]).tolist(),**metrics))
                observations=batch['obs'][special_ids]
                actions=batch['action'][special_ids]
                diagnostics=model.inspect_actions(observations,actions) if len(special_ids) else []
                for j, trace, cost_td in zip(special_ids,diagnostics,model.event_cost_td):
                    append(out/'rare_replay.jsonl',dict(steps=stop,update=model.updates,
                        transition=int(batch['transition'][j]),uses=int(batch['uses'][j]),
                        first_use=int(batch['first_use'][j]),reward_td=float(priority[j]),cost_td=cost_td,
                        probability=float(prob[j]),weight=float(weights[j]),**trace))
            timings['update_s']+=perf_counter()-tick
            if stop in checkpoints:
                current=replay.data['transition'][:replay.size]
                event_bits=replay.data['events'][:replay.size]
                ages=stop-current
                distribution=replay.tree[replay.leaves:replay.leaves+replay.size]/replay.tree[1]
                extractable={}
                for k,key in enumerate(EVENTS):
                    selected=(event_bits & (1<<k))!=0
                    present=int(selected.sum())
                    extractable[key]=dict(present=present,draws=samples[key],
                        probability=float(distribution[selected].sum()) if prioritized else present/replay.size,
                        uniform_probability=present/replay.size)
                dump(out/f'replay_{stop}.json',dict(size=replay.size,
                    age_quantiles=np.quantile(ages,[0,.5,.95,1]).tolist(),
                    reuse_quantiles=np.quantile(replay.data['uses'][:replay.size],[0,.5,.95,1]).tolist(),
                    distribution_ess=float(1/(distribution**2).sum()) if prioritized else replay.size,
                    events=extractable))
                tick=perf_counter()
                result=evaluate(model,config,region,sensors,device)
                dump(out/f'evaluation_{stop}.json',result)
                evaluations.append(stop)
                timings['evaluation_s']+=perf_counter()-tick
                save(out/f'checkpoint_{stop}.pt',model,replay,dict(steps=stop,ends=dict(ends)))
        if not steps in checkpoints:
            save(out/'checkpoint_final.pt',model,replay,dict(steps=steps,ends=dict(ends)))
    finally:
        windows.finish()
        env.close()
    report=dict(condition=name,steps=steps,updates=model.updates,target_updates=model.updates,
                dual_updates=model.dual_updates,multiplier=model.multiplier,batch_size=batch_size,
                warmup=warmup,utd=utd,actual_utd=model.updates/steps,initial=initial,
                final={key:fingerprint(getattr(model,key)) for key in initial},
                ends=dict(ends),events=dict(windows.counts),first_events=first_events,
                replay_draws=dict(samples),replay_size=replay.size,evaluations=evaluations,
                times=dict(timings),samples=model.updates*batch_size,
                mean_reuse=model.updates*batch_size/steps,
                replay_bytes=sum(a.nbytes for a in replay.data.values())+replay.tree.nbytes)
    dump(out/'training_report.json',report)
    return report


def append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row)+'\n')
