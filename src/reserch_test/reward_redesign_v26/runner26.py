from dataclasses import asdict, replace
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'reward_redesign_v25'))
import runner25 as v25
from filter26 import Settings, select
from c2_backend import configure

OUT = HERE/'results'
OBS = {'V26-A':'V25-A','V26-B':'V25-A','V26-C':'V25-D','V26-D':'V25-D'}
FILTERED = {'V26-B','V26-D'}
POINTS = (0,16384,32768,49152,65536)


def save(name, data):
    path = OUT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return data


def attach(env, settings):
    g = v25.geometry(env)
    send, receive = env.step_async, env.step_wait
    env.filter_modes = np.full(env.n,settings.mode,dtype='<U2')
    pending = None

    def apply(actions):
        nonlocal pending
        original = np.asarray(actions,dtype=np.float32)
        if original.shape!=(env.n,5) or not np.isfinite(original).all():
            raise ValueError('Expected finite (N,5) commands')
        clipped = original.clip(-1,1)
        filtered = clipped.copy()
        desired = clipped[:,:2].copy()
        if not env.c.allow_reverse:
            desired[:,0] = (desired[:,0]+1)/2
        desired *= g.limits
        velocity = env.velocity.detach().cpu().numpy()
        active = env.reason.detach().cpu().numpy()==0
        output = desired.copy()
        rows = [dict(kind='none',evaluated=False,feasible=False,unknown=False,
                     candidates=0,safe_candidates=0,original_clearance=None,clearance=None) for _ in original]
        started = time.perf_counter()
        for mode in ('F1','F2','F3','F4'):
            ids = np.flatnonzero(active & (env.filter_modes==mode))
            if not len(ids):
                continue
            rays = env.rays.detach().cpu().numpy()[ids]
            output[ids], diagnostics = select(rays,velocity[ids],desired[ids],g,env.c.arm_dt,replace(settings,mode=mode))
            for j,i in enumerate(ids):
                rows[i] = {key: (array[j].item() if np.isfinite(array[j]) else None)
                            if array.dtype.kind in 'fiu' else array[j].item() for key,array in diagnostics.items()}
        elapsed = time.perf_counter()-started
        changed = np.any(output!=desired,axis=1)
        modified = output[changed]/g.limits
        if not env.c.allow_reverse:
            modified[:,0] = 2*modified[:,0]-1
        filtered[changed,:2] = modified.clip(-1,1)
        for i,row in enumerate(rows):
            row.update(intervened=bool(changed[i]),clipped=clipped[i].tolist(),filtered=filtered[i].tolist(),
                       desired=desired[i].tolist(),command=output[i].tolist(),
                       seconds_batch=elapsed,modification=float(np.linalg.norm((output[i]-desired[i])/g.limits)))
        send(filtered)
        pending = rows

    def collect():
        nonlocal pending
        obs,reward,done,infos = receive()
        for row,info in zip(pending,infos):
            row['physical'] = [info['base_speed'],info['base_angular_velocity']]
            row['false_safe'] = bool(row['feasible'] and info['reason']=='body_collision')
            info['filter26'] = row
        pending = None
        return obs,reward,done,infos

    env.step_async,env.step_wait = apply,collect
    return env


class Capture(v25.Capture23):
    def _on_step(self):
        result = super()._on_step()
        info = self.locals['infos']
        records = [i['filter26'] for i in info]
        for key in records[0]:
            values = [r[key] for r in records]
            if key in ('original_clearance','clearance'):
                values = [np.nan if v is None else v for v in values]
            self.rows[-1]['filter_'+key] = values
        return result


def environment(observation, cfg, region, sensors, n, device, settings, auto=False, backend="reference", cpu_certifier=False):
    env = v25.env_for('V22-D',cfg,region,sensors,n,device,auto,v25.SPEC)
    if cpu_certifier:
        # Explicit diagnostic condition on CUDA: compare the same CPU
        # certificate with identical tensor-simulator and PPO devices.
        env.arm_certifier = None
        env.certification_device = torch.device('cpu')
    return attach(configure(v25.augmented(env,observation),backend),settings)


def evaluate(model, observation, seeds, stochastic, settings, horizon=45., device='cpu', backend='reference'):
    from single_pickplace.training import rng_snapshot,rng_restore
    from evaluation24 import safe_windows
    from single_pickplace.experiment_v20 import episode_metrics
    _,cfg,region,sensors,_ = v25.load()
    state = rng_snapshot()
    env = environment(observation,cfg,region,sensors,len(seeds),device,settings,backend=backend)
    traces = [[] for _ in seeds]
    live = np.ones(len(seeds),bool)
    try:
        env.reset()
        env._reset_indices(list(range(len(seeds))),list(seeds))
        obs = env.observation().cpu().numpy()
        torch.manual_seed(seeds[0]+100000)
        for step in range(round(horizon/cfg.dt)):
            if stochastic and step%4==0:
                model.policy.reset_noise(len(seeds))
            with torch.no_grad():
                raw = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).get_actions(deterministic=not stochastic).cpu().numpy()
            obs,reward,done,infos = env.step(raw)
            pose = env.pose.cpu().numpy()
            for i in np.flatnonzero(live):
                row = {k:v for k,v in infos[i].items() if k!='terminal_observation'}
                row.update(base_pose=pose[i].tolist(),action_vector=row['filter26']['filtered'],
                           done24=bool(done[i]),reward=float(reward[i]))
                traces[i].append(row)
            live &= ~done
            if not live.any():
                break
        out = []
        for seed,trace in zip(seeds,traces):
            out.append(metrics(trace,cfg,seed))
        return out
    finally:
        env.close()
        rng_restore(state)


def metrics(trace,cfg,seed):
    from evaluation24 import safe_windows
    from single_pickplace.experiment_v20 import episode_metrics
    result = episode_metrics(trace,cfg)
    rows = [x['filter26'] for x in trace]
    edits = [x for x in rows if x['intervened']]
    result.update(seed=seed,reason=trace[-1]['reason'],seconds=trace[-1]['duration_s'],
        unsafe=any(x['safety_cost'] for x in trace),success=trace[-1]['success'],
        collision_parts=trace[-1]['collision_parts'],safe_windows=safe_windows(trace),
        entry=any(x['current_entry'] for x in trace),ir=any(x['ir_break_detected'] for x in trace),
        valid_moving_grasp=any(x['sensor_grasp_this_step'] and not x['safety_cost'] for x in trace),
        speed=float(np.mean([abs(x['base_speed']) for x in trace])),
        still=float(np.mean([abs(x['base_speed'])<.01 and abs(x['base_angular_velocity'])<.01 for x in trace])),
        interventions=len(edits),turn=sum(x['kind']=='turn' for x in edits),
        reduced=sum(x['kind']=='reduce' for x in edits),brake=sum(x['kind']=='brake' for x in edits),
        false_safe=sum(x['false_safe'] for x in rows),
        forward_maintained=sum(x['command'][0]==x['desired'][0] for x in edits),
        steps=len(trace))
    return result


def train(condition,settings,device='cpu',budget=4096,tag='cpu',eval_seeds=(),points=POINTS,backend="reference"):
    if budget%4096 or budget<4096:
        raise ValueError('Use complete 4096-transition rollouts')
    if tag=='gpu' and (not device.startswith('cuda') or not torch.cuda.is_available()):
        raise RuntimeError('GPU comparison requires CUDA')
    _,cfg,r,s,_ = v25.load()
    settings = settings if condition in FILTERED else replace(settings,mode='F0')
    model,env = v25.setup(OBS[condition],cfg,r,s,64,device,42,64)
    configure(env,backend)
    attach(env,settings)
    model.c2_backend = env.c2_backend
    folder = OUT/tag/condition
    for sibling in folder.parent.glob('V26-*/config.json'):
        prior=v25.read(sibling).get('c2_backend',{'name':'reference'})
        if prior['name']!=backend:
            env.close()
            raise ValueError(f'All conditions in {tag} must use a common C2 backend')
    folder.mkdir(parents=True,exist_ok=False)
    v25.write(folder/'config.json',dict(v25.SETTINGS,filter=asdict(settings),condition=condition,device=device,
                                          seed=42,c2_backend=env.c2_backend,initial_actor=v25.actor_hash(model.policy)))
    try:
        cb = Capture()
        v25.atomic_save(model,folder)
        if eval_seeds and 0 in points:
            v25.write(folder/'evaluation_0.json',{'deterministic':evaluate(model,OBS[condition],eval_seeds,False,settings,device=device,backend=backend)})
        for step in range(4096,budget+1,4096):
            print(condition,step,flush=True)
            start = time.perf_counter()
            model.learn(4096,reset_num_timesteps=False,callback=cb)
            elapsed = time.perf_counter()-start
            data = cb.data
            np.testing.assert_array_equal(data['clipped_actions'],data['filter_clipped'])
            np.testing.assert_array_equal(data['clipped_actions'][...,2:],data['filter_filtered'][...,2:])
            policy = data['ppo']
            policy['filter26'] = dict(seconds=elapsed,transitions_per_second=4096/elapsed,
                    interventions=int(data['filter_intervened'].sum()),
                    turns=int((data['filter_kind']=='turn').sum()), braked=int((data['filter_kind']=='brake').sum()),
                    false_safe=int(data['filter_false_safe'].sum()),
                    filter_wall_seconds=float(data['filter_seconds_batch'][:,0].sum()),
                    cpu_arm_seconds=env.profile.get('cpu_arm_s'),environment_seconds=env.profile.get('step_wall_s'))
            np.savez_compressed(folder/f'rollout_{step}.npz',**{key:value for key,value in data.items()
                                                              if isinstance(value,np.ndarray)})
            v25.write(folder/f'rollout_{step}.json',policy)
            v25.atomic_save(model,folder)
            if eval_seeds and (step in points or step==budget):
                modes = {'deterministic':evaluate(model,OBS[condition],eval_seeds,False,settings,device=device,backend=backend)}
                if step in (49152,budget):
                    modes['stochastic']=evaluate(model,OBS[condition],eval_seeds,True,settings,device=device,backend=backend)
                v25.write(folder/f'evaluation_{step}.json',modes)
        return policy
    finally:
        env.close()


def load_training_checkpoint(path,env,device):
    """Refuse model restoration under another backend or different backend source."""
    existing=v25.read(Path(path).parent/'config.json')['c2_backend']
    current=env.c2_backend
    for key in ('name','version','source_sha256'):
        if existing[key]!=current[key]:
            raise ValueError(f'C2 checkpoint backend mismatch in {key}')
    model=v25.StablePPO.load(path,env=env,device=device)
    if getattr(model,'c2_backend',None)!=existing:
        raise ValueError('Checkpoint is missing matching C2 provenance')
    return model
