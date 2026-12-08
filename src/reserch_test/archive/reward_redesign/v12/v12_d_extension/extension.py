"""V12-D continuation and diagnostics using the original notebook runtime."""
from collections import defaultdict, deque
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
import gzip
import json
import zipfile

import numpy as np
from stable_baselines3 import PPO

from .training import make_model, model_hash, optimizer_steps, rng_snapshot, rng_restore
from .transport import TransportEnv
from .workflow import TransportDiagnostics, evaluate, validation_fingerprint
from .state import dump

SEEDS = tuple(range(20000, 20020))
FINAL = 'factorial/V12-D/1_transport_single_ppo.zip'
ARCHIVED_D_HASH = '5fed31598b0ad15f179e18c42f561d439c3636c85b5819bca42a2e3d359c5f86'
STATES = ('ee_030', 'ee_015', 'ee_010', 'entry', 'ir', 'truth_pickup', 'moving_grasp', 'transport')


def load_model(path, device, member=FINAL):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if member in archive.namelist():
            return PPO.load(BytesIO(archive.read(member)), device=device)
    return PPO.load(path, device=device)


class EventWindows(TransportDiagnostics):
    """Copy observations and actions without sampling or stepping the environment."""
    def __init__(self, directory, radius=5):
        super().__init__(directory)
        self.radius = radius
        self.history = defaultdict(lambda: deque(maxlen=radius))
        self.event_pending = defaultdict(list)
        self.episodes = defaultdict(int)
        self.positions = defaultdict(int)
        self.previous = defaultdict(set)
        self.finished = []

    def _on_step(self):
        if not super()._on_step():
            return False
        for lane, info in enumerate(self.locals['infos']):
            distance = info['ee_distance_m']
            flags = dict(zip(STATES, (distance <= .30, distance <= .15, distance <= .10,
                        info['current_entry'], info['ir_break_detected'], info['pickup_success'],
                        info['sensor_grasp_this_step'], info['reason']=='success')))
            active = {key for key, value in flags.items() if value}
            rising = sorted(active - self.previous[lane])
            done = bool(self.locals['dones'][lane])
            observation = self.model._last_obs[lane]
            following = info.get('terminal_observation', self.locals['new_obs'][lane])
            row = dict(episode=self.episodes[lane], lane=lane, step=self.positions[lane],
                       transition=self.model.num_timesteps-self.training_env.num_envs+lane+1,
                       observation=np.asarray(observation).tolist(), next_observation=np.asarray(following).tolist(),
                       raw_action=self.locals['actions'][lane].tolist(),
                       action=self.locals['clipped_actions'][lane].tolist(),
                       reward=float(self.locals['rewards'][lane]), done=done, info=info)
            for event in self.event_pending[lane]:
                event['rows'].append(row)
            if rising:
                self.event_pending[lane].append(dict(events=rising, center=row['step'],
                                               rows=[*self.history[lane],row]))
            still_pending = []
            for event in self.event_pending[lane]:
                if done or row['step'] >= event['center']+self.radius:
                    self.finished.append(event)
                else:
                    still_pending.append(event)
            self.event_pending[lane] = still_pending
            self.history[lane].append(row)
            self.positions[lane] += 1
            self.previous[lane] = active
            if done:
                self.episodes[lane] += 1
                self.positions[lane] = 0
                self.previous[lane] = set()
                self.history[lane].clear()
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        advantages = self.model.rollout_buffer.advantages
        start = self.model.num_timesteps - advantages.size
        groups = [self.finished, *self.history.values(),
                  *(event['rows'] for events in self.event_pending.values() for event in events)]
        rows = [row for group in groups for item in group
                for row in (item['rows'] if 'rows' in item else [item])]
        for row in rows:
            offset = row['transition']-start-1
            if 0 <= offset < advantages.size:
                row['actual_gae'] = float(advantages.flat[offset])
        self.flush()

    def flush(self, final=False):
        if final:
            for events in self.event_pending.values():
                for event in events:
                    event['truncated_after_event'] = True
                    self.finished.append(event)
            self.event_pending.clear()
        if not self.finished:
            return
        with gzip.open(self.directory/'event_windows.jsonl.gz', 'at') as handle:
            for event in self.finished:
                handle.write(json.dumps(event, default=lambda value: value.tolist())+'\n')
        self.finished.clear()


def load_for_extension(checkpoint,device,config,region,reward,sensors):
    model = load_model(checkpoint,device)
    expected = (65536,64,64,42,config.gamma,config.batch_size,3,1e-4,True,4)
    actual = (model.num_timesteps,model.n_envs,model.n_steps,model.seed,model.gamma,
              model.batch_size,model.n_epochs,model.learning_rate,model.use_sde,model.sde_sample_freq)
    if actual != expected or model.target_kl is not None or optimizer_steps(model)<=0:
        raise ValueError(f'Incompatible V12-D checkpoint configuration {actual}')
    if (model.observation_space.shape != (90,) or model.action_space.shape != (5,) or
            model.gae_lambda != .95 or model.clip_range(1.) != config.clip_range or
            model.lr_schedule(1.) != config.learning_rate or
            model.policy.net_arch != {'pi':[64,64],'vf':[64,64]} or
            any(group['lr'] != config.learning_rate for group in model.policy.optimizer.param_groups)):
        raise ValueError('Checkpoint policy layout, schedules or Adam learning rate differ')
    with zipfile.ZipFile(checkpoint) as archive:
        task_name = 'factorial/V12-D_task.json'
        if task_name in archive.namelist():
            task = json.loads(archive.read(task_name))
            for key, value in dict(reward=asdict(reward), sensors=asdict(sensors),
                                   environment_sha256=validation_fingerprint(config,region)).items():
                if task[key] != json.loads(json.dumps(value)):
                    raise ValueError(f'V12-D task mismatch in {key}')
        elif model_hash(model)!=ARCHIVED_D_HASH:
            raise ValueError('A standalone checkpoint must match the archived V12-D hash; otherwise use its results ZIP')
    return model


def continue_training(config, region, reward, sensors, directory, device, checkpoint=None, smoke=False):
    directory = Path(directory)
    directory.mkdir()
    config = replace(config, seed=42, learning_rate=1e-4, n_epochs=3, release_at_delivery=False)
    steps, robots = (2,64) if smoke else (64,64)
    env = TransportEnv(config,robots,device,region,reward,sensors,capture_trace=True,seed=42)
    callback = EventWindows(directory)
    try:
        if checkpoint:
            model = load_for_extension(checkpoint,device,config,region,reward,sensors)
            model.set_env(env,force_reset=True)
        else:
            model = make_model(env,config,42,device,steps,sde_freq=4)
        initial = dict(transitions=model.num_timesteps, optimizer_step=optimizer_steps(model),
                       weight_hash=model_hash(model), checkpoint=str(checkpoint) if checkpoint else None,
                       reset_environment=bool(checkpoint), rng_restored=False, observation_normalization=False)
        dump(directory/'start.json',initial)
        identity = id(model.policy.optimizer)
        print(dict(initial, grade='checkpoint_restart' if checkpoint else 'fresh',
                   gamma=config.gamma, batch_size=config.batch_size, n_epochs=3,
                   sensors=asdict(sensors), reward=asdict(reward)), flush=True)
        assert all(parameter.requires_grad for parameter in model.policy.parameters())
        schedule = [128] if smoke else list(range(65536,262145,32768))
        for at in schedule:
            more = at-model.num_timesteps
            if more>0:
                before=optimizer_steps(model)
                model.learn(more,reset_num_timesteps=False,callback=callback)
                callback.capture()
                assert id(model.policy.optimizer)==identity and optimizer_steps(model)>before
                assert model.num_timesteps==at
            model.save(directory/f'step_{at}.zip')
            dump(directory/f'continuity_{at}.json', dict(
                transitions=at, optimizer_step=optimizer_steps(model),
                optimizer_preserved=id(model.policy.optimizer)==identity, ppo_epoch_counter=model._n_updates,
                optimizer_learning_rates=[group['lr'] for group in model.policy.optimizer.param_groups],
                trainable_parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
                weight_hash=model_hash(model)))
            if not smoke:
                saved = rng_snapshot()
                try:
                    dump(directory/f'evaluation_{at}.json',evaluate(model,config,region,reward,sensors,SEEDS,device))
                finally:
                    rng_restore(saved)
        dump(directory/'finish.json',dict(transitions=model.num_timesteps, optimizer_step=optimizer_steps(model),
                                         weight_hash=model_hash(model)))
    finally:
        callback.flush(final=True)
        env.close()


def replay(config,region,reward,sensors,output,device,checkpoint,member=FINAL,cap=None):
    """Evaluate common seeds in one batch with a separate gSDE stream per seed."""
    import torch
    model = load_model(checkpoint,device,member)
    config = replace(config,gamma=model.gamma)
    saved = rng_snapshot()
    try:
        with gzip.open(output,'wt') as handle:
            for deterministic in (True,False):
                env = TransportEnv(config,len(SEEDS),device,region,reward,sensors,
                                   auto_reset=False,evaluation=True,capture_trace=True)
                try:
                    env._reset_indices(list(range(len(SEEDS))),list(SEEDS))
                    obs = env.observation().cpu().numpy()
                    traces = [[] for _ in SEEDS]
                    finished = np.zeros(len(SEEDS),dtype=bool)
                    step = 0
                    generators = [torch.Generator(device=model.device).manual_seed(seed+100000) for seed in SEEDS]
                    while not finished.all() and (cap is None or step<cap):
                        resampled = not deterministic and model.use_sde and step%model.sde_sample_freq==0
                        if resampled:
                            distribution = model.policy.action_dist
                            std = distribution.get_std(model.policy.log_std).detach()
                            distribution.exploration_matrices = torch.stack([
                                std*torch.randn(std.shape,generator=generator,device=std.device,dtype=std.dtype)
                                for generator in generators])
                        actions = model.predict(obs,deterministic=deterministic)[0]
                        with torch.no_grad():
                            values = model.policy.predict_values(model.policy.obs_to_tensor(obs)[0]).flatten().cpu().tolist()
                        obs, rewards, done, infos = env.step(actions)
                        for lane in np.flatnonzero(~finished):
                            row = {key:value for key,value in infos[lane].items() if key!='terminal_observation'}
                            row.update(reward=float(rewards[lane]),action_vector=actions[lane].tolist(),
                                       base_pose=env.pose[lane].cpu().tolist(),value=values[lane],
                                       control_step=step,gsde_noise_resampled=resampled)
                            traces[lane].append(row)
                        finished |= done
                        step += 1
                    for seed,trace in zip(SEEDS,traces):
                        total = 0.
                        for row in reversed(trace):
                            total = row['reward']+model.gamma*total
                            row['discounted_return_to_go'] = total
                        handle.write(json.dumps(dict(seed=seed,deterministic=deterministic,
                                           checkpoint_step=model.num_timesteps,steps=trace))+'\n')
                    handle.flush()
                finally:
                    env.close()
    finally:
        rng_restore(saved)
