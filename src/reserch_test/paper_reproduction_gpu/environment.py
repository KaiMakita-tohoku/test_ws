"""CPU reference physics shared across A/B/C, with an optional Torch C adapter."""
import numpy as np
import torch


class Environment:
    def __init__(self, vec, backend, device, *, mode, kin=None):
        self.vec, self.backend, self.device = vec, backend, torch.device(device)
        self.mode, self.kin = mode, kin
        self.num_envs = vec.num_envs
        self.observation_space, self.action_space = vec.observation_space, vec.action_space

    def reset(self, seed):
        self.vec.seed(seed)
        return torch.as_tensor(self.vec.reset())

    def set_level(self, level):
        self.vec.set_attr('level', level)

    def step(self, action):
        if self.backend in ('hybrid', 'torch_cpu') and self.mode == 'C':
            action = self._c_action(action)
        obs, rewards, done, infos = self.vec.step(action.detach().cpu().numpy())
        truncated = np.asarray([i['TimeLimit.truncated'] for i in infos])
        final = obs.copy()
        rows = []
        for i, ended in enumerate(done):
            if ended:
                final[i] = infos[i]['terminal_observation']
                rows.append({k: infos[i][k] for k in (
                    'reason','success','pickup','grasp_speed','min_distance','phase','hold_seconds',
                    'mean_speed','stopped_seconds','c2_fallback_fraction','episode_time')})
        return tuple(torch.as_tensor(x) for x in (obs, rewards, done & ~truncated, truncated, final)) + (rows,)

    def _c_action(self, action):
        from tensor_physics import relative_position_command
        state = []
        for lane in self.vec.envs:
            env = lane.e
            transform, _ = env.arm.model.fk(env.arm.q, True)
            state.append(np.r_[env.arm.reference.q, np.arctan2(transform[1,0], transform[0,0])])
        state = torch.as_tensor(np.stack(state), device=self.device)
        raw = action.to(device=self.device, dtype=state.dtype)
        cmd = relative_position_command(self.kin, state[:, :3], state[:, 3], raw)
        return torch.cat((raw, cmd), dim=-1)

    def close(self):
        self.vec.close()
