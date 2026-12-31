"""The simulator of the trainings: the gripper of ee_grasp_field/sim.py with the same numbers sent to PhysX, but less Python around every physics step, a choice of the distance between the environments and a full look at the contact within the 10 ms of a control tick.

  fast      one look-up of the crank per step instead of four; targets go straight to PhysX (the implicit drives of Isaac Lab only pass them through)
  contact   share of the tick in which BOTH fingers press with more than 0.3 N, mean force of each finger: times, not numbers of steps, so 1000 and 400 Hz mean the same
  lanes     `spacing`: distance between neighbours [m]; the grid of Isaac Lab lies around the origin. Collisions between environments are filtered, the beam is computed for each lane alone"""
import math
import os
import types

import torch

from ee_grasp_field import crank as C
from ee_grasp_field import sim as S

import gripper as G
import pose as P

DEV, PRESS = S.DEV, .3                                                       # N: as in sim5.held


class Look:
    """crank.of_travel (table, linear) with the table kept on the device."""

    def __init__(self, dev=DEV):
        self.q, self.J = C._q.to(dev, torch.float32).contiguous(), C._J.to(dev, torch.float32)

    def __call__(self, q):
        i = torch.searchsorted(self.q, q.contiguous().clamp(0, float(C._q[-1]) - 1e-9), right=True).clamp(1, 511)
        a = self.q[i - 1]
        u = ((q - a) / (self.q[i] - a)).clamp(0, 1)
        return self.J[i - 1] + u * (self.J[i] - self.J[i - 1])


def advance(self, p, v, a, q_cmd):
    """As Crank.advance of ee_grasp_field/sim.py."""
    import warp as wp
    n, r = self.cfg.substeps, self.robot
    if not hasattr(self, 'fast'):
        view = r.root_view
        t = lambda w: wp.to_torch(w)
        self.fast = types.SimpleNamespace(look=Look(), view=view, all=r._ALL_INDICES, pos=t(r._joint_pos_target_sim), vel=t(r._joint_vel_target_sim), eff=t(r._joint_effort_target_sim), j=torch.tensor(self.jid, device=DEV))
        kg = float(C.inertia(torch.tensor([.02], dtype=torch.float64)))
        r.write_joint_armature_to_sim_index(armature=torch.full((self.cfg.num_envs, 2), kg, device=self.device), joint_ids=self.jid[5:])
        self.heavy, self.heavy_kg = True, kg
    f, N = self.fast, len(p)
    p = self._unwind(p)
    close = q_cmd < G.TRAVEL - 1e-6
    w_ask, kd, cap = -self.v_close, self.kd, self.limit
    z = torch.zeros_like(p[:, 0])
    most, both, mean, tau_max, speed = [z] * 4, z, torch.zeros(N, 2, device=DEV), z, z
    j5 = f.j[5:]
    jp, jv = wp.to_torch(f.view.get_dof_positions()), wp.to_torch(f.view.get_dof_velocities())
    pos, vel, eff = torch.empty(N, 7, device=DEV), torch.zeros(N, 7, device=DEV), torch.empty(N, 7, device=DEV)
    pos[:, 5:] = q_cmd[:, None]
    eff[:, 3:5] = 0
    eff[:, :3] = a[:, :3] * self.ff
    for k in range(n):
        back = (n - 1 - k) * self.dt
        pos[:, :5] = p - v * back + a * back * back / 2
        vel[:, :5] = v - a * back
        q, dq = jp[:, j5].mean(1), jv[:, j5].mean(1)
        qc = q.clamp(0, C.TRAVEL)
        J = f.look(qc)
        w = dq / J
        tau = kd * (w_ask / J - w)
        left = torch.where(tau * w > 0, C.torque_left(w.abs(), cap), cap * torch.ones_like(w))
        tau = torch.minimum(torch.maximum(tau, -left), left)
        F = (tau - C.FRICTION * torch.tanh(w / .5)) / (2 * J)
        M = (C.ROTOR + C.CRANK) / (2 * J ** 2)
        F = torch.where(q > .0245, F * (self.heavy_kg + C.FINGER) / (M + C.FINGER), F)
        F = torch.where(close, F, (2000. * (C.TRAVEL - q) - 60. * dq).clamp(-15., 15.))
        eff[:, 5:] = F[:, None]
        f.pos[:, f.j], f.vel[:, f.j], f.eff[:, f.j] = pos, vel, eff
        f.view.set_dof_actuation_forces(r._joint_effort_target_sim, f.all)
        f.view.set_dof_position_targets(r._joint_pos_target_sim, f.all)
        f.view.set_dof_velocity_targets(r._joint_vel_target_sim, f.all)
        self.sim.step(render=False)
        self.scene.update(self.dt)
        c = [s.data.force_matrix_w.torch.reshape(N, 2, 3).norm(dim=-1) for s in self.sensors]      # base, finger 1, finger 2 [N, (object, table)]
        most = [torch.maximum(most[0], c[0][:, 0]), torch.maximum(most[1], c[1][:, 0]), torch.maximum(most[2], c[2][:, 0]), torch.maximum(most[3], torch.maximum(c[0][:, 1], torch.maximum(c[1][:, 1], c[2][:, 1])))]
        fingers = torch.stack((c[1][:, 0], c[2][:, 0]), 1)
        both, mean = both + (fingers > PRESS).all(1), mean + fingers
        tau_max, speed = torch.maximum(tau_max, torch.where(close, tau.abs(), 0.)), torch.maximum(speed, torch.where(close, -dq, 0.))
        jp, jv = wp.to_torch(f.view.get_dof_positions()), wp.to_torch(f.view.get_dof_velocities())
    self._read()
    self.touch_body = torch.stack(most[:3], 1)
    self.touch, self.contact_max = self.touch_body.amax(1), most[3]
    self.pressed, self.force_mean, self.tau_max, self.finger_speed = both / n, mean / n, tau_max, speed


def between(self):
    """The part of sim5.held without the force: object between the fingers and carried along. -> bool [N], place in the hand [N, 3], slip [N], axis of the object in the hand [N, 3]"""
    d = self.obj_p - self.p[:, :3]
    R = P.matrix(self.p[:, 3], self.p[:, 4]).transpose(1, 2)
    rel, ax = (R @ d[..., None])[..., 0], (R @ self.obj_axis[..., None])[..., 0]
    slip = (self.obj_v - self.v[:, :3] - torch.linalg.cross(P.rate(self.p, self.v), d)).norm(dim=-1)
    return (rel[:, 0].abs() < .05) & (rel[:, 1].abs() < .03) & (rel[:, 2].abs() < .07) & (slip < .1), rel, slip, ax


def make(grip, N, dims, seed, spacing=None, fast=True, camera=None):
    cfg = S.config(grip, N, seed=seed, **({} if spacing is None else dict(env_spacing=float(spacing))))
    b = S.backend(grip, cfg, dims, camera=camera)
    if fast:
        assert S.GRIPS[grip]['kind'] == 'crank'
        b.v_close = S.GRIPS[grip]['v']
        b.advance = types.MethodType(advance, b)
    return b, cfg


class Watch:
    """GPU and cores while something runs: samples of nvidia-smi and /proc/stat every half second."""

    def __enter__(self):
        import subprocess
        import threading
        self.on, self.gpu, self.cpu = True, [], []

        def cores():
            return [[int(x) for x in l.split()[1:8]] for l in open('/proc/stat') if l.startswith('cpu') and l[3] != ' ']

        def run():
            import time
            last = cores()
            while self.on:
                time.sleep(.5)
                now = cores()
                self.cpu.append([100 * (1 - (b[3] + b[4] - a[3] - a[4]) / max(sum(b) - sum(a), 1)) for a, b in zip(last, now)])
                last = now
                try:
                    self.gpu.append([float(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split(',')])
                except ValueError:
                    pass
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_):
        self.on = False
        self.t.join()

    def says(self):
        g, c = torch.tensor(self.gpu or [[0., 0.]]), torch.tensor(self.cpu or [[0.] * os.cpu_count()])
        return dict(gpu_percent=round(float(g[:, 0].mean()), 1), gpu_memory_gb=round(float(g[:, 1].max()) / 1024, 1), cores_percent=[round(float(x), 1) for x in c.mean(0).sort(descending=True).values])


def far(N, spacing):
    """Distance of every lane from the origin (the larger of x and y) as laid out by Isaac Lab."""
    c = math.ceil(math.sqrt(N))
    i = torch.arange(N)
    return torch.maximum((i // c - (math.ceil(N / c) - 1) / 2).abs(), (i % c - (c - 1) / 2).abs()) * spacing
