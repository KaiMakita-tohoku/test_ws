"""The gripper of ee_motion/sim5.py with a choice of how the fingers are driven, and straight passes that are judged by physics.

  GRIPS   old: position drive that follows a target of 0.10 m/s, 15 N, 200 Hz physics (everything until now)
          crank: motor, crank and speed loop of crank.py, 1000 Hz physics, inertia of the motor on the finger joints
Beam, control period (100 Hz) and what counts as a hold are the same for both."""
import math
import os
import sys

import torch

from . import HERE, crank as C
import gripper as G
import pose as P

DEV, D = 'cuda:0', math.pi / 180
GRIPS = dict(old=dict(kind='old', speed=.10), old_fine=dict(kind='old', speed=.10, substeps=10),
             **{f'v{round(100 * v):03d}': dict(kind='crank', v=v) for v in (.10, .20, .40, .60)}, rated=dict(kind='crank', w=C.W_RATED), peak=dict(kind='crank', w=C.W_RATED, limit=C.PEAK),
             v040_400hz=dict(kind='crank', v=.40, substeps=4), v040_200hz=dict(kind='crank', v=.40, substeps=2, kd=.15))      # coarser physics for a learning: does it say the same?
KD = .5                                                                      # N m s / rad at the output shaft: provisional (the drive takes 0 .. 5)


def config(grip, N, seed=51, delay=1, **more):
    from far_config import LEVELS, make
    g = GRIPS[grip]
    new = dict(finger_kp=0., finger_kd=0., grip_force=200., substeps=g.get('substeps', 10)) if g['kind'] == 'crank' else dict(close_speed=g['speed'], substeps=g.get('substeps', 2))
    return make(**{**LEVELS['L4'], 'num_envs': N, 'seed': seed, 'ir_delay_ticks': delay, **new, **more})


def backend(grip, cfg, dims, mu=None, camera=None):
    """mu [N]: friction of the objects (fingers and table: cfg.friction; PhysX takes the mean of both)."""
    import sim5
    g = GRIPS[grip]

    class Crank(sim5.PhysicsBackend5):
        kd, limit, trace = g.get('kd', KD), g.get('limit', C.RATED), None

        def ask(self, q):
            _, J = C.of_travel(q)
            if getattr(self, 'v_lane', None) is not None:                    # a closing speed for every lane (explore/)
                return -self.v_lane / J
            return -(torch.full_like(q, g['w']) if 'w' in g else g['v'] / J)

        def advance(self, p, v, a, q_cmd):
            """As in sim5, the fingers by force: open until q_cmd goes below the open travel, then the speed loop closes them."""
            if g['kind'] == 'old' and self.trace is None:
                return super().advance(p, v, a, q_cmd)
            n, crank = self.cfg.substeps, g['kind'] == 'crank'
            p = self._unwind(p)
            touch, hit = torch.zeros_like(p[:, 0]), torch.zeros_like(p[:, 0])
            body, close = [torch.zeros_like(touch) for _ in self.sensors], q_cmd < G.TRAVEL - 1e-6
            jp, jv = self.robot.data.joint_pos.torch, self.robot.data.joint_vel.torch
            if crank and not getattr(self, 'heavy', False):
                self.heavy, self.heavy_kg = True, float(C.inertia(torch.tensor([.02], dtype=torch.float64)))
                j = self.robot.find_joints(['slide_1', 'slide_2'], preserve_order=True)[0]
                self.robot.write_joint_armature_to_sim_index(armature=torch.full((self.cfg.num_envs, 2), self.heavy_kg, device=self.device), joint_ids=j)
            for k in range(n):
                back = (n - 1 - k) * self.dt
                pos = torch.cat((p - v * back + a * back * back / 2, q_cmd[:, None].expand(-1, 2)), -1)
                vel = torch.cat((v - a * back, torch.zeros_like(pos[:, 5:])), -1)
                self.effort[:, :3] = a[:, :3] * self.ff
                if crank:
                    q, dq = jp[:, self.jid[5:]].mean(1), jv[:, self.jid[5:]].mean(1)
                    F, tau, w = C.force(q.clamp(0, C.TRAVEL), dq, self.ask(q.clamp(0, C.TRAVEL)), self.kd, self.limit)
                    # the joints carry one inertia (that of q = 20 mm, right where objects are met); further open the crank gears the motor down less and is up to four times as heavy: less force there gives the right acceleration
                    M = C.inertia(q.clamp(0, C.TRAVEL))
                    F = torch.where(q > .0245, F * (self.heavy_kg + C.FINGER) / (M + C.FINGER), F)
                    F = torch.where(close, F, (2000. * (C.TRAVEL - q) - 60. * dq).clamp(-15., 15.))
                    self.effort[:, 5:] = F[:, None]
                self.robot.set_joint_position_target_index(target=pos, joint_ids=self.jid)
                self.robot.set_joint_velocity_target_index(target=vel, joint_ids=self.jid)
                self.robot.set_joint_effort_target_index(target=self.effort, joint_ids=self.jid)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(self.dt)
                f = [s.data.force_matrix_w.torch.reshape(self.cfg.num_envs, 2, 3).norm(dim=-1) for s in self.sensors]
                for i, x in enumerate(f):
                    touch, hit = torch.maximum(touch, x[:, 0]), torch.maximum(hit, x[:, 1])
                    body[i] = torch.maximum(body[i], x[:, 0])
                jp, jv = self.robot.data.joint_pos.torch, self.robot.data.joint_vel.torch
                if self.trace is not None:
                    q, dq = jp[:, self.jid[5:]], jv[:, self.jid[5:]]
                    self.trace.append(torch.stack((q[:, 0], q[:, 1], dq[:, 0], dq[:, 1], F if crank else torch.full_like(touch, torch.nan), f[1][:, 0], f[2][:, 0], f[0][:, 0], torch.maximum(f[1][:, 1], f[2][:, 1])), 1).clone())
            self._read()
            self.touch_body = torch.stack(body, -1)
            self.touch, self.contact_max = touch, hit
    b = Crank(cfg, DEV, camera=camera, given=dims)
    if mu is not None:
        friction(b, mu)
    return b


def friction(b, mu):
    v = b.object.root_view if hasattr(b.object, 'root_view') else b.object.root_physx_view
    m = v.get_material_properties()
    if hasattr(m, 'numpy') and not torch.is_tensor(m):
        import warp as wp
        t = wp.to_torch(m).clone()
        t[..., 0] = t[..., 1] = mu.cpu()[:, None]
        v.set_material_properties(wp.from_torch(t.contiguous()), wp.from_torch(torch.arange(len(mu), dtype=torch.int32)))
        got = wp.to_torch(v.get_material_properties())
    else:
        m[..., 0] = m[..., 1] = mu.cpu()[:, None]
        v.set_material_properties(m, torch.arange(len(mu)))
        got = v.get_material_properties()
    assert float((got[..., 1].cpu() - mu.cpu()[:, None]).abs().max()) < 1e-5, 'friction not taken'


def beam(b, s, prev):
    """Object in the beam now or half a tick ago."""
    hit = torch.zeros(len(s['d']), dtype=torch.bool, device=DEV)
    for pp, qq in ((b.p, b.q), ((b.p + prev[0]) / 2, (b.q + prev[1]) / 2)):
        hit = hit | G.segment_cylinder(*P.ir_segment(pp, qq), b.obj_p, b.obj_axis, s['d'] / 2, s['h'])
    return hit


def need(th, _={}):
    """Height of the TCP above the table that the open gripper needs at the pitch th, 11 mm of room included."""
    from grasp import lowest
    _.setdefault('X', G.GripperPoints(DEV))
    return lowest(_['X'], th) + .011


AWAY, RISE, AFTER, KEEP = .30, .30, 1.6, .5                                  # m before the object; s after the pass until the rise; s after the pass until the end; s that the hold has to last at the end


def references(s, c):
    """Straight pass with the pitch c.th, yaw c.yaw, along the direction yaw + c.al with the speed c.v; at the time tp the TCP is beside the axis of the object by c.side (left of the way) and c.up above the usual height."""
    z0 = torch.maximum(s['h'] / 2, need(c['th'])) + c['up']
    w = c['yaw'] + c['al']
    f, l = torch.stack((torch.cos(w), torch.sin(w)), 1), torch.stack((-torch.sin(w), torch.cos(w)), 1)
    tp, o = AWAY / c['v'], torch.zeros_like(c['v'])

    def ref(t):
        k = ((t - tp - RISE) / .6).clamp(0, 1)
        up, vu, au = .10 * (10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5), .10 * (30 * k ** 2 - 60 * k ** 3 + 30 * k ** 4) / .6, .10 * (60 * k - 180 * k ** 2 + 120 * k ** 3) / .36
        p = torch.cat((s['obj'][:, :2] + (c['v'] * (t - tp))[:, None] * f + c['side'][:, None] * l, (s['top'] + z0 + up)[:, None], c['yaw'][:, None], c['th'][:, None]), 1)
        return p, torch.cat((c['v'][:, None] * f, vu[:, None], o[:, None], o[:, None]), 1), torch.stack((o, o, au, o, o), 1)
    return ref, tp, z0


def passes(b, cfg, s, c, series=0, shots=None):
    """-> dict of [N]: moments [s, from the pass of the axis], what happened. series: lanes whose states are kept every tick."""
    N = len(c['v'])
    ref, tp, z0 = references(s, c)
    z, grip = torch.zeros(N, device=DEV), G.GripperControl(cfg, N, DEV)
    none = z + torch.nan
    p, v, _ = ref(z)
    b.reset(torch.ones(N, dtype=torch.bool, device=DEV), p, v, s)
    o = {k: none.clone() for k in ('t_ir', 't_close', 't_one', 't_both', 't_hold', 't_still', 'v_hold')} | {k: z.clone() for k in ('table', 'pushed', 'slowest', 'run', 'lost', 'squeeze', 'most_force')}
    o['slowest'] += 9
    ir, prev, S = z.bool(), (b.p.clone(), b.q.clone()), []
    first = lambda k, m, t: torch.where(torch.isnan(o[k]) & m, t - tp, o[k])
    end = tp + AFTER
    for k in range(1, int(math.ceil((AWAY / float(c['v'].min()) + AFTER) * 100)) + 1):
        t, on = torch.minimum(z + .01 * k, end), .01 * k <= end + 1e-6
        p, v, a = ref(t)
        b.advance(p, v * on[:, None], a * on[:, None], grip.tick(ir, b.q.mean(-1)))
        ir = beam(b, s, prev)
        prev = b.p.clone(), b.q.clone()
        h, f1, f2 = b.held() & on, b.touch_body[:, 1] > .05, b.touch_body[:, 2] > .05
        o['pushed'] = torch.where(on & torch.isnan(o['t_ir']), torch.maximum(o['pushed'], (b.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)), o['pushed'])
        o['t_ir'], o['t_close'], o['t_still'] = first('t_ir', ir & on, t), first('t_close', (grip.state == 1) & on, t), first('t_still', (grip.state == 2) & on, t)
        o['t_one'], o['t_both'] = first('t_one', (f1 | f2) & (grip.state > 0) & on, t), first('t_both', f1 & f2 & (grip.state > 0) & on, t)
        o['run'] = torch.where(on, torch.where(h, o['run'] + .01, 0.), o['run'])
        got = torch.isnan(o['t_hold']) & (o['run'] > .095)
        o['v_hold'] = torch.where(got, b.v[:, :2].norm(dim=-1), o['v_hold'])
        o['t_hold'] = torch.where(got, t - tp - .09, o['t_hold'])            # first moment of a hold that lasts 0.1 s
        o['table'] = torch.where(on, torch.maximum(o['table'], b.contact_max), o['table'])
        o['slowest'] = torch.where(on, torch.minimum(o['slowest'], (b.v[:, :2] * v[:, :2]).sum(1) / v[:, :2].norm(dim=1).clamp_min(1e-6)), o['slowest'])      # speed along the way: < 0 would be backwards
        o['most_force'] = torch.where(on, torch.maximum(o['most_force'], b.touch), o['most_force'])
        up = b.obj_p[:, 2] - s['obj'][:, 2]
        for q, x in dict(up=up, off_table=(b.obj_p[:, 2] - s['h'] / 2 - s['top']), squeeze=b.F[:, 1:, 0].mean(1), tilt=torch.rad2deg(torch.acos(b.obj_axis[:, 2].clamp(-1, 1))), pitch_off=(b.p[:, 4] - p[:, 4]).abs() / D, yaw_off=(b.p[:, 3] - p[:, 3]).abs() / D, place_off=(b.p[:, :3] - p[:, :3]).norm(dim=1), width=2 * (b.q.mean(1) + G.PAD_Y0)).items():
            o[q] = torch.where(on, x, o.get(q, z))
        R = P.matrix(b.p[:, 3], b.p[:, 4])
        o['forward'] = torch.where(on, (R.transpose(1, 2) @ (b.obj_p - b.p[:, :3])[..., None])[:, 0, 0], o.get('forward', z))
        if series:
            S.append(torch.cat((t[:series, None] - tp[:series, None], b.p[:series], b.v[:series], b.q[:series].mean(1, keepdim=True), grip.state[:series, None].float(), b.F[:series, 1:, 0], b.obj_p[:series], h[:series, None].float(), ir[:series, None].float()), 1).cpu())
        if shots is not None:
            shots(k, t, on, grip, h)
    o['success'] = ((o['run'] >= KEEP - .005) & (o['up'] > .05) & (o['table'] <= 2.)).float()
    held = ~torch.isnan(o['t_hold'])
    why = torch.where(o['table'] > 2., 1, torch.where(o['pushed'] > .02, 2, torch.where(torch.isnan(o['t_ir']), 3, torch.where(~held, 4, torch.where(o['run'] < KEEP - .005, 5, 6)))))
    o['why'] = torch.where(o['success'] > 0, 0, why)
    o |= dict(z0=z0, tp=tp, low=need(c['th']))
    return {k: x.cpu() for k, x in o.items()}, torch.stack(S, 1) if series else None


WHY = ('grasped', 'table', 'pushed before the beam', 'no beam', 'nothing held', 'lost after a hold', 'not lifted')


def situations(n, cfg, seed):
    """n common situations (CPU): sizes, places, small errors. The object lies 3 .. 20 cm behind one edge."""
    g = torch.Generator().manual_seed(seed)
    u = lambda r, *k: r[0] + (r[1] - r[0]) * torch.rand(n, *k, generator=g)
    s = dict(half=torch.stack((u(cfg.table_w), u(cfg.table_d)), -1) / 2, thick=u(cfg.table_t), d=u((.03, .05)), h=u((.06, .10)), m=u((.05, .20)), top=u(cfg.table_h), centre=u((-.2, .2), 2), tyaw=u((-math.pi, math.pi)))
    ax, sg, dep = (u((0., 1.)) < .5).long(), torch.where(u((0., 1.)) < .5, -1., 1.), torch.maximum(u((.03, .20)), s['d'] / 2 + .005)
    i = torch.arange(n)
    l = (s['half'] - .08).clamp_min(.03) * u((-1., 1.), 2)
    l[i, ax] = sg * (s['half'][i, ax] - dep)
    co, si = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    s['obj'] = torch.cat((s['centre'] + torch.stack((co * l[:, 0] - si * l[:, 1], si * l[:, 0] + co * l[:, 1]), 1), (s['top'] + s['h'] / 2)[:, None]), 1)
    out = torch.zeros(n, 2)
    out[i, ax] = sg
    s['edge'] = torch.atan2(si * out[:, 0] + co * out[:, 1], co * out[:, 0] - si * out[:, 1])      # direction out of the table over the nearest edge
    return s, dict(mu=u((.4, 1.)), side_=u((-1., 1.)), up=u((0., .015)), yaw=u((-math.pi, math.pi)), depth=dep)


def leave():
    sys.stdout.flush()
    os._exit(0)
