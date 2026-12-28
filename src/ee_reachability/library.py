"""Random whole-body poses that already satisfy what is asked of the gripper: tilt at most `tol`, TCP at a wanted height above the ground, body standing on the ground with given slides. Shared by all later steps."""
import math

import torch

import ik
from model import tilt

LEVEL = .1442                                                               # slides of the level body (results/spec.json)
CONDITIONS = ('C0', 'C1', 'C2')                                             # level | both slides alike: pitch | independent: pitch and roll


def slides(cond, n, g, dev, dt=torch.float32):
    u = torch.rand(n, 2, generator=g, device=dev, dtype=dt) * .252
    if cond == 'C0':
        return torch.full((n, 2), LEVEL, device=dev, dtype=dt)
    return u[:, :1].expand(n, 2).clone() if cond == 'C1' else u


def generator(seed, dev='cuda:0'):
    return torch.Generator(device=dev).manual_seed(seed)


def poses(r, n, cond='C0', tol=5., z=None, seed=0, steps=12, s=None, q0=None, index=False):
    """-> q, s, W (pose of base_link, axle at the origin, heading 0), T (TCP pose there). z: TCP height above the ground, one number, [n] or None (free). Limits of the joints and elbow motors kept."""
    g = generator(seed, r.device)
    s = slides(cond, n, g, r.device, r.dtype) if s is None else s
    q = r.lo + torch.rand(n, 5, generator=g, device=r.device, dtype=r.dtype) * (r.hi - r.lo) if q0 is None else q0.clone()
    W = r.stand(torch.zeros(n, 3, device=r.device, dtype=r.dtype), s)
    a, m = 2 * math.pi * torch.rand(n, generator=g, device=r.device, dtype=r.dtype), math.radians(tol) * torch.rand(n, generator=g, device=r.device, dtype=r.dtype).sqrt() * .98
    want = torch.stack((torch.sin(m) * torch.cos(a), torch.sin(m) * torch.sin(a), -torch.cos(m)), -1)      # z axis of the gripper in the world
    zd = None if z is None else torch.as_tensor(z, device=r.device, dtype=r.dtype).expand(n)
    I = 1e-4 * torch.eye(5, device=r.device, dtype=r.dtype)
    for _ in range(steps):
        T, J = r.arm(q, True)
        R = W[:, :3, :3]
        x = (R @ T[:, :3, 2:3])[..., 0]
        e = torch.linalg.cross(x, want)                                     # rotation (world) still to be made, sin long
        back = (x * want).sum(-1) < 0
        e = torch.where(back[:, None], torch.nn.functional.normalize(e + 1e-6, dim=-1), e)
        Jw = R @ J[:, 3:]
        A, b = Jw - want[:, :, None] @ (want[:, None] @ Jw), e              # turning about the axis itself does not count
        if zd is not None:
            p = (W @ T)[:, 2, 3]
            A, b = torch.cat((A, (R @ J[:, :3])[:, 2:3] / .3), 1), torch.cat((b, ((zd - p) / .3)[:, None]), 1)
        d = torch.linalg.solve(A.transpose(1, 2) @ A + I, (A.transpose(1, 2) @ b[..., None])[..., 0])
        q = (q + d * (.6 / d.norm(dim=-1).clamp_min(.6))[:, None])
        q[:, [0, 3, 4]] = torch.atan2(torch.sin(q[:, [0, 3, 4]]), torch.cos(q[:, [0, 3, 4]]))
        q = q.clamp(r.lo, r.hi)
    T = W @ r.arm(q)
    ok = (tilt(T[:, :3, :3])[0] <= math.radians(tol) + 1e-3) & r.valid(q)
    if zd is not None:
        ok &= (T[:, 2, 3] - zd).abs() < 1e-3
    out = q[ok], s[ok], W[ok], T[ok]
    return (*out, ok.nonzero()[:, 0]) if index else out


def ground_clearance(S, W, chunk=8192):
    """Lowest point of the chassis and the lidar above the ground [N] (wheels, slides and caster are meant to be near it)."""
    if not hasattr(S, 'belly'):
        x, l = S.points['chassis'], S.label['chassis']
        r = S.r
        out = [r.links.index(n) for n in r.links if n.startswith('Caster')]
        S.belly = x[~torch.isin(l, torch.tensor(out, device=l.device))]
    return torch.cat([(S.belly @ W[i:i + chunk, 2, :3, None])[..., 0].amin(1) + W[i:i + chunk, 2, 3] for i in range(0, len(W), chunk)])
