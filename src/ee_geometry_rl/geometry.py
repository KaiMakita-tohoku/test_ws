"""Simple geometry of a planned motion against the board: rear of the gripper, depth, going backwards. All samples at 0.01 s that belong to the motion, whatever becomes of the grasp. Only the map (centre, yaw, size of the board) and the plan."""
import torch

from . import config as K


def local(q, s):
    """Level places [N, T, 2] in the frame of the board."""
    c, n = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    d = q - s['centre'][:, None]
    return torch.stack((c * d[..., 0] + n * d[..., 1], -n * d[..., 0] + c * d[..., 1]), -1)


def board(q, s):
    """q [N, T, 2] -> signed distance to the outline (outside > 0), outward normal n (frame of the board, |n| <= 1).
    n: each of the four edges pushes outwards with softplus(signed distance to it / BLEND); one formula inside and outside. Far outside it is the direction from the nearest point (diagonal at a corner), inside that of the nearest edge; it turns within some cm where the nearest edge changes.
    Midway between two opposite edges they cancel: n and with it the cost go to 0, there is no `outside` there. No division by 0, no jump."""
    l, h = local(q, s), s['half'][:, None]
    e = l.abs() - h
    d = e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)
    if K.NORMAL == 'nearest':                                                # unit normal of the nearest edge inside, from the nearest point outside. Equal distances: the edge across x before that across y, + before -
        sign, out = torch.where(l >= 0, 1., -1.), e.clamp_min(0)
        x = (e[..., 0] >= e[..., 1] - 1e-6)[..., None]
        near = torch.where(torch.cat((x, ~x), -1), sign, 0.)
        return d, torch.where((d > 1e-6)[..., None], sign * out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6), near)
    a, b = (torch.nn.functional.softplus(x / K.BLEND) for x in (l - h, -l - h))
    m = a - b
    return d, m / torch.maximum(m.norm(dim=-1, keepdim=True), .5 * (a + b).sum(-1, keepdim=True)).clamp_min(1e-30)


def costs(plan, s, near=None, spare=None):
    """-> dict of [N]: rear (s), deep (s), back (m), by section, and what is reported besides."""
    near, spare = K.NEAR if near is None else near, K.SPARE if spare is None else spare
    p, v = plan['R'][0], plan['R'][1]
    T = torch.arange(p.shape[1], device=p.device)[None]
    on = (T < plan['ticks'][:, None]).float()
    d, n = board(p[..., :2], s)
    f = torch.stack((torch.cos(p[..., 3]), torch.sin(p[..., 3])), -1)
    c, z = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    fl = torch.stack((c * f[..., 0] + z * f[..., 1], -z * f[..., 0] + c * f[..., 1]), -1)
    inward = (fl * n).sum(-1)                                                # f . n: > 0 the fingers point out of the board, the rear lies over it
    w = (1 - d.clamp_min(0) / near).clamp(0, 1)
    dobj = board(s['obj'][:, None, :2], s)[0]
    hobj = (-dobj).clamp_min(0)
    rear = w * inward.clamp_min(0).square() * on
    deep = (((-d).clamp_min(0) - hobj - spare).clamp_min(0) / .1).square() * on
    vf = (v[..., :2] * f).sum(-1)
    back = (-vf).clamp_min(0) * on
    t, I = (T + 1) * K.DT, lambda x: x.sum(1) * K.DT
    tg = plan['tg'][:, None]
    sec = dict(approach=t < tg - .3, grasp=(t >= tg - .3) & (t <= tg + .3), leaving=t > tg + .3)
    o = dict(rear=I(rear), deep=I(deep), back=I(back)) | {f'{k}_{q}': I(x * m) for k, x in dict(rear=rear, deep=deep, back=back).items() for q, m in sec.items()}
    over = (d < 0) & (on > 0)
    step = v[..., :2].norm(dim=-1) * K.DT
    return o | dict(weak_normal=I(((d < 0) & (n.norm(dim=-1) < .9)).float() * on), over=I((d < 0).float() * on), rear_seconds=I(((d < .1) & (inward > .5)).float() * on), rear_angle=torch.where(on * (d < K.NEAR) > 0, inward, -1.).amax(1).clamp(-1, 1), back_seconds=I((back > 1e-3).float()), back_peak=back.amax(1), depth=((-d).clamp_min(0) * on).amax(1), object_depth=hobj[:, 0],
                    over_before=(step * (over & (t <= tg))).sum(1), over_behind=(step * (over & (t > tg))).sum(1), crossing=(step * (over & (t <= tg))).sum(1) > hobj[:, 0] + .15)
