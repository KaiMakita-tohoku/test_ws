"""The field: how likely is a grasp at (diameter, pitch, al, speed)? A table of physical trials with linear interpolation between tested values; NaN outside of the tested range or where a neighbour was not tested. No network."""
import torch

from . import HERE

TABLE = HERE / 'cache/field_table.pt'


class Field:
    def __init__(self, file=TABLE, grip='aimed', device='cpu'):
        z = torch.load(file, map_location=device, weights_only=False)
        self.axes = [torch.tensor(z['axes'][k], device=device, dtype=torch.float32) for k in ('diameter', 'pitch', 'al', 'speed')]
        self.p, self.n = z['p'][grip].to(device), z['n'][grip].to(device)

    def __call__(self, diameter, pitch, al, speed):
        """grip: aimed (slanting ways with their own aim), v040 (TCP through the object), old. mm, deg, deg (any, wrapped), m/s: tensors of one shape -> success rate."""
        al = torch.remainder(al + 180., 360.) - 180.
        x, out, ok = (diameter, pitch, al, speed), 0., torch.ones_like(pitch, dtype=torch.bool)
        ix = []
        for v, g in zip(x, self.axes):
            ok &= (v >= g[0] - 1e-6) & (v <= g[-1] + 1e-6)
            i = (torch.searchsorted(g, v.contiguous().clamp(g[0], g[-1]), right=True) - 1).clamp(0, len(g) - 2)
            ix.append((i, ((v - g[i]) / (g[i + 1] - g[i])).clamp(0, 1)))
        for c in range(16):
            w, k = 1., []
            for a, (i, u) in enumerate(ix):
                b = c >> a & 1
                w, k = w * (u if b else 1 - u), k + [i + b]
            q = self.p[tuple(k)]
            out = out + torch.where(w > 1e-6, w * q, torch.zeros_like(q))    # NaN of a corner that counts stays NaN
        return torch.where(ok, out, torch.full_like(out, torch.nan))


def cost(p, want=.9):
    """Proposal for a later reward: nothing where a grasp is likely enough, growing to 1 where it never works. Not used anywhere yet."""
    return ((want - p) / want).clamp_min(0).square()


class Fine:
    """The fine map of fine.py (1 deg steps, smoothed): linear between angles, speeds and diameters; NaN outside of the tested range. `error`: standard error of the estimate."""

    def __init__(self, file=None, device='cpu'):
        z = torch.load(file or HERE / 'cache/fine_map.pt', map_location=device, weights_only=False)
        self.axes = [torch.tensor(z['axes'][k], device=device, dtype=torch.float32) for k in ('diameter', 'speed', 'pitch', 'al')]
        self.p, self.e, self.aim = z['p'].to(device), z['error'].to(device), z['aim']

    def __call__(self, diameter, pitch, al, speed, error=False):
        al = torch.remainder(al + 180., 360.) - 180.
        T, out, ok, ix = self.e if error else self.p, 0., torch.ones_like(pitch, dtype=torch.bool), []
        for v, g in zip((diameter, speed, pitch, al), self.axes):
            ok &= (v >= g[0] - 1e-6) & (v <= g[-1] + 1e-6)
            i = (torch.searchsorted(g, v.contiguous().clamp(g[0], g[-1]), right=True) - 1).clamp(0, len(g) - 2)
            ix.append((i, ((v - g[i]) / (g[i + 1] - g[i])).clamp(0, 1)))
        for c in range(16):
            w, k = 1., []
            for a, (i, u) in enumerate(ix):
                b = c >> a & 1
                w, k = w * (u if b else 1 - u), k + [i + b]
            out = out + w * T[tuple(k)]
        return torch.where(ok, out, torch.full_like(out, torch.nan))
