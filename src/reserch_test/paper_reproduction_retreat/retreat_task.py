"""Device-local geometry and C + retreat task transition."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class RetreatConfig:
    distance: float = .75
    clearance: float = .20
    weight: float = 5.
    bonus: float = 10.
    gamma: float = .99

    def __post_init__(self):
        import math
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError('Retreat parameters must be finite')
        if min(self.distance,self.clearance) <= 0 or min(self.weight,self.bonus) < 0 or not 0 < self.gamma <= 1:
            raise ValueError('Invalid retreat configuration')


def clearance_to_table(parts, table):
    """Euclidean separation of convex polygons, 0 for touching or overlap.

    parts [..., K, V, 2], table [..., V, 2]. All polygons use world axes.
    """
    from tensor_physics import polygons_overlap
    table = table.unsqueeze(-3)
    touching = polygons_overlap(parts, table)

    def vertex_edges(vertices, polygon):
        edge = polygon.roll(-1,dims=-2) - polygon
        diff = vertices.unsqueeze(-2) - polygon.unsqueeze(-3)
        edge = edge.unsqueeze(-3)
        along = (diff*edge).sum(-1) / edge.square().sum(-1).clamp_min(torch.finfo(edge.dtype).tiny)
        return (diff-along.clamp(0,1).unsqueeze(-1)*edge).square().sum(-1).amin(dim=(-1,-2))

    distance = torch.minimum(vertex_edges(parts,table),vertex_edges(table,parts)).sqrt()
    return torch.where(touching, 0., distance).amin(-1)


def potential(distance, clearance, cfg):
    return torch.minimum((distance/cfg.distance).clamp(0,1), (clearance/cfg.clearance).clamp(0,1))


def transition(base_xy, grasp_xy, clearance, held, phase, unsafe, timeout, phi_prev, cfg):
    displacement = torch.linalg.vector_norm(base_xy-grasp_xy, dim=-1)
    lost = phase & ~held
    success = phase & held & ~unsafe & (displacement >= cfg.distance) & (clearance >= cfg.clearance)
    terminated = unsafe | lost | success
    truncated = timeout & ~terminated
    phi = potential(displacement, clearance, cfg)
    next_phi = torch.where(terminated,0.,phi)
    shaping = torch.where(phase, cfg.weight*(cfg.gamma*next_phi-phi_prev), 0.)
    return displacement, success, terminated, truncated, shaping, cfg.bonus*success, next_phi
