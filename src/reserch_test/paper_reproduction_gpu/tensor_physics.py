"""Device-local arm command conversion. Certification stays in the reference simulator."""
import torch


def relative_position_command(kin, q, local_yaw, action):
    """Match the reference's clipped central differences and damped least squares."""
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    hi = (q[:, None] + eye * 1e-5).clamp(kin.u_lower, kin.u_upper)
    lo = (q[:, None] - eye * 1e-5).clamp(kin.u_lower, kin.u_upper)
    samples, valid = kin.constrained_angles(torch.stack((hi, lo)))
    xy = kin(samples.nan_to_num())[1][..., :2]
    delta_xy = (xy[0] - xy[1]) / (hi - lo).diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)[..., None]
    jac = torch.where(valid.all(0)[..., None], delta_xy, 0).transpose(-1, -2)
    x, y = action[:, 2:4].unbind(-1)
    c, s = local_yaw.cos(), local_yaw.sin()
    delta = torch.stack((c*x - s*y, s*x + c*y), dim=-1) * .04
    regularizer = .045**2 * torch.eye(2, dtype=q.dtype, device=q.device)
    solved, _ = torch.linalg.solve_ex(jac @ jac.mT + regularizer, delta[..., None])
    target = (q + (jac.mT @ solved).squeeze(-1)).clamp(kin.u_lower, kin.u_upper)
    return torch.cat((action[:, :2], 2*(target-kin.u_lower)/(kin.u_upper-kin.u_lower)-1), dim=-1)


def rotate(angle, vector):
    x, y = vector.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x - s*y, s*x + c*y), dim=-1)


def drive_predict(pose, wheels, speed, omega, dt, axle_offset, heading_offset, track, signs, radius):
    """Exact held-input circular arc, including the URDF root-to-axle offset."""
    yaw = pose[..., 2]
    turn = omega * dt
    distance = speed * dt * torch.sinc(turn / (2*torch.pi))
    heading = yaw + heading_offset + turn / 2
    displacement = distance[..., None] * torch.stack((heading.cos(), heading.sin()), dim=-1)
    new_yaw = yaw + turn
    xy = pose[..., :2] + rotate(yaw, axle_offset) + displacement - rotate(new_yaw, axle_offset)
    sides = torch.stack((speed - omega*track/2, speed + omega*track/2), dim=-1)
    return torch.cat((xy, new_yaw[..., None]), dim=-1), wheels + signs * sides * (dt/radius)


def quintic(position, velocity, accel, goal, duration):
    """Reference quintic construction, broadcasting over lane/candidate axes."""
    horizon = duration[..., None]
    linear = velocity * horizon
    quadratic = accel * horizon.square() / 2
    rhs = torch.stack((goal-(position+linear+quadratic),
                       -linear-2*quadratic, -2*quadratic),dim=-2)
    system = position.new_tensor(((1.,1.,1.),(3.,4.,5.),(6.,12.,20.)))
    tail, _ = torch.linalg.solve_ex(system,rhs)
    return torch.cat((torch.stack((position,linear,quadratic),dim=-2),tail),dim=-2)


def quintic_at(coefficients, duration, time):
    """Evaluate state at time. Outputs alone cannot certify an interval."""
    x = (time / duration).clamp(0,1)[...,None]
    c = coefficients.unbind(-2)
    return (
        sum(c[i]*x**i for i in range(6)),
        sum(i*c[i]*x**(i-1) for i in range(1,6))/duration[...,None],
        sum(i*(i-1)*c[i]*x**(i-2) for i in range(2,6))/duration[...,None].square(),
    )


def polygons_overlap(first, second):
    """Batched convex SAT with the reference's unnormalised axes and tolerance."""
    p_edge = first.roll(-1, dims=-2) - first
    q_edge = second.roll(-1, dims=-2) - second
    batch_shape = torch.broadcast_shapes(first.shape[:-2],second.shape[:-2])
    edges = torch.cat((p_edge.expand(*batch_shape,*p_edge.shape[-2:]),
                       q_edge.expand(*batch_shape,*q_edge.shape[-2:])),dim=-2)
    axes = torch.stack((-edges[...,1],edges[...,0]),dim=-1)
    p = first @ axes.mT
    q = second @ axes.mT
    gap = (p.amax(-2) < q.amin(-2)-1e-12) | (q.amax(-2) < p.amin(-2)-1e-12)
    return ~gap.any(-1)
