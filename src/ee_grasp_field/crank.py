"""One motor, one crank, two fingers: q = f(phi). Travel of one finger q [m] (0 closed), crank angle phi [rad] (0 closed, .938 open), as in urdf_zentai/README.md and scripts/generate_mjcf.py.

  speed   dq = J dphi          force   both fingers together: tau / J, each finger tau / (2 J)  (one motor, never twice)
  motor   CubeMars AK40-10 V3.0 at its output shaft: torque that 24 V can still drive at the speed w, cut at the current limit, minus 0.06 N m of friction"""
import math

import torch

R, ROD, OFF, PHASE = .0375, .030, .020, math.radians(107) - .0847310298183324 - .295847159719896
TRAVEL, OPEN = .034388, .938176902795775
KT, KE, OHM, VOLT, GEAR = .056, 1 / (170 * 2 * math.pi / 60), .978, 24., 10.
RATED, PEAK, W_RATED, W_FREE, FRICTION = 1.3, 4.1, 370 * 2 * math.pi / 60, 435 * 2 * math.pi / 60, .06
ROTOR, CRANK, FINGER = 97.35e-7 * GEAR ** 2, 2.6e-6, .0162780 + .0151774 + .0015839      # kg m2 at the output, kg m2, kg


def x(phi):
    a = PHASE - phi
    return R * torch.cos(a) + (ROD ** 2 - (OFF - R * torch.sin(a)) ** 2).sqrt()


def travel(phi):
    return x(phi) - x(torch.zeros_like(phi))


def slope(phi):
    """dq / dphi [m / rad]."""
    a = PHASE - phi
    h = OFF - R * torch.sin(a)
    return R * torch.sin(a) - h * R * torch.cos(a) / (ROD ** 2 - h ** 2).sqrt()


_phi = torch.linspace(0., OPEN, 512, dtype=torch.float64)
_q, _J = travel(_phi), slope(_phi)


def of_travel(q):
    """Crank angle and J for the travel q (table, linear between)."""
    t = (_q.to(q), _phi.to(q), _J.to(q))
    i = torch.searchsorted(t[0], q.contiguous().clamp(0, float(_q[-1]) - 1e-9), right=True).clamp(1, 511)
    u = ((q - t[0][i - 1]) / (t[0][i] - t[0][i - 1])).clamp(0, 1)
    return tuple(y[i - 1] + u * (y[i] - y[i - 1]) for y in t[1:])


def torque_left(w, limit=RATED):
    """Largest torque in the direction of the motion at the speed w >= 0 [rad/s] (0 beyond the speed that 24 V allow)."""
    return torch.minimum((GEAR * KT * (VOLT - KE * GEAR * w) / OHM).clamp_min(0), limit * torch.ones_like(w))


def force(q, dq, w_ask, kd, limit=RATED):
    """Force on EACH finger [N] (< 0 closes) of a speed loop that asks for the crank speed w_ask (< 0 closes)."""
    _, J = of_travel(q)
    w = dq / J
    tau = kd * (w_ask - w)
    most = torch.where(tau * w > 0, torque_left(w.abs(), limit), limit * torch.ones_like(w))      # against the motion the motor brakes: only the current limit
    tau = torch.minimum(torch.maximum(tau, -most), most)
    drag = FRICTION * torch.tanh(w / .5)
    return (tau - drag) / (2 * J), tau, w


def inertia(q):
    """Mass that the motor and the crank add to each finger [kg]."""
    _, J = of_travel(q)
    return (ROTOR + CRANK) / (2 * J ** 2)


def closing(w_ask=None, v_ask=None, kd=.5, limit=RATED, stop=0., dt=1e-5):
    """No object, no table: open -> travel `stop`. Own integration of the crank. -> time [s], largest finger speed, trace (t, q, dq, tau)"""
    phi, w, t, tr = torch.tensor([OPEN], dtype=torch.float64), torch.zeros(1, dtype=torch.float64), 0., []
    while float(travel(phi)) > stop + 1e-6 and t < 1.:
        J = slope(phi)
        ask = -torch.tensor([w_ask], dtype=torch.float64) if v_ask is None else -v_ask / J
        _, tau, _ = force(travel(phi), w * J, ask, kd, limit)
        I = ROTOR + CRANK + 2 * FINGER * J ** 2
        w = w + dt * (tau - FRICTION * torch.tanh(w / .5)) / I
        phi, t = phi + dt * w, t + dt
        if len(tr) * 1e-4 <= t:
            tr.append((t, float(travel(phi)), float(w * J), float(tau)))
    return t, max(abs(r[2]) for r in tr), tr
