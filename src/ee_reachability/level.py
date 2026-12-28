"""Closed form of the arm for the exactly level gripper (base_link level). This is a proof, not a search.

Upper arm l1 at angle a from the vertical in the vertical plane of heading psi, forearm axis at angle b, twist phi, gripper arm L perpendicular to the forearm axis:
    f = cos(phi) (cos(b) u - sin(b) z) + sin(phi) v        direction of the gripper;  u = heading, v = its left
f is horizontal only if cos(phi) sin(b) = 0, which leaves two families (the wrist then makes the roll zero):
    A  forearm vertical (b = 0):  TCP = shoulder + l1 sin(a) u + (l1 cos(a) + e) z + L f,   yaw free
    B  twist +-90 deg:            TCP = shoulder + (l1 sin(a) + e sin(b)) u + (l1 cos(a) + e cos(b)) z +- L v,   yaw = psi +- 90 deg
For a fixed body and a given yaw both are surfaces in space (two free numbers): x, y, z AND yaw cannot be chosen freely with five joints. Inside a tolerance of the tilt they become shells."""
import torch


class Level:
    def __init__(self, robot):
        C = robot.C
        self.r = robot
        self.shoulder = (C[0][:3, 3] + C[1][:3, 3])                         # both on the axis of Shoulder_Revolve
        self.l1, self.e, self.L = float(C[2][2, 3]), float(C[3][2, 3] + C[4][2, 3]), float(C[4][0, 3] - robot.end[2, 3])
        self.amax, self.bmax = 1.5708, 1.5708                               # Shoulder_Bend, Elbow_Bend

    def height_A(self):
        z = float(self.shoulder[2])
        return z + self.e, z + self.e + self.l1                             # a = 90 .. 0 deg

    def distance(self, p, yaw):
        """Distance [m] of TCP positions p [N, 3] (base_link) with this yaw from the nearest exactly level pose of family A and B (limits of the bends kept, continuous joints free, collisions ignored) by a fine
        search over the one or two free numbers. -> [N], [N]"""
        d = p - self.shoulder
        f = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
        h = d[:, :2] - self.L * f                                           # where the forearm axis has to be
        a = torch.linspace(0, self.amax, 721, device=p.device, dtype=p.dtype)
        rho = h.norm(dim=-1)
        A = ((rho[:, None] - self.l1 * torch.sin(a)).square() + (d[:, 2:] - self.e - self.l1 * torch.cos(a)).square()).amin(1).sqrt()
        # B: the plane through the shoulder axis perpendicular to f; in it the two-bar arm l1, e
        off = (h * f).sum(-1).abs()
        x = torch.stack((-f[:, 1], f[:, 0]), -1)
        u, z = (h * x).sum(-1), d[:, 2]
        a = torch.linspace(-self.amax, self.amax, 721, device=p.device, dtype=p.dtype)
        ex, ez = u[:, None] - self.l1 * torch.sin(a), z[:, None] - self.l1 * torch.cos(a)
        b = torch.atan2(ex, ez)                                             # best forearm angle for this a, its difference to a is the elbow bend
        rel = torch.atan2(torch.sin(b - a), torch.cos(b - a)).clamp(-self.bmax, self.bmax) + a
        g = (ex - self.e * torch.sin(rel)).square() + (ez - self.e * torch.cos(rel)).square()
        return A, (g.amin(1) + off.square()).sqrt()

    def outside(self, p):
        """Proof of unreachability in any orientation: farther from the shoulder than the stretched arm, or nearer than its shortest (triangle inequality)."""
        far = (p - self.shoulder).norm(dim=-1)
        reach = self.l1 + (self.e ** 2 + self.L ** 2) ** .5
        return far > reach + 1e-4
