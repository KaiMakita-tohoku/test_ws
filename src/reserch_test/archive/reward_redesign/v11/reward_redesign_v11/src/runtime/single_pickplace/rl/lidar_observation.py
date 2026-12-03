"""Noise-free planar ray sensor and a shared range-scan contract (no ROS imports)."""
from dataclasses import dataclass

import numpy as np


RAY_COUNT = 36
MAX_RANGE = 5.0
# Counterclockwise about body +Z: 0=front(+X), 9=left(+Y), 18=rear, 27=right.
RAY_ANGLES = np.arange(RAY_COUNT, dtype=float) * (2 * np.pi / RAY_COUNT)
RAY_ANGLES.setflags(write=False)


@dataclass(frozen=True)
class LidarScan:
    ranges: np.ndarray
    stamp: float
    frame_id: str = 'base_link'
    health: str = 'ok'
    detail: str = ''

    def __post_init__(self):
        ranges = np.asarray(self.ranges, dtype=np.float32).copy()
        if ranges.shape != (RAY_COUNT,) or not np.isfinite(ranges).all() or np.any(
                (ranges < 0) | (ranges > MAX_RANGE)) or not np.isfinite(self.stamp):
            raise ValueError('scan requires 36 finite ranges in [0,5] m and a finite timestamp')
        ranges.setflags(write=False)
        object.__setattr__(self, 'ranges', ranges)

    @property
    def valid(self):
        return self.health == 'ok' and self.frame_id == 'base_link'

    @classmethod
    def invalid(cls, stamp, health, detail=''):
        # Zero is a diagnostic placeholder, never interpreted as a healthy scan.
        return cls(np.zeros(RAY_COUNT), float(stamp), health=health, detail=detail)


def ray_box_distance(origin, direction, lower, upper, max_range=MAX_RANGE):
    """Slab intersection, including tangency and an origin inside the rectangle."""
    enter, leave = 0., float(max_range)
    for coordinate, component, low, high in zip(origin, direction, lower, upper):
        if abs(component) < 1e-12:
            if coordinate < low or coordinate > high:
                return float(max_range)
        else:
            a, b = (low - coordinate) / component, (high - coordinate) / component
            enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
            if enter > leave:
                return float(max_range)
    return float(np.clip(enter, 0, max_range))


class PlanarLidar:
    """Ray origin is base_link. Only supplied obstacles, not goals/objects, reflect."""
    def scan(self, pose, obstacles, stamp):
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('finite (x,y,yaw) pose required')
        ranges = np.full(RAY_COUNT, MAX_RANGE)
        for obstacle in obstacles:
            origin = obstacle.to_local(pose[:2])
            relative_angles = pose[2] + RAY_ANGLES - obstacle.pose[2]
            half = np.asarray(obstacle.size) / 2
            for index, angle in enumerate(relative_angles):
                ranges[index] = min(ranges[index], ray_box_distance(
                    origin, (np.cos(angle), np.sin(angle)), -half, half))
        return LidarScan(ranges, float(stamp))
