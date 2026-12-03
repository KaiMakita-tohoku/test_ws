"""Future nonuniform 3D LiDAR -> body-frame obstacle map -> 36 ranges interface.

No ROS, Livox or FAST-LIO code. A caller supplies timestamped TF, complete self
mask geometry, and verified sector coverage from a local map/freespace process.
Coverage is never inferred from the sparse number of returns in a raw cloud.
"""
from dataclasses import dataclass

import numpy as np

from .lidar_observation import LidarScan, MAX_RANGE, RAY_ANGLES, RAY_COUNT


@dataclass(frozen=True)
class PointCloudFrame:
    points: np.ndarray
    stamp: float
    frame_id: str


@dataclass
class LocalObstacleMap:
    occupied: np.ndarray
    resolution: float
    origin_xy: tuple
    coverage: np.ndarray  # Each true sector certifies observed space up to 5 m.
    stamp: float
    frame_id: str = 'base_link'

    def __post_init__(self):
        self.occupied = np.asarray(self.occupied, dtype=bool)
        if self.occupied.ndim != 2 or not np.isfinite([self.resolution, *self.origin_xy, self.stamp]).all() or self.resolution <= 0:
            raise ValueError('invalid local map geometry/timestamp')
        upper = np.asarray(self.origin_xy) + np.asarray(self.occupied.shape[::-1]) * self.resolution
        if np.any(np.asarray(self.origin_xy) > -MAX_RANGE) or np.any(upper < MAX_RANGE - 1e-9):
            raise ValueError('local map must cover the entire +/-5 m sensor domain')


@dataclass
class ProjectionResult:
    scan: LidarScan
    obstacle_map: object = None
    filtered_points: object = None


def points_in_convex_polygon(points_xy, polygon):
    polygon = np.asarray(polygon, dtype=float)
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = points_xy[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * relative[:, :, 1] - edges[None, :, 1] * relative[:, :, 0]
    return np.all(cross >= -1e-10, axis=1) | np.all(cross <= 1e-10, axis=1)


def ranges_from_local_map(local_map):
    """Intersect rays with occupied voxel XY squares, not raw angular point bins."""
    if local_map.frame_id != 'base_link':
        return LidarScan.invalid(local_map.stamp, 'invalid_frame')
    try:
        coverage = np.asarray(local_map.coverage, dtype=float)
    except (TypeError, ValueError):
        return LidarScan.invalid(local_map.stamp, 'insufficient_coverage')
    if coverage.shape != (RAY_COUNT,) or not np.isfinite(coverage).all() or not np.all(coverage == 1):
        return LidarScan.invalid(local_map.stamp, 'insufficient_coverage')
    cells = np.argwhere(local_map.occupied)
    ranges = np.full(RAY_COUNT, MAX_RANGE)
    if len(cells):
        lower = np.asarray(local_map.origin_xy) + cells[:, ::-1] * local_map.resolution
        upper = lower + local_map.resolution
        for index, angle in enumerate(RAY_ANGLES):
            direction = (np.cos(angle), np.sin(angle))
            near, far = np.zeros(len(cells)), np.full(len(cells), MAX_RANGE)
            valid = np.ones(len(cells), dtype=bool)
            for axis, component in enumerate(direction):
                if abs(component) < 1e-12:
                    valid &= (lower[:, axis] <= 0) & (upper[:, axis] >= 0)
                else:
                    a, b = lower[:, axis] / component, upper[:, axis] / component
                    near = np.maximum(near, np.minimum(a, b))
                    far = np.minimum(far, np.maximum(a, b))
            hit = valid & (near <= far)
            if hit.any():
                ranges[index] = near[hit].min()
    return LidarScan(ranges, local_map.stamp)


class PointCloudProjector:
    def __init__(self, self_polygons, resolution=.05, min_height=.08, max_height=1.5,
                 max_age=.2, future_tolerance=.02):
        if not np.isfinite([resolution, min_height, max_height, max_age, future_tolerance]).all() or (
                resolution <= 0 or min_height >= max_height or min(max_age, future_tolerance) < 0):
            raise ValueError('invalid map/filter/timing parameters')
        self.self_polygons = [np.asarray(p, dtype=float) for p in self_polygons]
        if not self.self_polygons or any(p.ndim != 2 or p.shape[1] != 2 or len(p) < 3
                                         or not np.isfinite(p).all() for p in self.self_polygons):
            raise ValueError('body-frame convex self masks are required (include all visible robot links)')
        self.resolution, self.min_height, self.max_height = resolution, min_height, max_height
        self.max_age, self.future_tolerance = max_age, future_tolerance

    def project(self, cloud, now, transform_at, coverage=None):
        """transform_at(source, 'base_link', cloud.stamp) -> rigid 4x4 matrix.

        TF must correspond to the cloud time, not the latest available TF. The
        state used to assemble a policy input must be synchronized to that time.
        Non-ok results require a physical stop request, never a policy call.
        """
        if not np.isfinite(now):
            raise ValueError('now must be finite')
        fail = lambda reason: ProjectionResult(LidarScan.invalid(now, reason))
        if cloud is None:
            return fail('missing_cloud')
        if not np.isfinite(cloud.stamp) or now - cloud.stamp > self.max_age or cloud.stamp - now > self.future_tolerance:
            return fail('stale_or_future_cloud')
        points = np.asarray(cloud.points, dtype=float)
        if not cloud.frame_id or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            return fail('invalid_cloud')
        if len(points) == 0:
            return fail('empty_cloud')
        try:
            transform = np.asarray(transform_at(cloud.frame_id, 'base_link', cloud.stamp), dtype=float)
        except Exception:
            return fail('transform_failed')
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
            return fail('invalid_transform')
        body = points @ transform[:3, :3].T + transform[:3, 3]
        keep = (body[:, 2] > self.min_height) & (body[:, 2] < self.max_height)
        for polygon in self.self_polygons:
            keep &= ~points_in_convex_polygon(body[:, :2], polygon)
        body = body[keep]
        count = int(np.ceil(2 * MAX_RANGE / self.resolution))
        occupied = np.zeros((count, count), dtype=bool)
        indices = np.floor((body[:, :2] + MAX_RANGE) / self.resolution).astype(int)
        inside = ((indices >= 0) & (indices < count)).all(axis=1)
        occupied[indices[inside, 1], indices[inside, 0]] = True
        local_map = LocalObstacleMap(occupied, self.resolution, (-MAX_RANGE, -MAX_RANGE),
                                     np.zeros(RAY_COUNT, dtype=bool) if coverage is None else coverage,
                                     cloud.stamp)
        return ProjectionResult(ranges_from_local_map(local_map), local_map, body)
