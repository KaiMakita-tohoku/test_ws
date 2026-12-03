"""Conservative XY configuration-space occupancy and goal-rooted Dijkstra field.

This geometric field ignores heading/forward-only curvature. Its provider API
accepts poses so a future SE(2) planner can replace it without changing reward code.
"""
import argparse
import heapq
from pathlib import Path
from typing import Protocol

import numpy as np

from ..mobile_manipulator_2d import HOME_SLIDE, MobileManipulator2D


class PathDistanceProvider(Protocol):
    def distance(self, pose): ...
    def defined(self, pose): ...
    def direction(self, pose): ...
    def reference_path(self, pose): ...
    def describe(self): ...


class GridDistanceField:
    def __init__(self, table, goal_xy, bounds, robot_radius, resolution=.1, safety_margin=.05):
        if not np.isfinite([*goal_xy, *bounds, robot_radius, resolution, safety_margin]).all() or (
                resolution <= 0 or robot_radius <= 0 or safety_margin < 0):
            raise ValueError('invalid grid parameters')
        xmin, xmax, ymin, ymax = bounds
        if min(xmax - xmin, ymax - ymin) <= 0:
            raise ValueError('grid bounds must be increasing')
        self.resolution = float(resolution)
        self.table = table
        self.goal = np.asarray(goal_xy, dtype=float)
        self.origin = np.floor(np.array([xmin, ymin]) / resolution) * resolution
        count = np.ceil((np.array([xmax, ymax]) - self.origin) / resolution).astype(int)
        if int(count[0]) * int(count[1]) > 200000:
            raise ValueError('grid exceeds 200000 cells; enlarge the resolution or reduce bounds')
        self.xs = self.origin[0] + (np.arange(count[0]) + .5) * resolution
        self.ys = self.origin[1] + (np.arange(count[1]) + .5) * resolution
        self.robot_radius, self.safety_margin = float(robot_radius), float(safety_margin)
        # Every orientation of every chassis/tyre vertex fits in this circle.
        # Extra half-cell diagonal makes entire free cells safe, not just centres.
        self.inflation_radius = robot_radius + safety_margin + resolution / np.sqrt(2)
        xx, yy = np.meshgrid(self.xs, self.ys)
        centres = np.column_stack([xx.ravel(), yy.ravel()])
        local = table.to_local(centres)
        beyond = np.maximum(np.abs(local) - np.asarray(table.size) / 2, 0.)
        self.occupied = (np.linalg.norm(beyond, axis=1) <= self.inflation_radius).reshape(xx.shape)
        self.values = np.full(xx.shape, np.inf)
        self.parents = np.full((*xx.shape, 2), -1, dtype=int)
        self.goal_cell = self.cell(self.goal)
        if self.goal_cell is not None and not self.occupied[self.goal_cell]:
            self._dijkstra()
        finite = self.values[np.isfinite(self.values)]
        diagonal = float(np.linalg.norm(count * resolution))
        self.undefined_value = float((finite.max() if len(finite) else 0.) + 2 * diagonal + resolution)

    def cell(self, pose):
        xy = np.asarray(pose, dtype=float)[:2]
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('finite XY or XY-yaw pose required')
        x, y = np.floor((xy - self.origin) / self.resolution).astype(int)
        return (int(y), int(x)) if 0 <= y < len(self.ys) and 0 <= x < len(self.xs) else None

    def centre(self, cell):
        y, x = cell
        return np.array([self.xs[x], self.ys[y]])

    def _neighbors(self, cell):
        y, x = cell
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < len(self.ys) and 0 <= nx < len(self.xs)) or self.occupied[ny, nx]:
                continue
            if dy and dx and (self.occupied[y, nx] or self.occupied[ny, x]):
                continue  # No diagonal corner cutting through occupied cells.
            yield (ny, nx), self.resolution * np.hypot(dx, dy)

    def _dijkstra(self):
        seed = self.goal_cell
        self.values[seed] = np.linalg.norm(self.centre(seed) - self.goal)
        queue = [(self.values[seed], *seed)]
        while queue:
            distance, y, x = heapq.heappop(queue)
            if distance > self.values[y, x]:
                continue
            for neighbor, cost in self._neighbors((y, x)):
                candidate = distance + cost
                if candidate < self.values[neighbor] - 1e-12:
                    self.values[neighbor] = candidate
                    self.parents[neighbor] = (y, x)
                    heapq.heappush(queue, (candidate, *neighbor))

    def defined(self, pose):
        cell = self.cell(pose)
        return cell is not None and bool(np.isfinite(self.values[cell]))

    def _best_connection(self, pose):
        xy = np.asarray(pose, dtype=float)[:2]
        cell = self.cell(xy)
        if cell is None or not np.isfinite(self.values[cell]):
            return None
        candidates = [cell, *(neighbor for neighbor, _ in self._neighbors(cell)
                               if np.isfinite(self.values[neighbor]))]
        # Connections cross only the current and verified adjacent free cells.
        # Min of path-length cones avoids a false minimum at every cell centre.
        options = [(self.values[c] + np.linalg.norm(self.centre(c) - xy), self.centre(c), c)
                   for c in candidates]
        if self.goal_cell in candidates:
            options.append((np.linalg.norm(self.goal - xy), self.goal, self.goal_cell))
        return min(options, key=lambda item: item[0])

    def distance(self, pose):
        connection = self._best_connection(pose)
        return float(connection[0]) if connection is not None else self.undefined_value

    def direction(self, pose):
        connection = self._best_connection(pose)
        if connection is None:
            return np.zeros(2)
        _, target, cell = connection
        delta = target - np.asarray(pose)[:2]
        if np.linalg.norm(delta) < 1e-10 and cell != self.goal_cell:
            target = self.centre(tuple(self.parents[cell]))
            delta = target - np.asarray(pose)[:2]
        length = np.linalg.norm(delta)
        return delta / length if length > 1e-10 else np.zeros(2)

    def reference_path(self, pose):
        connection = self._best_connection(pose)
        if connection is None:
            raise ValueError('start is occupied, out of bounds or disconnected in the conservative grid')
        _, point, cell = connection
        result = [np.asarray(pose, dtype=float)[:2].copy(), point.copy()]
        for _ in range(self.values.size):
            if cell == self.goal_cell:
                result.append(self.goal.copy())
                return np.array(result)
            cell = tuple(self.parents[cell])
            result.append(self.centre(cell))
        raise RuntimeError('distance-field parent chain is cyclic')

    def describe(self):
        return {'method': '8_neighbor_goal_dijkstra_no_corner_cutting',
                'reference_frame': 'base_link', 'resolution_m': self.resolution,
                'robot_all_yaw_radius_m': self.robot_radius, 'safety_margin_m': self.safety_margin,
                'inflation_with_cell_diagonal_m': self.inflation_radius,
                'undefined_distance_m': self.undefined_value,
                'shape_yx': list(self.values.shape),
                'heading_and_forward_curvature_considered': False}


def build_distance_field(config, scene, start_pose):
    robot = MobileManipulator2D()
    robot.set_state((0, 0, 0), {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
    vertices = np.vstack(list(robot.collision_footprints().values()))
    radius = float(np.linalg.norm(vertices, axis=1).max())
    points = np.vstack([np.asarray(start_pose)[:2], scene.goal.pose[:2], scene.table.polygon()])
    lower = points.min(axis=0) - config.distance_grid_padding
    upper = points.max(axis=0) + config.distance_grid_padding
    return GridDistanceField(scene.table, scene.goal.pose[:2],
                              (lower[0], upper[0], lower[1], upper[1]), radius,
                              config.distance_grid_resolution, config.distance_safety_margin)


def plot_distance_field(field, start_pose, output=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    figure, axes = plt.subplots(figsize=(9, 6))
    values = np.ma.masked_invalid(field.values)
    image = axes.pcolormesh(field.xs, field.ys, values, shading='nearest', cmap='viridis')
    figure.colorbar(image, ax=axes, label='Geometric goal distance [m]')
    axes.contour(field.xs, field.ys, field.occupied.astype(float), levels=[.5], colors='red')
    axes.add_patch(Polygon(field.table.polygon(), facecolor='#c6ad86', edgecolor='black'))
    if field.defined(start_pose):
        path = field.reference_path(start_pose)
        axes.plot(*path.T, color='white', lw=2, label='Grid reference (not a drive command)')
    axes.plot(*np.asarray(start_pose)[:2], 'o', color='cyan', label='Start')
    axes.plot(*field.goal, '*', color='orange', ms=12, label='Goal')
    axes.set(aspect='equal', xlabel='World base_link x [m]', ylabel='World base_link y [m]',
             title='Body + tyre conservative distance field / red: occupied boundary')
    axes.legend(fontsize=8)
    figure.tight_layout()
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=140)
    if show:
        plt.show()
    else:
        plt.close(figure)
    return figure


def main(argv=None):
    from ..manipulator_environment import Scene
    from .configs import DEFAULT_TRAINING_CONFIG, load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_TRAINING_CONFIG))
    parser.add_argument('--output', required=True)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    config, _, data = load_config(args.config)
    scene = Scene.from_dict(data['scene'])
    field = build_distance_field(config, scene, config.start_pose)
    if not field.defined(config.start_pose) or not field.defined(scene.goal.pose):
        raise ValueError('nominal start/goal is not reachable in conservative distance grid')
    plot_distance_field(field, config.start_pose, args.output, args.show)
    print(field.describe())


if __name__ == '__main__':
    main()
