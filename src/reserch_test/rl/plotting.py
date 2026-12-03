"""Optional static navigation plots, independent of policy loading and arm IK."""
from pathlib import Path

import numpy as np


def plot_trajectories(scene, trajectories, baseline=None, output=None, show=False, lidar_time=None,
                      heading_interval=1.):
    if not np.isfinite(heading_interval) or heading_interval <= 0:
        raise ValueError('heading interval must be positive and finite')
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    figure, axes = plt.subplots(figsize=(11, 6))
    if scene.table_enabled:
        axes.add_patch(Polygon(scene.table.polygon(), facecolor='#c6ad86', edgecolor='#8b7355',
                               alpha=.7, label='Table'))
    axes.add_patch(Polygon(scene.goal.polygon(), facecolor='#88bd86', alpha=.5, label='Goal region'))
    axes.add_patch(Polygon(scene.object.polygon(), facecolor='#df8c30', label='Object'))
    goal = scene.goal.pose
    axes.arrow(goal[0], goal[1], .18 * np.cos(goal[2]), .18 * np.sin(goal[2]),
               width=.008, color='#216e35', length_includes_head=True)
    points = [scene.table.polygon(), scene.goal.polygon()]
    if baseline is not None:
        a = baseline.samples
        axes.plot(a[:, 1], a[:, 2], '--', color='#222222', label='Geometric reference')
        axes.plot(a[0, 1], a[0, 2], 's', color='#222222', markersize=5, label='Reference start')
        points.append(a[:, 1:3])
    if trajectories and 'diagnostics' in trajectories[0].metadata:
        from matplotlib.collections import LineCollection
        from .lidar_observation import RAY_ANGLES
        trajectory = trajectories[0]
        diagnostics = trajectory.metadata['diagnostics']
        times = np.asarray(diagnostics['t'])
        index = len(times) - 1 if lidar_time is None else int(np.argmin(abs(times - lidar_time)))
        pose = trajectory.samples[index, 1:4]
        ranges = np.asarray(diagnostics['lidar_ranges_m'][index])
        angles = pose[2] + RAY_ANGLES
        ends = pose[:2] + ranges[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        segments = np.stack([np.tile(pose[:2], (len(ends), 1)), ends], axis=1)
        axes.add_collection(LineCollection(segments, colors='#777777', alpha=.3, linewidths=.6,
                                           label=f'LiDAR t={times[index]:.1f}s'))
        directions = np.asarray(diagnostics['field_direction_world'])
        states = trajectory.samples[:, 1:4]
        motion = np.vstack([np.diff(states[:, :2], axis=0) / np.diff(times)[:, None], np.zeros(2)])
        selected = np.arange(0, len(states), max(1, len(states) // 12))
        axes.quiver(states[selected, 0], states[selected, 1], directions[selected, 0] * .18,
                     directions[selected, 1] * .18, angles='xy', scale_units='xy', scale=1,
                     color='#3264b4', label='Distance-field direction')
        axes.quiver(states[selected, 0], states[selected, 1],
                     motion[selected, 0] * .4, motion[selected, 1] * .4,
                     angles='xy', scale_units='xy', scale=1, color='#e7791e',
                     label='Actual base_link motion')
    outcomes = {'success': '#168045', 'collision': '#bf3b3b', 'timeout': '#df9a24'}
    for index, trajectory in enumerate(trajectories):
        a = trajectory.samples
        episode = trajectory.metadata.get('episode', {})
        outcome = episode.get('outcome', 'rollout')
        label = f'Episode {index + 1}: {outcome}'
        axes.plot(a[:, 1], a[:, 2], color=outcomes.get(outcome, '#366ab0'), alpha=.75, label=label)
        axes.plot(a[0, 1], a[0, 2], 'o', color='#366ab0', markersize=4)
        axes.plot(a[-1, 1], a[-1, 2], 'x', color=outcomes.get(outcome, '#366ab0'), markersize=6)
        selected = np.unique(np.minimum(np.searchsorted(a[:, 0], np.arange(
            0., trajectory.duration + 1e-9, heading_interval)), len(a) - 1))
        selected = np.unique(np.r_[selected, len(a) - 1])
        axes.quiver(a[selected, 1], a[selected, 2], .14 * np.cos(a[selected, 3]),
                     .14 * np.sin(a[selected, 3]), angles='xy', scale_units='xy', scale=1,
                     color='#333333', alpha=.65, width=.003,
                     label=f'Vehicle yaw every {heading_interval:g}s' if index == 0 else '_nolegend_')
        # Jittered goals, if present, differ from the common nominal goal.
        actual_goal = trajectory.metadata.get('scene', {}).get('goal', {}).get('pose', goal)
        axes.plot(actual_goal[0], actual_goal[1], '+', color='#216e35', markersize=7)
        points.append(a[:, 1:3])
    extent = np.vstack(points)
    axes.set(xlim=(extent[:, 0].min() - .6, extent[:, 0].max() + .6),
             ylim=(extent[:, 1].min() - .6, extent[:, 1].max() + .6),
             aspect='equal', xlabel='World x [m]', ylabel='World y [m]',
             title='Navigation trajectories / table')
    axes.grid(alpha=.2)
    axes.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1.))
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


def plot_diagnostics(trajectory, output, show=False):
    """One short rollout or a completed evaluation: D(t), v/omega, direction cosine."""
    if 'diagnostics' not in trajectory.metadata:
        raise ValueError('diagnostics are only recorded for Task D / lidar44 rollouts')
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = trajectory.metadata['diagnostics']
    time = np.asarray(data['t'])
    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(time, data['path_distance_m'], label='Path distance [m]')
    invalid = ~np.asarray(data['distance_field_valid'], dtype=bool)
    axes[0].scatter(time[invalid], np.asarray(data['path_distance_m'])[invalid], color='red',
                     label='Undefined/occupied field')
    axes[0].legend()
    axes[1].plot(time, data['speed_m_s'], label='v [m/s]')
    axes[1].plot(time, data['yaw_rate_rad_s'], label='omega [rad/s]')
    axes[1].legend()
    direction = np.asarray(data['field_direction_world'])
    motion = np.vstack([np.diff(trajectory.samples[:, 1:3], axis=0) / np.diff(time)[:, None], np.zeros(2)])
    norms = np.linalg.norm(motion, axis=1)
    alignment = np.sum(direction * motion, axis=1) / np.maximum(norms, 1e-12)
    moving = (norms > 1e-5) & ~invalid
    axes[2].plot(time, np.where(moving, alignment, np.nan), label='cos(field, actual base_link motion)')
    axes[2].set(ylim=(-1.1, 1.1), xlabel='Time [s]')
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=.2)
    figure.tight_layout()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    if show:
        plt.show()
    else:
        plt.close(figure)
    return figure
