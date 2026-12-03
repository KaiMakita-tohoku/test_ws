"""Gym adapter for legacy navigation, passage and whole-body tasks; plotting is lazy."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .task_d_core import create_task_core


class BaseTrajectoryEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 10}

    def __init__(self, config=None, scene=None, render_mode=None):
        super().__init__()
        if render_mode not in (None, *self.metadata['render_modes']):
            raise ValueError('unsupported render_mode')
        self.render_mode = render_mode
        self.core = create_task_core(config, scene)
        whole_body=self.core.config.observation_mode=='whole_body_v1'
        joint_task=self.core.config.observation_mode.startswith('joint_camera_')
        self.action_space = spaces.Box(-1., 1., shape=(self.core.action_dimension if joint_task else 6 if whole_body else 2,), dtype=np.float32)
        if whole_body or joint_task:
            self.observation_space=spaces.Box(-np.inf,np.inf,shape=(len(self.core.observation_names),),dtype=np.float32)
        elif self.core.config.observation_mode in ('lidar44','passage44_v1'):
            c = self.core.config
            low = np.array([-np.inf, -np.inf, -1, -1, 0, -c.max_yaw_rate, -1, -1, *([0] * 36)], dtype=np.float32)
            high = np.array([np.inf, np.inf, 1, 1, c.max_speed, c.max_yaw_rate, 1, 1, *([5] * 36)], dtype=np.float32)
            self.observation_space = spaces.Box(low, high, dtype=np.float32)
        else:
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(12,), dtype=np.float32)
        self._figure = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        observation, info = self.core.reset(seed, options, rng=self.np_random)
        if self.render_mode == 'human':
            self.render()
        return observation, info

    def step(self, action):
        transition = self.core.step(action)
        if self.render_mode == 'human':
            self.render()
        return transition

    def render(self):
        if self.render_mode is None:
            return None
        if self.core.config.observation_mode.startswith('joint_camera_'):
            from .whole_body.joint_view import render_core
            return render_core(self)
        if self.core.config.observation_mode=='whole_body_v1':
            from .whole_body.view import render_core
            return render_core(self)
        if self.core.config.observation_mode=='passage44_v1':
            from .passage_view import render_core
            return render_core(self)
        if self.core._needs_reset and not hasattr(self.core, 'last_info'):
            raise RuntimeError('reset before rendering')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon
        if self._figure is None:
            self._figure, self._axes = plt.subplots(figsize=(8, 6))
        ax = self._axes
        ax.clear()
        c = self.core
        for body, color, label in ((c.scene.table, '#c6ad86', 'Table'),
                                   (c.scene.object, '#df8c30', 'Object'),
                                   (c.scene.goal, '#88bd86', 'Goal')):
            if label == 'Table' and not c.scene.table_enabled:
                continue
            ax.add_patch(Polygon(body.polygon(), facecolor=color, alpha=.7))
            ax.text(*body.pose[:2], label, fontsize=8)
        for name, polygon in c.robot.collision_footprints().items():
            ax.add_patch(Polygon(polygon, facecolor='#8ca5c4' if name == 'Chasis_Link' else '#263238'))
        links = ('Arm_Base_Link', 'Shoulder_Bend_Link', 'Elbow_Bend_Link',
                 'Elbow_Twist_Link', 'Wrist_Twist_Link', 'Gripper_Base_Link')
        arm = np.array([c.robot.point(name)[:2] for name in links])
        ax.plot(*arm.T, '-o', color='#186c8d', markersize=3)
        history = np.array(c.pose_history)
        ax.plot(history[:, 0], history[:, 1], '--', color='#587a99')
        if c.config.observation_mode == 'lidar44':
            from .lidar_observation import RAY_ANGLES
            scan = c.sensor_scan()
            angles = c.robot.base_pose[2] + RAY_ANGLES
            origin = c.robot.base_pose[:2]
            ends = origin + scan.ranges[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
            for end in ends:
                ax.plot([origin[0], end[0]], [origin[1], end[1]], color='#999999', alpha=.25, lw=.6)
            direction = c.distance_field.direction(c.robot.base_pose)
            ax.arrow(*origin, *(direction * .3), color='#3264b4', width=.01)
        points = np.vstack([history[:, :2], c.scene.table.polygon(), c.scene.goal.polygon()])
        ax.set(xlim=(points[:, 0].min() - .8, points[:, 0].max() + .8),
               ylim=(points[:, 1].min() - .8, points[:, 1].max() + .8),
               aspect='equal', xlabel='x [m]', ylabel='y [m]',
               title=f'Task 1: {c.drive.time:.1f} s / {c.last_info["termination_reason"]}')
        self._figure.canvas.draw()
        if self.render_mode == 'rgb_array':
            return np.asarray(self._figure.canvas.buffer_rgba())[:, :, :3].copy()
        plt.show(block=False)
        plt.pause(.001)
        return None

    def close(self):
        if self._figure is not None:
            import matplotlib.pyplot as plt
            plt.close(self._figure)
            self._figure = None
