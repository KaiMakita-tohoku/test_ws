"""Optional Matplotlib adapter; imported only by visualization commands."""
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon

from mobile_manipulator_2d import (
    ARM_JOINTS, HOME_SLIDE, DifferentialDrive2D, MobileManipulator2D,
    RobotView, animate_view, load_plotting,
)
from manipulator_environment import Reachability, ReachStatus, table_collisions
if __package__:
    from .rl.lidar_observation import MAX_RANGE, RAY_ANGLES, PlanarLidar
else:
    from rl.lidar_observation import MAX_RANGE, RAY_ANGLES, PlanarLidar


class TrajectoryView(RobotView):
    def __init__(self, trajectory, scene, dt=.1, hand_height_world=None,
                 hand_yaw_world=None, workspace=None, with_controls=True, show_lidar=True):
        trajectory.validate_kinematics()
        self.trajectory, self.scene = trajectory, scene
        self._prepare_lidar(show_lidar)
        self.times = trajectory.times(dt)
        self.rows = np.array([trajectory.sample(float(t)) for t in self.times])
        self.height_world = scene.object.z if hand_height_world is None else hand_height_world
        self.yaw_world = scene.object.pose[2] if hand_yaw_world is None else hand_yaw_world
        self.reach = Reachability()
        self.reach_status = 'not_evaluated'
        self.collision_parts = []
        super().__init__(with_controls=with_controls)
        self.frame_count, self.frame_dt = len(self.times), dt
        self.base_trace = self.rows[:, 1:3]
        # Integrals let reverse/seeking reconstruct wheel angles without re-simulating.
        original = trajectory.samples
        self.command_integrals = np.vstack([
            np.zeros(2), np.cumsum(original[:-1, 4:] * np.diff(original[:, :1], axis=0), axis=0)])
        self.drive_geometry = DifferentialDrive2D(MobileManipulator2D())
        self.workspace = workspace
        self.workspace_artist = None
        self.lidar_artist = None
        if show_lidar:
            self.lidar_artist = self.ax.scatter([], [], s=20, c='#d62d74', marker='o',
                                                edgecolors='white', linewidths=.4, zorder=12,
                                                label='LiDAR hits')
            handles, labels = self.ax.get_legend_handles_labels()
            self.ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1.),
                           borderaxespad=0, fontsize=9, labelspacing=.35, frameon=False)
        if workspace is not None:
            xx, yy = np.meshgrid(workspace['xs'], workspace['ys'])
            self.workspace_points = np.column_stack([xx.ravel(), yy.ravel(),
                                                     np.full(xx.size, float(workspace['height']))])
            colors = np.array(['#888888', '#ededed', '#4baf65'])[
                workspace['status'].ravel().astype(int) + 1]
            self.workspace_artist = self.ax.scatter([], [], c=[], s=14, alpha=.35, zorder=2)
            self.workspace_colors = colors
            self.ax.text(.02, .02,
                         f'Workspace samples: mount z={float(workspace["height"]):.2f} m, '
                         f'yaw={float(workspace["yaw"]):.2f} rad\n'
                         'green=IK/FK feasible; grey=IK unknown; pale=outside bound',
                         transform=self.ax.transAxes, fontsize=8)

    def _prepare_lidar(self, enabled):
        self.lidar_source = 'hidden'
        self.lidar_times = None
        self.lidar_points = []
        self.reconstructed_lidar = None
        if not enabled:
            return
        diagnostics = self.trajectory.metadata.get('diagnostics', {})
        if 'lidar_ranges_m' not in diagnostics:
            self.lidar_source = 'reconstructed from scene'
            self.reconstructed_lidar = PlanarLidar()
            return
        times = np.asarray(diagnostics.get('t', []), dtype=float)
        ranges = np.asarray(diagnostics['lidar_ranges_m'], dtype=float)
        if (times.ndim != 1 or len(times) == 0 or ranges.shape != (len(times), len(RAY_ANGLES))
                or not np.isfinite(times).all() or not np.isfinite(ranges).all()
                or np.any(np.diff(times) <= 0) or times[0] < -1e-9
                or times[-1] > self.trajectory.duration + 1e-9
                or np.any((ranges < 0) | (ranges > MAX_RANGE))):
            raise ValueError('Invalid recorded LiDAR: expected increasing times and 36 ranges in [0,5] m')
        self.lidar_source = 'recorded'
        self.lidar_times = np.clip(times, 0, self.trajectory.duration)
        sensor_poses=diagnostics.get('sensor_poses_world')
        if sensor_poses is not None:
            sensor_poses=np.asarray(sensor_poses,dtype=float)
            if sensor_poses.shape!=(len(times),3) or not np.isfinite(sensor_poses).all():raise ValueError('Invalid recorded sensor poses')
        for i,(stamp, scan) in enumerate(zip(self.lidar_times, ranges)):
            pose = sensor_poses[i] if sensor_poses is not None else self.trajectory.sample(float(stamp))[1:4]
            self.lidar_points.append(self._scan_points(pose, scan))

    @staticmethod
    def _scan_points(pose, ranges):
        # Maximum-range returns mean no obstacle; do not draw a false 5 m ring.
        hit = np.asarray(ranges) < MAX_RANGE
        angles = pose[2] + RAY_ANGLES[hit]
        return (np.asarray(pose[:2]) + np.asarray(ranges)[hit, None]
                * np.column_stack([np.cos(angles), np.sin(angles)]))

    def _update_lidar(self, time, pose):
        if self.lidar_times is not None:
            index = np.searchsorted(self.lidar_times, time + 1e-10, side='right') - 1
            points = self.lidar_points[index] if index >= 0 else np.empty((0, 2))
            # Hold the last scan in its acquisition world pose. A faster replay
            # frame rate must not move/rotate old hits with the current robot.
        else:
            scan = self.reconstructed_lidar.scan(pose, (self.scene.table,) if self.scene.table_enabled else (), time)
            points = self._scan_points(pose, scan.ranges)
        self.lidar_artist.set_offsets(points)

    def _create_axes(self, with_controls):
        super()._create_axes(with_controls)
        points = np.vstack([self.scene.table.polygon(), self.scene.object.polygon(),
                            self.scene.goal.polygon(), self.rows[:, 1:3]])
        self.ax.set_xlim(points[:, 0].min() - .9, points[:, 0].max() + .9)
        self.ax.set_ylim(points[:, 1].min() - .9, points[:, 1].max() + .9)
        self.ax.set_title('Base trajectory / 5-axis arm IK')

    def _create_environment(self):
        for body, color, label in ((self.scene.table, '#c6ad86', 'Table'),
                                   (self.scene.object, '#df8c30', 'Object'),
                                   (self.scene.goal, '#88bd86', 'Goal')):
            if label == 'Table' and not self.scene.table_enabled:
                continue
            self.ax.add_patch(Polygon(body.polygon(), closed=True, facecolor=color,
                                     edgecolor=color, alpha=.65, zorder=1))
            self.ax.text(*body.pose[:2], label, fontsize=8, ha='center')
            heading = np.array(body.pose[:2]) + .1 * np.array([np.cos(body.pose[2]), np.sin(body.pose[2])])
            self.ax.plot([body.pose[0], heading[0]], [body.pose[1], heading[1]], color=color)

    def update(self, frame):
        self.trace_index = frame
        row = self.rows[frame]
        self.current_row = row
        t, x, y, yaw, _, _ = row
        original = self.trajectory.samples
        index = min(np.searchsorted(original[:, 0], t, side='right') - 1, len(original) - 1)
        integral = self.command_integrals[index] + original[index, 4:] * (t - original[index, 0])
        drive = self.drive_geometry
        fixed_arm = self.trajectory.metadata.get('arm_mode') in ('fixed','recorded')
        joints = {**(self.trajectory.metadata.get('fixed_joint_values', {}) if fixed_arm else {}),
                  'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE}
        if self.trajectory.metadata.get('arm_mode')=='recorded':
            history=self.trajectory.metadata['arm_joint_history'];times=np.asarray(history['t']);angles=np.asarray(history['q'])
            if angles.shape!=(len(times),5) or not np.isfinite(angles).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid recorded arm history')
            joints.update({name:float(np.interp(t,times,angles[:,i])) for i,name in enumerate(ARM_JOINTS)})
            joints['Gripper_Robate']=float(np.interp(t,times,history['gripper_motor']))
        for name, signed_turn in (('Left_Wheel', -1), ('Right_Wheel', 1)):
            joints[name] = drive.wheel_signs[name] * (
                integral[0] + signed_turn * integral[1] * drive.track / 2) / drive.wheel_radius
        self.robot.set_state((x, y, yaw), joints)
        if fixed_arm:
            # Phase 1 exports keep arm/gripper/slide settings; no IK during replay.
            mount = self.robot.transforms['Arm_Base_Link']
            local = mount[:3, :3].T @ (np.r_[self.scene.object.pose[:2], self.height_world]
                                       - mount[:3, 3])
            mount_yaw = np.arctan2(mount[1, 0], mount[0, 0])
            local_yaw = self.yaw_world - mount_yaw
            self.reach_status = 'recorded (whole body)' if self.trajectory.metadata.get('arm_mode')=='recorded' else 'fixed (Phase 1)'
        else:
            result, local, local_yaw = self.reach.object_query(
                self.scene, self.robot, self.height_world, self.yaw_world)
            self.reach_status = result.status.value
        if not fixed_arm and result.status == ReachStatus.REACHABLE:
            joints.pop('Elbow_Motor_1', None)
            joints.pop('Elbow_Motor_2', None)
            joints.update(zip(ARM_JOINTS, result.angles))
            self.robot.set_state((x, y, yaw), joints)
        # Unknown IK uses a neutral posture. This stays deterministic under seeking.
        self.hand_height = local[2]
        target = np.r_[local[:2], local_yaw]
        self.collision_parts = table_collisions(self.robot, self.scene)
        artists = self.draw_state(t, np.array([x, y, yaw]), self.robot.joint_values,
                                  target, self.robot.hand_pose())
        self.base_patch.set_facecolor('#cf5555' if 'Chasis_Link' in self.collision_parts else '#8ca5c4')
        for name, patch in self.wheel_patches.items():
            patch.set_facecolor('#cf5555' if name in self.collision_parts else '#263238')
        if self.workspace_artist is not None:
            mount = self.robot.transforms['Arm_Base_Link']
            world = self.workspace_points @ mount[:3, :3].T + mount[:3, 3]
            self.workspace_artist.set_offsets(world[:, :2])
            self.workspace_artist.set_color(self.workspace_colors)
            artists = (*artists, self.workspace_artist)
        if self.lidar_artist is not None:
            self._update_lidar(t, np.array([x, y, yaw]))
            artists = (*artists, self.lidar_artist)
        return artists

    def _status_text(self, t, pose, joints, target, actual):
        return (f't={t:.2f} s  v={self.current_row[4]:+.2f} m/s  '
                f'omega={self.current_row[5]:+.2f} rad/s\n'
                f'Object grasp target: world z={self.height_world:.2f} m, '
                f'yaw={self.yaw_world:.2f} rad\n'
                f'IK: {self.reach_status}\nTable contact: {", ".join(self.collision_parts) or "none"}'
                + (f'\nLiDAR: {self.lidar_source}' if self.lidar_artist is not None else ''))


def replay_animation(trajectory, scene, dt=.1, close_figure=False, with_controls=True,
                     hand_height_world=None, hand_yaw_world=None, workspace=None, show_lidar=True):
    view = TrajectoryView(trajectory, scene, dt, hand_height_world, hand_yaw_world,
                          workspace, with_controls, show_lidar)
    return animate_view(view, close_figure, with_controls)


def plot_workspace(grid):
    load_plotting()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, ax = plt.subplots()
    cmap = ListedColormap(['#888888', '#ededed', '#4baf65'])
    ax.pcolormesh(grid['xs'], grid['ys'], grid['status'], shading='nearest',
                  cmap=cmap, norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3))
    ax.set(xlabel='Mount x [m]', ylabel='Mount y [m]', aspect='equal',
           title=f'5-axis IK/FK samples: z={float(grid["height"]):.2f} m, '
                 f'yaw={float(grid["yaw"]):.2f} rad')
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(
        cmap.colors, ('IK failed / unknown', 'Outside proven bound', 'FK-verified IK'))], fontsize=8)
    return fig
