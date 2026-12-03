"""Short replay checks: recorded acquisition poses, no-return filtering and seeking."""
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from manipulator_environment import Scene
from trajectory_tools import Trajectory, generate_commands
from trajectory_view import TrajectoryView
from rl.lidar_observation import PlanarLidar, RAY_ANGLES


class LidarReplayTests(unittest.TestCase):
    def make_trajectory(self, recorded=True):
        trajectory = generate_commands((0., 0., 0.), [(.2, .2, 1.)], dt=.1,
                                        metadata={'arm_mode': 'fixed'})
        if recorded:
            ranges = np.full((3, 36), 5.)
            ranges[0, 0] = 1.
            ranges[1, 9] = .8
            trajectory.metadata['diagnostics'] = {'t': [0., .1, .2], 'lidar_ranges_m': ranges.tolist()}
        return trajectory

    def test_recorded_points_seek_reverse_and_scan_time_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'recorded.csv'
            self.make_trajectory().save(path)
            trajectory = Trajectory.load(path)
            view = TrajectoryView(trajectory, Scene(), dt=.05, with_controls=False)
            try:
                self.assertEqual(view.lidar_source, 'recorded')
                view.update(0)
                np.testing.assert_allclose(view.lidar_artist.get_offsets(), [[1, 0]])
                view.update(1)  # 0.05 s: retain the scan acquired at 0 s, in world coordinates.
                np.testing.assert_allclose(view.lidar_artist.get_offsets(), [[1, 0]])
                view.update(2)
                pose = trajectory.sample(.1)[1:4]
                angle = pose[2] + RAY_ANGLES[9]
                expected = pose[:2] + .8 * np.array([np.cos(angle), np.sin(angle)])
                np.testing.assert_allclose(view.lidar_artist.get_offsets(), expected[None, :])
                view.update(4)  # No detections: clear old points; do not draw 36 max-range points.
                self.assertEqual(view.lidar_artist.get_offsets().shape, (0, 2))
                view.update(0)
                np.testing.assert_allclose(view.lidar_artist.get_offsets(), [[1, 0]])
                view.fig.canvas.draw()
            finally:
                plt.close(view.fig)

    def test_legacy_csv_reconstructed_and_hide_option(self):
        view = TrajectoryView(self.make_trajectory(False), Scene(), with_controls=False)
        try:
            view.update(1)
            pose = view.rows[1, 1:4]
            scan = PlanarLidar().scan(pose, (view.scene.table,), .1)
            np.testing.assert_allclose(view.lidar_artist.get_offsets(), view._scan_points(pose, scan.ranges))
            self.assertEqual(view.lidar_source, 'reconstructed from scene')
        finally:
            plt.close(view.fig)
        hidden = TrajectoryView(self.make_trajectory(), Scene(), with_controls=False, show_lidar=False)
        try:
            hidden.update(1)
            self.assertIsNone(hidden.lidar_artist)
        finally:
            plt.close(hidden.fig)

    def test_invalid_recording_fails_instead_of_showing_invented_observations(self):
        trajectory = self.make_trajectory()
        trajectory.metadata['diagnostics']['lidar_ranges_m'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid recorded LiDAR'):
            TrajectoryView(trajectory, Scene(), with_controls=False)


if __name__ == '__main__':
    unittest.main()
