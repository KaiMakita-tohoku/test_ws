"""Open the MuJoCo model and its URDF-style joint control window."""
from pathlib import Path
import sys

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    prefix = Path(get_package_prefix('zentai3'))
    share = Path(get_package_share_directory('zentai3'))
    python = next((str(p / '.venv/bin/python3') for p in share.parents
                   if (p / '.venv/bin/python3').is_file()), sys.executable)

    def start(context):
        command = [LaunchConfiguration('python_executable').perform(context),
                   str(prefix / 'lib/zentai3/mujoco_viewer')]
        floating = LaunchConfiguration('floating').perform(context).lower()
        if floating not in ('true', 'false'):
            raise ValueError('floating must be true or false')
        command.append('--floating' if floating == 'true' else '--fixed')
        return [ExecuteProcess(cmd=command, output='screen')]

    return LaunchDescription([
        DeclareLaunchArgument('floating', default_value='true'),
        DeclareLaunchArgument('python_executable', default_value=python,
                              description='Python with MuJoCo, numpy and tkinter installed'),
        OpaqueFunction(function=start),
    ])
