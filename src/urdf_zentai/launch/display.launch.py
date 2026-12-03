"""Show zentai3 in RViz and control its movable joints."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('zentai3'))
    description = ParameterValue((share / 'urdf/zentai3.urdf').read_text(), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description}], output='screen'),
        Node(package='zentai3', executable='joint_control_gui',
             parameters=[{'robot_description': description,
                          'gui': ParameterValue(LaunchConfiguration('gui'), value_type=bool)}],
             output='screen'),
        Node(package='rviz2', executable='rviz2',
             condition=IfCondition(LaunchConfiguration('use_rviz')),
             arguments=['-d', str(share / 'config/display.rviz')], output='screen'),
    ])
