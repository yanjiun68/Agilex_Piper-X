"""Publish three Place target TFs from the four rack corner observations."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Declare config path argument and launch rack_place_targets."""
    config = os.path.join(get_package_share_directory('piper_pick_place'),
                          'config', 'rack_place_targets.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config_path', default_value=config),
        Node(package='piper_pick_place', executable='rack_place_targets',
             name='agx_pnp_rack_place_targets', output='screen',
             parameters=[LaunchConfiguration('config_path')]),
    ])
