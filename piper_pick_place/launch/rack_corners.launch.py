"""Run rack corner detection against an already running robot camera."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Declare rack detector arguments and launch rack_corners_detector."""
    share = get_package_share_directory('piper_pick_place')
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value=os.path.join(
            share, 'models', 'pnp.pt')),
        DeclareLaunchArgument('config_path', default_value=os.path.join(
            share, 'config', 'rack_corners.yaml')),
        DeclareLaunchArgument('output_frame', default_value='arm_base_link'),
        Node(package='piper_pick_place', executable='rack_corners_detector',
             name='agx_pnp_rack_corners_detector', output='screen',
             parameters=[LaunchConfiguration('config_path'),
                         {'model_path': LaunchConfiguration('model_path'),
                          'output_frame': LaunchConfiguration('output_frame')}]),
    ])
