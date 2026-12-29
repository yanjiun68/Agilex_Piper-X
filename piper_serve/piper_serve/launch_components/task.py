"""Task launch component: wipe_coordinator action server with configurable YAML params."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    """Launch the wipe_coordinator node using the selected wipe configuration file."""
    pkg=get_package_share_directory('piper_serve')
    return LaunchDescription([
        DeclareLaunchArgument('wipe_config',default_value=os.path.join(pkg,'config','wipe.yaml')),
        Node(package='piper_serve',executable='wipe_coordinator',
             name='agx_wipe_table_coordinator', output='screen',
             parameters=[LaunchConfiguration('wipe_config')])])
