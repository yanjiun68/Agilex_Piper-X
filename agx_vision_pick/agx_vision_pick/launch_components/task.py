from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg=get_package_share_directory('agx_vision_pick')
    return LaunchDescription([
        DeclareLaunchArgument('pick_config',default_value=os.path.join(pkg,'config','pick.yaml')),
        Node(package='agx_vision_pick',executable='pick_coordinator',output='screen',
             parameters=[LaunchConfiguration('pick_config')])])
