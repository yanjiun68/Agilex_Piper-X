"""Launch Step 3 laundry grab coordinator node with task configuration overrides."""
from piper_laundry_manipulation.configuration import load_pick_parameters
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def start_coordinator(context):
    """Build the coordinator Node, letting launch args override laundry_pick.yaml."""
    pick_path = LaunchConfiguration('laundry_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    overrides = {}
    for key in ('grasp_recipes_path', 'observation_config_path'):
        overrides[key] = LaunchConfiguration(key).perform(context) or pick.get(key, '')
    return [Node(package='piper_laundry_manipulation', executable='laundry_grab_coordinator',
                 name='agx_laundry_grab_coordinator', output='screen',
                 parameters=[pick_path, overrides])]


def generate_launch_description():
    """Build the task coordinator launch description."""
    package_share = get_package_share_directory('piper_laundry_manipulation')
    return LaunchDescription([
        DeclareLaunchArgument(
            'laundry_pick_config', default_value=os.path.join(
                package_share, 'config', 'laundry_pick.yaml')),
        DeclareLaunchArgument('grasp_recipes_path', default_value=''),
        DeclareLaunchArgument('observation_config_path', default_value=''),
        OpaqueFunction(function=start_coordinator),
    ])
