"""Launch the Step 3 grab coordinator and optional in-process terminal object selector."""
from piper_restaurant_manipulation.configuration import load_pick_parameters
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import threading


def start_interactive_selector(_context):
    """Run the interactive object selector on a daemon thread attached to launch stdin."""
    # stdin belongs to launch, so run the shared selector in this process.
    from piper_restaurant_manipulation.restaurant_object_selector import main
    threading.Thread(target=main, kwargs={'args': []}, daemon=True).start()
    return []


def start_coordinator(context):
    """Launch restaurant_grab_coordinator with pick YAML plus explicit recipe/observation overrides."""
    pick_path = LaunchConfiguration('restaurant_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    overrides = {}
    for key in ('grasp_recipes_path', 'observation_config_path'):
        overrides[key] = LaunchConfiguration(key).perform(context) or pick.get(key, '')
    return [Node(package='piper_restaurant_manipulation', executable='restaurant_grab_coordinator',
                 name='agx_restaurant_grab_coordinator', output='screen',
                 parameters=[pick_path, overrides])]


def generate_launch_description():
    """Build the Step 3 task launch description with optional interactive selection."""
    package_share = get_package_share_directory('piper_restaurant_manipulation')
    return LaunchDescription([
        DeclareLaunchArgument(
            'restaurant_pick_config', default_value=os.path.join(
                package_share, 'config', 'restaurant_pick.yaml')),
        DeclareLaunchArgument('grasp_recipes_path', default_value=''),
        DeclareLaunchArgument('observation_config_path', default_value=''),
        DeclareLaunchArgument(
            'interactive_selector', default_value='true',
            choices=['true', 'false'],
            description='Show the typed restaurant object selector in this terminal.'),
        OpaqueFunction(function=start_coordinator),
        OpaqueFunction(function=start_interactive_selector,
                       condition=IfCondition(LaunchConfiguration('interactive_selector'))),
    ])
