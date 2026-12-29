"""Launch the pnp_grab_coordinator task node with resolved YAML overrides."""
from piper_pick_place.configuration import load_pick_parameters
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def start_coordinator(context):
    """Resolve explicit recipe/observation overrides over pnp_pick.yaml defaults."""
    pick_path = LaunchConfiguration('pnp_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    overrides = {}
    for key in ('grasp_recipes_path', 'observation_config_path'):
        overrides[key] = LaunchConfiguration(key).perform(context) or pick.get(key, '')
    for key in ('view_color_topic', 'view_depth_topic'):
        overrides[key] = LaunchConfiguration(key).perform(context)
    return [Node(package='piper_pick_place', executable='pnp_grab_coordinator',
                 name='agx_pnp_grab_coordinator', output='screen',
                 parameters=[pick_path, overrides])]


def generate_launch_description():
    """Declare coordinator launch arguments and spawn the node via OpaqueFunction."""
    package_share = get_package_share_directory('piper_pick_place')
    return LaunchDescription([
        DeclareLaunchArgument(
            'pnp_pick_config', default_value=os.path.join(
                package_share, 'config', 'pnp_pick.yaml')),
        DeclareLaunchArgument('grasp_recipes_path', default_value=''),
        DeclareLaunchArgument('observation_config_path', default_value=''),
        DeclareLaunchArgument(
            'view_color_topic', default_value='/arm_camera/arm_camera/color/image_raw',
            description='RGB topic used by the runtime view action.'),
        DeclareLaunchArgument(
            'view_depth_topic', default_value='/arm_camera/arm_camera/aligned_depth_to_color/image_raw',
            description='Aligned depth topic used by the runtime view action.'),
        OpaqueFunction(function=start_coordinator),
    ])
