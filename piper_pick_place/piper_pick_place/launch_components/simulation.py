"""Start calibrated AGX perception and pick/place against Gazebo topics."""

import os

from piper_pick_place.configuration import load_pick_parameters
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_nodes(context):
    """Instantiate detector, coordinator, GPSR adapter, and optional debug view for sim."""
    package_share = get_package_share_directory('piper_pick_place')
    pick_path = LaunchConfiguration('pnp_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    recipes = (LaunchConfiguration('grasp_recipes_path').perform(context) or
               pick.get('grasp_recipes_path', ''))
    observation = (LaunchConfiguration('observation_config_path').perform(context) or
                   pick.get('observation_config_path', ''))
    use_sim_time = ParameterValue(
        LaunchConfiguration('use_sim_time'), value_type=bool)

    detector = Node(
        package='piper_pick_place', executable='pnp_object_pose_node',
        name='agx_pnp_object_detector', output='screen',
        parameters=[
            os.path.join(package_share, 'config', 'pnp_perception.yaml'),
            {
                'use_sim_time': use_sim_time,
                'model_path': LaunchConfiguration('model_path'),
                'food_model_path': LaunchConfiguration('food_model_path'),
                'utensil_model_path': LaunchConfiguration('utensil_model_path'),
                'grasp_recipes_path': recipes,
                'publish_debug_image': ParameterValue(
                    LaunchConfiguration('show_detection_view'), value_type=bool),
                'workspace_min': pick['workspace_min'],
                'workspace_max': pick['workspace_max'],
            },
        ],
    )
    coordinator = Node(
        package='piper_pick_place', executable='pnp_grab_coordinator',
        name='agx_pnp_grab_coordinator', output='screen',
        parameters=[
            pick_path,
            {
                'use_sim_time': use_sim_time,
                # Gazebo publishes joint feedback on /joint_states instead of /feedback/joint_states.
                'joint_state_topic': '/joint_states',
                'grasp_recipes_path': recipes,
                'observation_config_path': observation,
                'view_color_topic': LaunchConfiguration('view_color_topic'),
                'view_depth_topic': LaunchConfiguration('view_depth_topic'),
            },
        ],
    )
    adapter = Node(
        package='piper_pick_place', executable='gpsr_manipulation_adapter',
        name='gpsr_manipulation_adapter', output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )
    view = Node(
        package='rqt_image_view', executable='rqt_image_view',
        name='agx_pnp_detection_view', output='screen',
        arguments=['/agx_pnp/debug_image'],
        condition=IfCondition(LaunchConfiguration('show_detection_view')),
    )
    return [detector, coordinator, adapter, view]


def generate_launch_description():
    """Declare simulation launch arguments and defer node creation to start_nodes."""
    package_share = get_package_share_directory('piper_pick_place')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'pnp_pick_config', default_value=os.path.join(
                package_share, 'config', 'pnp_pick.yaml')),
        DeclareLaunchArgument('grasp_recipes_path', default_value=''),
        DeclareLaunchArgument('observation_config_path', default_value=''),
        DeclareLaunchArgument('model_path', default_value=os.path.join(
            package_share, 'models', 'pnp.pt')),
        DeclareLaunchArgument('food_model_path', default_value=''),
        DeclareLaunchArgument('utensil_model_path', default_value=os.path.join(
            package_share, 'models', 'fork_spoon.pt')),
        DeclareLaunchArgument(
            'show_detection_view', default_value='false',
            choices=['true', 'false']),
        DeclareLaunchArgument(
            'view_color_topic', default_value='/arm_camera/arm_camera/color/image_raw',
            description='RGB topic used by the runtime view action.'),
        DeclareLaunchArgument(
            'view_depth_topic', default_value='/arm_camera/arm_camera/aligned_depth_to_color/image_raw',
            description='Aligned depth topic used by the runtime view action.'),
        OpaqueFunction(function=start_nodes),
    ])
