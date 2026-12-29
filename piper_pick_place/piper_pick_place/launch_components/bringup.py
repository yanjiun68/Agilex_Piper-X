"""Bring up the robot and camera, then move to the configured view."""
import os

from agx_arm_ctrl.view_launch import compose_component, start_view, view_arguments

from piper_pick_place.configuration import load_pick_parameters
from piper_pick_place.launch_components import perception, robot, task, simulation as simulation_component
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_components(context):
    """Create the camera-gated task launch."""
    share = get_package_share_directory('piper_pick_place')
    pick_path = LaunchConfiguration('pnp_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    recipes = (LaunchConfiguration('grasp_recipes_path').perform(context) or
               pick.get('grasp_recipes_path', ''))
    observation = (
        LaunchConfiguration('observation_config_path').perform(context) or
        pick.get('observation_config_path', '') or
        os.path.join(share, 'config', 'pnp_observation.yaml'))

    simulation = LaunchConfiguration('backend').perform(context) == 'simulation'
    sim_time = ParameterValue(LaunchConfiguration('simulation_use_sim_time'), value_type=bool)
    # Always start rack helper nodes dormant; callers enable detection explicitly
    # via /agx_pnp/rack/set_detection_enabled so the rack model stays idle by default.
    rack_nodes = [
        Node(package='piper_pick_place', executable='rack_corners_detector',
             name='agx_pnp_rack_corners_detector', output='screen',
             parameters=[LaunchConfiguration('rack_config'), {
                 'model_path': LaunchConfiguration('rack_model_path'),
                 'start_enabled': False,
                 'use_sim_time': sim_time if simulation else False,
             }]),
        Node(package='piper_pick_place', executable='rack_place_targets',
             name='agx_pnp_rack_place_targets', output='screen',
             parameters=[LaunchConfiguration('rack_targets_config'), {
                 'use_sim_time': sim_time if simulation else False,
             }]),
    ]
    task_arguments = {
        'pnp_pick_config': pick_path,
        'grasp_recipes_path': recipes,
        'observation_config_path': observation,
        'view_color_topic': LaunchConfiguration('startup_color_topic').perform(context),
        'view_depth_topic': LaunchConfiguration('startup_depth_topic').perform(context),
    }
    if simulation:
        # The simulator owns MoveIt, joint feedback and camera TF.
        return [compose_component(simulation_component.generate_launch_description, {
            **task_arguments,
            'use_sim_time': LaunchConfiguration('simulation_use_sim_time'),
            **{key: LaunchConfiguration(key) for key in (
                'model_path', 'food_model_path', 'utensil_model_path',
                'show_detection_view',
            )},
        }), *rack_nodes]

    robot_actions = compose_component(robot.generate_launch_description, {
        'observation_config_path': observation,
        'auto_can': LaunchConfiguration('auto_can'),
        'auto_enable': LaunchConfiguration('auto_enable'),
        'gripper_default_effort': LaunchConfiguration('gripper_default_effort'),
        'use_rviz': LaunchConfiguration('use_rviz'),
        'publish_arm_robot_description': LaunchConfiguration(
            'publish_arm_robot_description'),
    })
    perception_actions = compose_component(perception.generate_launch_description, {
        'pnp_pick_config': pick_path, 'grasp_recipes_path': recipes,
        'model_path': LaunchConfiguration('model_path'),
        'food_model_path': LaunchConfiguration('food_model_path'),
        'utensil_model_path': LaunchConfiguration('utensil_model_path'),
        'show_detection_view': LaunchConfiguration('show_detection_view'),
        'arm_camera_serial': LaunchConfiguration('arm_camera_serial'),
        'arm_camera_config': LaunchConfiguration('arm_camera_config'),
        'enable_robot_camera': LaunchConfiguration('enable_robot_camera'),
        'robot_camera_serial': LaunchConfiguration('robot_camera_serial'),
        'robot_camera_config': LaunchConfiguration('robot_camera_config'),
        'publish_camera_tf': LaunchConfiguration('publish_camera_tf'),
    })
    task_actions = compose_component(task.generate_launch_description, task_arguments)
    # Delay task bringup until the arm camera stream is live and the optional
    # startup observation view move completes.
    return [
        robot_actions, perception_actions,
        *start_view(context, task=task_actions, observation=observation,
                    robot_parameters={key: pick[key] for key in ('arm_group', 'joint_state_topic')
                                      if key in pick}),
        *rack_nodes,
    ]


def generate_launch_description():
    """Build the camera-gated pnp launch description."""
    share = get_package_share_directory('piper_pick_place')
    return LaunchDescription([
        DeclareLaunchArgument(
            'backend', default_value='hardware', choices=['hardware', 'simulation'],
            description='Start PiPER hardware or attach tasks to an external simulator.'),
        DeclareLaunchArgument(
            'simulation_use_sim_time', default_value='true', choices=['true', 'false'],
            description='Use the external simulator clock in simulation mode.'),
        DeclareLaunchArgument(
            'rack_config', default_value=os.path.join(share, 'config', 'rack_corners.yaml'),
            description='Rack detector settings, including the camera image topics.'),
        DeclareLaunchArgument(
            'rack_targets_config',
            default_value=os.path.join(share, 'config', 'rack_place_targets.yaml'),
            description='Calibration for rack-relative place target offsets.'),
        DeclareLaunchArgument(
            'rack_model_path', default_value=os.path.join(share, 'models', 'pnp.pt'),
            description='Model with the rack class, loaded when rack detection is enabled.'),
        DeclareLaunchArgument('pnp_pick_config', default_value=os.path.join(
            share, 'config', 'pnp_pick.yaml'),
                              description='Path to the task configuration YAML.'),
        DeclareLaunchArgument('grasp_recipes_path', default_value='',
                              description='Override the task grasp recipe YAML.'),
        DeclareLaunchArgument('observation_config_path', default_value='',
                              description='Override the calibrated observation pose YAML.'),
        DeclareLaunchArgument('model_path', default_value=os.path.join(
            share, 'models', 'pnp.pt'),
                              description='Path to the primary detection model.'),
        DeclareLaunchArgument('food_model_path', default_value='',
                              description='Path to an optional food detection model.'),
        DeclareLaunchArgument('utensil_model_path', default_value=os.path.join(
            share, 'models', 'fork_spoon.pt'),
                              description='Path to the utensil detection model.'),
        DeclareLaunchArgument('show_detection_view', default_value='true',
                              choices=['true', 'false'],
                              description='Show the camera detection window.'),
        DeclareLaunchArgument('arm_camera_serial', default_value='947122071187',
                              description='Eye-in-hand RealSense serial number.'),
        DeclareLaunchArgument('arm_camera_config', default_value=os.path.join(
            share, 'config', 'arm_camera.yaml'),
                              description='Wrist RealSense configuration YAML.'),
        DeclareLaunchArgument('enable_robot_camera', default_value='false',
                              choices=['true', 'false'],
                              description='Start the optional navigation RealSense camera.'),
        DeclareLaunchArgument('robot_camera_serial', default_value='',
                              description='Navigation RealSense serial number.'),
        DeclareLaunchArgument('robot_camera_config', default_value=os.path.join(
            share, 'config', 'robot_camera.yaml'),
                              description='Optional second RealSense configuration YAML.'),
        DeclareLaunchArgument('auto_can', default_value='true',
                              choices=['true', 'false'],
                              description='Configure the arm CAN interface at startup.'),
        DeclareLaunchArgument(
            'auto_enable', default_value='true', choices=['true', 'false'],
            description='Automatically enable the arm driver after it starts.'),
        DeclareLaunchArgument(
            'gripper_default_effort', default_value='2.0',
            description='AgileX gripper force in N; valid driver range is 0.5 to 3.0.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true', choices=['true', 'false'],
            description='Start MoveIt RViz for manual planning.'),
        DeclareLaunchArgument(
            'publish_arm_robot_description', default_value='true',
            choices=['true', 'false'],
            description=(
                'Set false when the integrated robot-state publisher owns '
                'the arm_base_link TF tree.')),
        DeclareLaunchArgument(
            'publish_camera_tf', default_value='true', choices=['true', 'false'],
            description=(
                'Set false when the integrated URDF already publishes '
                'link6 to arm_camera_link.')),
        *view_arguments('/arm_camera/arm_camera', 'watch_front'),
        OpaqueFunction(function=start_components),
    ])
