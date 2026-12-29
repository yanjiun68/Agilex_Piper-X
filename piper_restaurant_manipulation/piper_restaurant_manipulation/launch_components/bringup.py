"""Bring up the robot and camera, then move to the configured view."""
import os

from agx_arm_ctrl.view_launch import compose_component, start_view, view_arguments

from piper_restaurant_manipulation.configuration import load_pick_parameters
from piper_restaurant_manipulation.launch_components import perception, robot, task
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def start_components(context):
    """Create the camera-gated task launch."""
    share = get_package_share_directory('piper_restaurant_manipulation')
    pick_path = LaunchConfiguration('restaurant_pick_config').perform(context)
    pick = load_pick_parameters(pick_path)
    # Resolve recipe and observation paths once so Step 1, Step 2, and Step 3 share identical configs.
    recipes = (LaunchConfiguration('grasp_recipes_path').perform(context) or
               pick.get('grasp_recipes_path', ''))
    observation = (
        LaunchConfiguration('observation_config_path').perform(context) or
        pick.get('observation_config_path', '') or
        os.path.join(share, 'config', 'restaurant_observation.yaml'))

    # Compose scoped component launches to keep each step's arguments isolated.
    robot_actions = compose_component(robot.generate_launch_description, {
        'observation_config_path': observation,
        'auto_can': LaunchConfiguration('auto_can'),
        'auto_enable': LaunchConfiguration('auto_enable'),
        'publish_arm_robot_description': LaunchConfiguration(
            'publish_arm_robot_description'),
    })
    perception_actions = compose_component(perception.generate_launch_description, {
        'restaurant_pick_config': pick_path, 'grasp_recipes_path': recipes,
        'model_path': LaunchConfiguration('model_path'),
        'food_model_path': LaunchConfiguration('food_model_path'),
        'show_detection_view': LaunchConfiguration('show_detection_view'),
        'arm_camera_serial': LaunchConfiguration('arm_camera_serial'),
        'arm_camera_config': LaunchConfiguration('arm_camera_config'),
        'enable_robot_camera': LaunchConfiguration('enable_robot_camera'),
        'robot_camera_serial': LaunchConfiguration('robot_camera_serial'),
        'robot_camera_config': LaunchConfiguration('robot_camera_config'),
        'publish_camera_tf': LaunchConfiguration('publish_camera_tf'),
    })
    task_actions = compose_component(task.generate_launch_description, {
        'restaurant_pick_config': pick_path, 'grasp_recipes_path': recipes,
        'observation_config_path': observation,
        'interactive_selector': LaunchConfiguration('interactive_selector').perform(context),
    })
    return [
        robot_actions, perception_actions,
        *start_view(context, task=task_actions, observation=observation,
                    robot_parameters={key: pick[key] for key in ('arm_group', 'joint_state_topic')
                                      if key in pick}),
    ]


def generate_launch_description():
    """Build the camera-gated restaurant launch description."""
    share = get_package_share_directory('piper_restaurant_manipulation')
    return LaunchDescription([
        DeclareLaunchArgument('restaurant_pick_config', default_value=os.path.join(
            share, 'config', 'restaurant_pick.yaml'),
                              description='Path to the task configuration YAML.'),
        DeclareLaunchArgument('grasp_recipes_path', default_value='',
                              description='Override the task grasp recipe YAML.'),
        DeclareLaunchArgument('observation_config_path', default_value='',
                              description='Override the calibrated observation pose YAML.'),
        DeclareLaunchArgument('model_path', default_value=os.path.join(
            share, 'models', 'restaurant_service_objects.pt'),
                              description='Path to the primary detection model.'),
        DeclareLaunchArgument('food_model_path', default_value=os.path.join(
            share, 'models', 'restaurant_food_objects.pt'),
                              description='Path to an optional food detection model.'),
        DeclareLaunchArgument('interactive_selector', default_value='true',
                              description='Start the interactive target selector.'),
        DeclareLaunchArgument('show_detection_view', default_value='true',
                              description='Show the camera detection window.'),
        DeclareLaunchArgument('arm_camera_serial', default_value='947122071187',
                              description='Eye-in-hand RealSense serial number.'),
        DeclareLaunchArgument('arm_camera_config', default_value=os.path.join(
            share, 'config', 'arm_camera.yaml')),
        DeclareLaunchArgument('enable_robot_camera', default_value='false',
                              choices=['true', 'false'],
                              description='Start the optional navigation RealSense camera.'),
        DeclareLaunchArgument('robot_camera_serial', default_value='',
                              description='Navigation RealSense serial number.'),
        DeclareLaunchArgument('robot_camera_config', default_value=os.path.join(
            share, 'config', 'robot_camera.yaml')),
        DeclareLaunchArgument('auto_can', default_value='true',
                              description='Configure the arm CAN interface at startup.'),
        DeclareLaunchArgument(
            'auto_enable', default_value='true', choices=['true', 'false'],
            description='Automatically enable the arm driver after it starts.'),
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
