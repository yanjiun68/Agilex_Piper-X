"""Launch the wrist RealSense, static camera TF, perception nodes, and debug view."""
import os

import yaml
from agx_arm_ctrl.camera_launch import wrist_realsense
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Build the perception launch description using calibrated extrinsics and task bounds."""
    point_pkg = get_package_share_directory('agx_point_seat')
    luggage_pkg = get_package_share_directory('agx_carry_luggage')
    with open(os.path.join(point_pkg, 'config', 'camera_extrinsics.yaml'),
              encoding='utf-8') as stream:
        extrinsics = yaml.safe_load(stream)
    # Reuse coordinator workspace bounds so perception rejects the same out-of-reach targets.
    with open(os.path.join(point_pkg, 'config', 'hric_tasks.yaml'),
              encoding='utf-8') as stream:
        task_parameters = yaml.safe_load(stream)[
            'agx_hric_coordinator']['ros__parameters']

    xyz = [str(value) for value in extrinsics['xyz']]
    quaternion = [str(value) for value in extrinsics['quaternion']]
    arguments = [
        DeclareLaunchArgument(
            'arm_camera_serial', default_value='947122071187',
            description='Serial of the calibrated wrist RealSense.'),
        DeclareLaunchArgument(
            'chair_model_path',
            default_value=os.path.join(point_pkg, 'models', 'chair.pt')),
        DeclareLaunchArgument(
            'bag_model_path',
            default_value=os.path.join(point_pkg, 'models', 'bag_handler.pt')),
        DeclareLaunchArgument(
            'show_detection_view', default_value='true',
            choices=['true', 'false']),
        DeclareLaunchArgument(
            'debug_topic', default_value='/agx_hric/debug_image'),
        # Gated by camera_extrinsics.yaml so uncalibrated transforms are never broadcast.
        DeclareLaunchArgument(
            'publish_camera_tf',
            default_value=str(bool(extrinsics['configured'])).lower()),
        DeclareLaunchArgument(
            'camera_parent_frame', default_value=extrinsics['parent_frame']),
        DeclareLaunchArgument(
            'camera_child_frame', default_value=extrinsics['child_frame']),
        DeclareLaunchArgument('camera_x', default_value=xyz[0]),
        DeclareLaunchArgument('camera_y', default_value=xyz[1]),
        DeclareLaunchArgument('camera_z', default_value=xyz[2]),
        DeclareLaunchArgument('camera_qx', default_value=quaternion[0]),
        DeclareLaunchArgument('camera_qy', default_value=quaternion[1]),
        DeclareLaunchArgument('camera_qz', default_value=quaternion[2]),
        DeclareLaunchArgument('camera_qw', default_value=quaternion[3]),
    ]

    # Preserve arm_camera_link for the calibrated link6 camera transform.
    realsense = wrist_realsense('arm_camera', base_frame_id='link')
    camera_tf = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='agx_hric_camera_tf',
        condition=IfCondition(LaunchConfiguration('publish_camera_tf')),
        arguments=[
            '--x', LaunchConfiguration('camera_x'),
            '--y', LaunchConfiguration('camera_y'),
            '--z', LaunchConfiguration('camera_z'),
            '--qx', LaunchConfiguration('camera_qx'),
            '--qy', LaunchConfiguration('camera_qy'),
            '--qz', LaunchConfiguration('camera_qz'),
            '--qw', LaunchConfiguration('camera_qw'),
            '--frame-id', LaunchConfiguration('camera_parent_frame'),
            '--child-frame-id', LaunchConfiguration('camera_child_frame'),
        ])
    chair_detector = Node(
        package='agx_point_seat', executable='seat_pose_node', output='screen',
        name='agx_point_seat_detector',
        parameters=[
            os.path.join(point_pkg, 'config', 'chair_perception.yaml'),
            {
                'model_path': LaunchConfiguration('chair_model_path'),
                'workspace_min': task_parameters['chair_workspace_min'],
                'workspace_max': task_parameters['chair_workspace_max'],
            },
        ])
    perception_mode_manager = Node(
        package='agx_point_seat', executable='perception_mode_manager',
        name='agx_hric_perception_mode_manager', output='screen')
    bag_detector = Node(
        package='agx_carry_luggage', executable='bag_pose_node', output='screen',
        name='agx_carry_luggage_detector',
        parameters=[
            os.path.join(luggage_pkg, 'config', 'bag_perception.yaml'),
            {
                'model_path': LaunchConfiguration('bag_model_path'),
                'workspace_min': task_parameters['bag_workspace_min'],
                'workspace_max': task_parameters['bag_workspace_max'],
            },
        ])
    # Optional viewer displaying whichever detector is active on debug_topic.
    detection_view = Node(
        package='rqt_image_view', executable='rqt_image_view',
        name='agx_hric_detection_view', output='screen',
        arguments=[LaunchConfiguration('debug_topic')],
        condition=IfCondition(LaunchConfiguration('show_detection_view')))

    return LaunchDescription(arguments + [
        realsense, camera_tf, perception_mode_manager, chair_detector,
        bag_detector, detection_view])
