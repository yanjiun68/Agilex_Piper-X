"""Compose PiPER launch components and gate the startup view on live inputs."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, LogInfo, OpaqueFunction, RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def view_arguments(camera, pose):
    return [
        DeclareLaunchArgument(
            'move_to_view', default_value='true', choices=['true', 'false'],
            description='Move to the recorded view after live camera and arm feedback arrive.'),
        DeclareLaunchArgument(
            'startup_view', default_value=pose,
            description='Recorded startup view name in the active observation configuration.'),
        DeclareLaunchArgument(
            'startup_color_topic', default_value=f'{camera}/color/image_raw',
            description='RGB image topic required before startup motion.'),
        DeclareLaunchArgument(
            'startup_depth_topic', default_value=f'{camera}/aligned_depth_to_color/image_raw',
            description='Aligned depth image topic required before startup motion.'),
        DeclareLaunchArgument(
            'startup_timeout_s', default_value='60.0',
            description='Maximum seconds to wait for live camera, arm feedback and MoveIt.'),
    ]


def start_view(context, *, task, observation=None, ready=None, ready_topic='',
               robot_parameters=None):
    name = LaunchConfiguration('startup_view').perform(context)
    move = LaunchConfiguration('move_to_view').perform(context) == 'true'
    if not move and not ready_topic:
        return [task]
    if not move:
        # Legacy coordinators must keep their readiness interlock active.
        return [LogInfo(msg='Startup view disabled. Task actions remain locked until '
                            'their legacy ready-state publisher reports success.'), task]
    params = dict(robot_parameters or {})
    if observation:
        with Path(observation).open(encoding='utf-8') as stream:
            poses = yaml.safe_load(stream)['observation_poses']
        pose = poses.get(name)
        if not pose or not pose.get('enabled') or not pose.get('calibrated'):
            raise ValueError(f'Startup view {name!r} is missing, disabled or uncalibrated')
        params['arm_positions'] = [float(value) for value in pose['joint_positions']]
    else:
        with Path(ready).open(encoding='utf-8') as stream:
            recorded = next(iter(yaml.safe_load(stream).values()))['ros__parameters']
        if name != recorded['state_name']:
            raise ValueError(f'Startup view {name!r} is not defined in {ready}')
        for key in ('arm_positions', 'arm_group', 'joint_state_topic', 'planning_time_s',
                    'velocity_scale', 'acceleration_scale', 'gripper_position',
                    'gripper_motion_s'):
            params[key] = recorded[key]
        params['move_gripper'] = bool(ready_topic)
    params.update({
        'state_name': name,
        'camera_color_topic': LaunchConfiguration('startup_color_topic'),
        'camera_depth_topic': LaunchConfiguration('startup_depth_topic'),
        'readiness_timeout_s': ParameterValue(
            LaunchConfiguration('startup_timeout_s'), value_type=float),
        'ready_topic': ready_topic,
    })
    gate = Node(package='agx_arm_ctrl', executable='view_startup',
                output='screen', parameters=[params])
    if ready_topic:
        return [gate, task]

    def after_view(event, launch_context):
        if launch_context.is_shutdown:
            return []
        if event.returncode == 0:
            return [task]
        return [LogInfo(msg='Startup view failed. Task stage was not started.')]

    return [RegisterEventHandler(OnProcessExit(target_action=gate, on_exit=after_view)), gate]


def compose_component(factory, arguments=None):
    """Run a Python launch component in a scoped configuration."""
    def build_actions(_context):
        return list(factory().entities)

    return GroupAction(
        launch_configurations=arguments or {},
        actions=[OpaqueFunction(function=build_actions)],
    )


def compose_ready_bringup(*, package, robot, perception, task, ready_file,
                          camera, pose, ready_topic=''):
    """Compose a robot, RGB-D perception and a recorded startup view."""
    def start(context):
        share = Path(get_package_share_directory(package))
        robot_args = {'move_to_ready': 'false'} if ready_topic else {}
        return [
            compose_component(robot, robot_args),
            compose_component(perception),
            *start_view(context, task=compose_component(task),
                        ready=share / 'config' / ready_file, ready_topic=ready_topic),
        ]

    return LaunchDescription([*view_arguments(camera, pose), OpaqueFunction(function=start)])
