"""Select one PiPER task profile and its arm and camera backend."""
from importlib import import_module

from agx_arm_ctrl.view_launch import compose_component
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, OpaqueFunction,
    UnsetLaunchConfiguration,
)
from launch.substitutions import LaunchConfiguration


PROFILES = {
    'pick_place': ('piper_pick_place', 'watch_front', '/arm_camera/arm_camera'),
    'vision_pick': ('agx_vision_pick', 'ready', '/camera/camera'),
    'laundry': ('piper_laundry_manipulation', 'watch_front', '/arm_camera/arm_camera'),
    'restaurant': ('piper_restaurant_manipulation', 'watch_front', '/arm_camera/arm_camera'),
    'wipe': ('piper_serve', 'wipe_ready', '/camera/camera'),
    'seat_pointing': ('agx_point_seat', 'ready', '/arm_camera/arm_camera'),
}


def start_profile(context):
    profile = LaunchConfiguration('profile').perform(context)
    backend = LaunchConfiguration('backend').perform(context)
    if backend == 'simulation' and profile != 'pick_place':
        raise ValueError('The external simulation backend is available for pick_place')
    package, view, camera = PROFILES[profile]
    factory = import_module(f'{package}.launch_components.bringup').generate_launch_description
    arguments = {
        'move_to_view': LaunchConfiguration('move_to_view'),
        'startup_timeout_s': LaunchConfiguration('startup_timeout_s'),
    }
    for name, default in (
        ('startup_view', view),
        ('startup_color_topic', f'{camera}/color/image_raw'),
        ('startup_depth_topic', f'{camera}/aligned_depth_to_color/image_raw'),
    ):
        arguments[name] = LaunchConfiguration(name).perform(context) or default
    arm_serial = LaunchConfiguration('arm_camera_serial').perform(context)
    if arm_serial:
        arguments['arm_camera_serial'] = arm_serial
    if profile == 'pick_place':
        robot_serial = LaunchConfiguration('robot_camera_serial').perform(context)
        if robot_serial:
            arguments['robot_camera_serial'] = robot_serial
        if (backend == 'hardware'
                and LaunchConfiguration('enable_robot_camera').perform(context) == 'true'
                and not arguments.get('robot_camera_serial')):
            raise ValueError('Set robot_camera_serial when enabling the second RealSense')
        arguments.update({
            'backend': backend,
            'enable_robot_camera': LaunchConfiguration('enable_robot_camera'),
        })
    # Avoid shadowing the task's default serial with an empty public override.
    unset_serials = [
        UnsetLaunchConfiguration(name) for name in ('arm_camera_serial', 'robot_camera_serial')
        if name not in arguments
    ]
    return [GroupAction(actions=[
        *unset_serials,
        compose_component(factory, arguments),
    ])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'profile', default_value='pick_place', choices=list(PROFILES),
            description='PiPER task profile to launch. Choose one per arm instance.'),
        DeclareLaunchArgument(
            'backend', default_value='hardware', choices=['hardware', 'simulation'],
            description='Hardware bringup or existing Gazebo-compatible topics for pick_place.'),
        DeclareLaunchArgument(
            'move_to_view', default_value='true', choices=['true', 'false'],
            description='Move to the configured view after hardware and camera readiness checks.'),
        DeclareLaunchArgument(
            'startup_view', default_value='',
            description='Optional calibrated view override for the selected profile.'),
        DeclareLaunchArgument(
            'startup_color_topic', default_value='',
            description='Optional RGB topic override for the startup view.'),
        DeclareLaunchArgument(
            'startup_depth_topic', default_value='',
            description='Optional aligned depth topic override for the startup view.'),
        DeclareLaunchArgument(
            'enable_robot_camera', default_value='false', choices=['true', 'false'],
            description='Start the optional second RealSense in hardware pick_place mode.'),
        DeclareLaunchArgument(
            'startup_timeout_s', default_value='60.0',
            description='Maximum seconds to wait for camera and arm readiness.'),
        DeclareLaunchArgument(
            'arm_camera_serial', default_value='',
            description='Optional wrist RealSense serial override. Empty uses the task default.'),
        DeclareLaunchArgument(
            'robot_camera_serial', default_value='',
            description='Serial of the second RealSense when enabled for pick_place.'),
        OpaqueFunction(function=start_profile),
    ])
