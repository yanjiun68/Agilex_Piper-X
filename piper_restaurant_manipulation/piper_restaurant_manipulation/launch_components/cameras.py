"""Start the arm and navigation RealSense cameras without duplicate devices."""
import os
import re

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _enabled(context, name):
    """Read a strictly boolean launch argument."""
    return LaunchConfiguration(name).perform(context).lower() == 'true'


def launch_selected_cameras(context):
    """Start only explicitly enabled cameras, each selected by serial number."""
    package_share = get_package_share_directory('piper_restaurant_manipulation')
    realsense_launch = os.path.join(
        get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
    actions = []
    selected_serials = {}

    for role, namespace in (('arm', 'arm_camera'), ('robot', 'robot_camera')):
        if not _enabled(context, f'enable_{role}_camera'):
            continue

        # Validate serial format, config existence, and uniqueness to prevent two nodes grabbing one USB device.
        serial = LaunchConfiguration(f'{role}_camera_serial').perform(context).strip()
        config_path = LaunchConfiguration(f'{role}_camera_config').perform(context).strip()
        if not serial:
            raise RuntimeError(
                f'{role}_camera is enabled but {role}_camera_serial is empty. '
                'Use the physical RealSense serial number to select one device.')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', serial):
            raise RuntimeError(f'Invalid {role}_camera_serial: {serial!r}')
        if not os.path.isfile(config_path):
            raise RuntimeError(f'{role}_camera_config does not exist: {config_path}')
        if serial in selected_serials:
            raise RuntimeError(
                f'{role}_camera and {selected_serials[serial]}_camera use the same '
                f'RealSense serial {serial!r}. Each physical camera may be started once.')
        selected_serials[serial] = role

        # A numeric serial must be quoted: otherwise ROS parses it as an
        # integer, while realsense2_camera requires its serial_no parameter
        # to be a string. camera_name also makes frame IDs unique, e.g.
        # arm_camera_link and robot_camera_link.
        # Do not forward our own enable/serial arguments into rs_launch.py:
        # it correctly rejects unknown RealSense parameters and would otherwise
        # print misleading warnings for every parent launch argument.
        actions.append(GroupAction(scoped=True, forwarding=False, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(realsense_launch),
                launch_arguments={
                    'camera_namespace': namespace,
                    'camera_name': namespace,
                    'serial_no': f"'{serial}'",
                    'config_file': config_path,
                }.items())
        ]))
    return actions


def generate_launch_description():
    """Expose a deterministic two-camera bring-up entry point."""
    package_share = get_package_share_directory('piper_restaurant_manipulation')
    return LaunchDescription([
        DeclareLaunchArgument('enable_arm_camera', default_value='true',
                              choices=['true', 'false']),
        DeclareLaunchArgument('arm_camera_serial', default_value='947122071187',
                              description='RealSense serial number mounted on the arm.'),
        DeclareLaunchArgument('arm_camera_config', default_value=os.path.join(
            package_share, 'config', 'arm_camera.yaml')),
        # The navigation camera has no recorded serial or base mounting
        # transform in this package, so it is opt-in rather than selecting an
        # arbitrary second (or first) USB camera.
        DeclareLaunchArgument('enable_robot_camera', default_value='false',
                              choices=['true', 'false']),
        DeclareLaunchArgument('robot_camera_serial', default_value='',
                              description='RealSense serial number used for navigation.'),
        DeclareLaunchArgument('robot_camera_config', default_value=os.path.join(
            package_share, 'config', 'robot_camera.yaml')),
        OpaqueFunction(function=launch_selected_cameras),
    ])
