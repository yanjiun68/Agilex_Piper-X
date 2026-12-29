"""Launch the robot driver. Observation movement is triggered by terminal selection."""
import os
import re
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def setup_can(context):
    """Configure the requested CAN interface when needed."""
    if LaunchConfiguration('auto_can').perform(context).lower() != 'true':
        return []

    interface = LaunchConfiguration('can_port').perform(context)
    bitrate = LaunchConfiguration('can_bitrate').perform(context)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', interface):
        raise RuntimeError(f'Invalid CAN interface name: {interface!r}')
    if not bitrate.isdigit() or int(bitrate) <= 0:
        raise RuntimeError(f'Invalid CAN bitrate: {bitrate!r}')

    def details():
        result = subprocess.run(
            ['ip', '-details', 'link', 'show', interface],
            text=True, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(
                f'CAN interface {interface} was not found. Connect the gs_usb adapter first.')
        return result.stdout

    current = details()
    is_up = 'state UP' in current
    match = re.search(r'\bbitrate\s+(\d+)\b', current)
    current_bitrate = int(match.group(1)) if match else None
    # Skip sudo reconfiguration if the adapter is already up at the desired bitrate.
    if is_up and current_bitrate == int(bitrate):
        print(f'[CAN] {interface} already UP at {bitrate} bit/s')
        return []

    print(
        f'[CAN] Configuring {interface}: up={is_up}, '
        f'bitrate={current_bitrate} (sudo required)...')
    subprocess.run(['sudo', '-v'], check=True)
    for command in (
        ['sudo', '-n', 'ip', 'link', 'set', interface, 'down'],
        ['sudo', '-n', 'ip', 'link', 'set', interface,
         'type', 'can', 'bitrate', bitrate],
        ['sudo', '-n', 'ip', 'link', 'set', interface, 'up'],
    ):
        subprocess.run(command, check=True)

    verified = details()
    verified_up = 'state UP' in verified
    verified_match = re.search(r'\bbitrate\s+(\d+)\b', verified)
    verified_bitrate = int(verified_match.group(1)) if verified_match else None
    if not verified_up or verified_bitrate != int(bitrate):
        raise RuntimeError(
            f'CAN verification failed: {interface} is up={verified_up}, '
            f'bitrate={verified_bitrate}; expected UP/{bitrate}')
    print(f'[CAN] Verified {interface} UP at {bitrate} bit/s')
    return []


def generate_launch_description():
    """Build the robot launch description."""
    pkg = get_package_share_directory('piper_pick_place')
    source=os.path.join(get_package_share_directory('agx_arm_ctrl'),'launch','start_single_agx_arm_moveit.launch.py')
    args=[DeclareLaunchArgument('observation_config_path', default_value=os.path.join(
              pkg, 'config', 'pnp_observation.yaml')),
          DeclareLaunchArgument('auto_can',default_value='true', choices=['true','false']),
          # Keep this true for the standalone arm.  An integrated robot must
          # publish its combined URDF itself, so it passes false here to avoid
          # a second publisher for arm_base_link and the arm TF tree.
          DeclareLaunchArgument(
              'publish_arm_robot_description', default_value='true',
              choices=['true', 'false'],
              description='Publish the standalone arm robot-description and TF tree.'),
          DeclareLaunchArgument('can_port',default_value='can0'),
          DeclareLaunchArgument('can_bitrate',default_value='1000000'),
          DeclareLaunchArgument(
              'auto_enable', default_value='true', choices=['true', 'false'],
              description='Automatically enable the arm driver after it starts.'),
          DeclareLaunchArgument(
              'use_rviz', default_value='true', choices=['true', 'false'],
              description=(
                  'Start MoveIt RViz for manual planning.')),
          DeclareLaunchArgument(
              'arm_type', default_value='piper', choices=['piper']),
          DeclareLaunchArgument('speed_percent',default_value='30'),
          DeclareLaunchArgument(
              'gripper_default_effort', default_value='2.0',
              description='AgileX gripper force in N (the driver permits 0.5 to 3.0).'),
          DeclareLaunchArgument('tcp_offset',default_value='[0.0, 0.0, 0.085, 0.0, 0.0, 0.0]')]
    # Delegate driver and MoveIt bringup to agx_arm_ctrl with the PiPER gripper
    # and TCP offset; disable auto_control_gate because the coordinator owns gating.
    include=IncludeLaunchDescription(PythonLaunchDescriptionSource(source),launch_arguments={
        'can_port':LaunchConfiguration('can_port'),'arm_type':LaunchConfiguration('arm_type'),
        'auto_enable': LaunchConfiguration('auto_enable'),
        'use_rviz': LaunchConfiguration('use_rviz'),
        'effector_type':'agx_gripper','follow':'true','speed_percent':LaunchConfiguration('speed_percent'),
        'gripper_default_effort': LaunchConfiguration('gripper_default_effort'),
        'tcp_offset':LaunchConfiguration('tcp_offset'),
        'publish_arm_robot_description': LaunchConfiguration(
            'publish_arm_robot_description'),
        'auto_control_gate':'false'}.items())
    return LaunchDescription(args + [OpaqueFunction(function=setup_can), include])
