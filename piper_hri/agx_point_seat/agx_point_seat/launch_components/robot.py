"""Configure the SocketCAN interface (optionally) and launch the Piper arm MoveIt stack."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os
import re
import subprocess


def setup_can(context):
    """Ensure the configured CAN interface is UP at the requested bitrate when auto_can=true."""
    if LaunchConfiguration('auto_can').perform(context).lower() != 'true':
        return []

    interface = LaunchConfiguration('can_port').perform(context)
    bitrate = LaunchConfiguration('can_bitrate').perform(context)
    # Reject shell/unexpected characters before passing interface or bitrate to ip/sudo.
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

    def link_is_up(output):
        first_line = output.splitlines()[0] if output else ''
        flags = re.search(r'<([^>]*)>', first_line)
        return bool(flags and 'UP' in flags.group(1).split(','))

    current = details()
    is_up = link_is_up(current)
    match = re.search(r'\bbitrate\s+(\d+)\b', current)
    current_bitrate = int(match.group(1)) if match else None
    if is_up and current_bitrate == int(bitrate):
        print(f'[CAN] {interface} already UP at {bitrate} bit/s')
        return []

    # Cache sudo credentials once, then reconfigure via non-interactive sudo -n calls.
    print(f'[CAN] Configuring {interface} at {bitrate} bit/s (sudo required)...')
    subprocess.run(['sudo', '-v'], check=True)
    for command in (
        ['sudo', '-n', 'ip', 'link', 'set', interface, 'down'],
        ['sudo', '-n', 'ip', 'link', 'set', interface,
         'type', 'can', 'bitrate', bitrate],
        ['sudo', '-n', 'ip', 'link', 'set', interface, 'up'],
    ):
        subprocess.run(command, check=True)

    verified = details()
    verified_up = link_is_up(verified)
    verified_match = re.search(r'\bbitrate\s+(\d+)\b', verified)
    verified_bitrate = int(verified_match.group(1)) if verified_match else None
    if not verified_up or verified_bitrate != int(bitrate):
        raise RuntimeError(
            f'CAN verification failed: {interface} state/bitrate is not UP/{bitrate}')
    print(f'[CAN] Verified {interface} UP at {bitrate} bit/s')
    return []

def generate_launch_description():
    """Declare CAN/arm arguments, bring up SocketCAN, and include the MoveIt arm launch."""
    source=os.path.join(get_package_share_directory('agx_arm_ctrl'),'launch','start_single_agx_arm_moveit.launch.py')
    args=[DeclareLaunchArgument('auto_can',default_value='true', choices=['true','false']),
          DeclareLaunchArgument('can_port',default_value='can0'),
          DeclareLaunchArgument('can_bitrate',default_value='1000000'),
          DeclareLaunchArgument(
              'arm_type', default_value='piper', choices=['piper']),
          DeclareLaunchArgument('speed_percent',default_value='30'),
          DeclareLaunchArgument(
              'publish_arm_robot_description', default_value='true',
              choices=['true', 'false']),
          # Default 8.5 cm Z offset from link6 to gripper TCP (x, y, z, r, p, y).
          DeclareLaunchArgument('tcp_offset',default_value='[0.0, 0.0, 0.085, 0.0, 0.0, 0.0]')]
    # auto_control_gate is disabled here because HRIC bringup manages readiness itself.
    include=IncludeLaunchDescription(PythonLaunchDescriptionSource(source),launch_arguments={
        'can_port':LaunchConfiguration('can_port'),'arm_type':LaunchConfiguration('arm_type'),
        'effector_type':'agx_gripper','follow':'true','speed_percent':LaunchConfiguration('speed_percent'),
        'tcp_offset':LaunchConfiguration('tcp_offset'),
        'auto_control_gate':'false',
        'publish_arm_robot_description': LaunchConfiguration(
            'publish_arm_robot_description')}.items())
    return LaunchDescription(args+[OpaqueFunction(function=setup_can), include])
