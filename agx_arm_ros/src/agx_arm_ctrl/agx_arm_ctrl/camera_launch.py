"""Launch a wrist RealSense using the task's existing calibrated namespace."""
from pathlib import Path
import re

from ament_index_python.packages import get_package_share_directory
from launch.actions import GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def wrist_realsense(namespace, *, base_frame_id=None):
    """Start a color and aligned depth stream using the configured serial."""
    def start(context):
        serial = LaunchConfiguration('arm_camera_serial').perform(context).strip()
        if serial and not re.fullmatch(r'[A-Za-z0-9_.-]+', serial):
            raise ValueError(f'Invalid wrist RealSense serial: {serial!r}')
        share = Path(get_package_share_directory('realsense2_camera'))
        args = {
            'camera_name': namespace,
            'camera_namespace': namespace,
            'serial_no': f"'{serial}'",
            'enable_color': 'true',
            'enable_depth': 'true',
            'align_depth.enable': 'true',
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
        }
        if base_frame_id:
            args['base_frame_id'] = base_frame_id
        return [GroupAction(scoped=True, forwarding=False, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(share / 'launch' / 'rs_launch.py')),
                launch_arguments=args.items(),
            ),
        ])]

    return OpaqueFunction(function=start)
