"""Launch the HRIC task coordinator with shared ready pose and extrinsics gate."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import yaml

def generate_launch_description():
    """Start agx_hric_coordinator with task config and overrides from ready/extrinsics YAML."""
    pkg=get_package_share_directory('agx_point_seat')
    # Reuse the shared ready pose and open gripper width so bringup and tasks stay aligned.
    with open(os.path.join(pkg, 'config', 'ready.yaml'), encoding='utf-8') as stream:
        ready = yaml.safe_load(stream)[
            'agx_hric_ready_state']['ros__parameters']
    # The calibration record is the one source of truth for whether visual
    # motions may use the camera-to-arm transform.  Step 2 uses this same flag
    # to decide whether it may publish link6 -> arm_camera_link.
    with open(os.path.join(pkg, 'config', 'camera_extrinsics.yaml'),
              encoding='utf-8') as stream:
        camera_extrinsics = yaml.safe_load(stream)
    return LaunchDescription([
        DeclareLaunchArgument(
            'task_config', default_value=os.path.join(pkg, 'config', 'hric_tasks.yaml')),
        Node(package='agx_point_seat', executable='hric_coordinator',
             name='agx_hric_coordinator', output='screen',
             parameters=[
                 LaunchConfiguration('task_config'),
                 {
                     'ready_arm_positions': ready['arm_positions'],
                     'gripper_open_m': ready['gripper_position'],
                     'camera_extrinsics_configured': bool(
                         camera_extrinsics['configured']),
                 },
             ])])
