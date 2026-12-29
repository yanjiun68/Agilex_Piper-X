"""Perception launch component: wrist RealSense, static camera TF, detector, and view."""
from agx_arm_ctrl.camera_launch import wrist_realsense
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import yaml

def generate_launch_description():
    """Launch the wrist camera, optional static extrinsic TF, detector node, and debug viewer."""
    pkg=get_package_share_directory('piper_serve')
    # Load calibrated hand-eye extrinsics and share workspace bounds with the coordinator config.
    with open(os.path.join(pkg, 'config', 'camera_extrinsics.yaml'), encoding='utf-8') as stream:
        extrinsics = yaml.safe_load(stream)
    with open(os.path.join(pkg, 'config', 'wipe.yaml'), encoding='utf-8') as stream:
        pick_parameters = yaml.safe_load(stream)['agx_wipe_table_coordinator']['ros__parameters']
    xyz = [str(value) for value in extrinsics['xyz']]
    quaternion = [str(value) for value in extrinsics['quaternion']]
    ref=os.path.join(pkg, 'models', 'towel.pt')
    args=[DeclareLaunchArgument(
              'arm_camera_serial', default_value='',
              description='Wrist RealSense serial. Empty uses camera auto-discovery.'),
          DeclareLaunchArgument('model_path', default_value=ref,
                                description='Path to the task detection model.'),
          DeclareLaunchArgument('show_detection_view',default_value='true', choices=['true','false']),
          DeclareLaunchArgument('publish_camera_tf',default_value=str(bool(extrinsics['configured'])).lower()),
          DeclareLaunchArgument('camera_parent_frame',default_value=extrinsics['parent_frame']),
          DeclareLaunchArgument('camera_child_frame',default_value=extrinsics['child_frame']),
          DeclareLaunchArgument('camera_x',default_value=xyz[0]), DeclareLaunchArgument('camera_y',default_value=xyz[1]),
          DeclareLaunchArgument('camera_z',default_value=xyz[2]), DeclareLaunchArgument('camera_qx',default_value=quaternion[0]),
          DeclareLaunchArgument('camera_qy',default_value=quaternion[1]), DeclareLaunchArgument('camera_qz',default_value=quaternion[2]),
          DeclareLaunchArgument('camera_qw',default_value=quaternion[3])]
    realsense = wrist_realsense('camera')
    # Override workspace bounds from wipe.yaml so perception and planning share one source of truth.
    detector=Node(package='piper_serve',executable='towel_pose_node',output='screen',
                  name='agx_wipe_table_detector',
                  parameters=[os.path.join(pkg,'config','towel_perception.yaml'),
                              {'model_path':LaunchConfiguration('model_path'),
                               'workspace_min':pick_parameters['workspace_min'],
                               'workspace_max':pick_parameters['workspace_max']}])
    detection_view=Node(
        package='rqt_image_view', executable='rqt_image_view',
        name='agx_wipe_table_detection_view', output='screen',
        arguments=['/agx_wipe_table/debug_image'],
        condition=IfCondition(LaunchConfiguration('show_detection_view')))
    # Publish the calibrated link6 -> camera_link TF only when configured/enabled.
    camera_tf=Node(package='tf2_ros',executable='static_transform_publisher',
                   name='agx_wipe_table_camera_tf',
                   condition=IfCondition(LaunchConfiguration('publish_camera_tf')),
                   arguments=['--x',LaunchConfiguration('camera_x'),'--y',LaunchConfiguration('camera_y'),'--z',LaunchConfiguration('camera_z'),
                              '--qx',LaunchConfiguration('camera_qx'),'--qy',LaunchConfiguration('camera_qy'),'--qz',LaunchConfiguration('camera_qz'),
                              '--qw',LaunchConfiguration('camera_qw'),
                              '--frame-id',LaunchConfiguration('camera_parent_frame'),'--child-frame-id',LaunchConfiguration('camera_child_frame')])
    return LaunchDescription(args+[realsense,camera_tf,detector,detection_view])
