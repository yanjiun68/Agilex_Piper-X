"""Launch Step 2 perception: RealSense cameras, static eye-in-hand TF, detector, and debug view."""
from agx_arm_ctrl.view_launch import compose_component
from piper_laundry_manipulation.launch_components.cameras import (
    generate_launch_description as camera_actions,
)
from piper_laundry_manipulation.configuration import load_pick_parameters
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import yaml


def generate_launch_description():
    """Build the perception launch description seeded from camera_extrinsics.yaml."""
    package_share = get_package_share_directory('piper_laundry_manipulation')
    with open(os.path.join(package_share, 'config', 'camera_extrinsics.yaml'),
              encoding='utf-8') as stream:
        extrinsics = yaml.safe_load(stream)
    xyz = [str(value) for value in extrinsics['xyz']]
    quaternion = [str(value) for value in extrinsics['quaternion']]
    local_model = os.path.join(package_share, 'models', 'laundrynest.pt')
    arguments = [
        DeclareLaunchArgument('grasp_recipes_path', default_value=''),
        DeclareLaunchArgument('laundry_pick_config', default_value=os.path.join(
            package_share, 'config', 'laundry_pick.yaml')),
        DeclareLaunchArgument('model_path', default_value=local_model,
                              description='Workspace-local multi-object YOLO model.'),
        DeclareLaunchArgument('show_detection_view', default_value='true',
                              choices=['true', 'false']),
        DeclareLaunchArgument('arm_camera_serial', default_value='947122071187'),
        DeclareLaunchArgument('arm_camera_config', default_value=os.path.join(
            package_share, 'config', 'arm_camera.yaml')),
        DeclareLaunchArgument('enable_robot_camera', default_value='false',
                              choices=['true', 'false']),
        DeclareLaunchArgument('robot_camera_serial', default_value=''),
        DeclareLaunchArgument('robot_camera_config', default_value=os.path.join(
            package_share, 'config', 'robot_camera.yaml')),
        # Gate static TF publishing on camera_extrinsics.yaml `configured` flag by default.
        DeclareLaunchArgument('publish_camera_tf', default_value=str(
            bool(extrinsics['configured'])).lower()),
        DeclareLaunchArgument('camera_parent_frame',
                              default_value=extrinsics['parent_frame']),
        DeclareLaunchArgument('camera_child_frame',
                              default_value=extrinsics['child_frame']),
        DeclareLaunchArgument('camera_x', default_value=xyz[0]),
        DeclareLaunchArgument('camera_y', default_value=xyz[1]),
        DeclareLaunchArgument('camera_z', default_value=xyz[2]),
        DeclareLaunchArgument('camera_qx', default_value=quaternion[0]),
        DeclareLaunchArgument('camera_qy', default_value=quaternion[1]),
        DeclareLaunchArgument('camera_qz', default_value=quaternion[2]),
        DeclareLaunchArgument('camera_qw', default_value=quaternion[3]),
    ]
    # Step 2 is the sole owner of the arm camera.  The optional navigation
    # camera is launched by the same entry point, never by a second rs_launch.
    camera = compose_component(camera_actions, {
        'enable_arm_camera': 'true',
        'arm_camera_serial': LaunchConfiguration('arm_camera_serial'),
        'arm_camera_config': LaunchConfiguration('arm_camera_config'),
        'enable_robot_camera': LaunchConfiguration('enable_robot_camera'),
        'robot_camera_serial': LaunchConfiguration('robot_camera_serial'),
        'robot_camera_config': LaunchConfiguration('robot_camera_config'),
    })
    def create_detector(context):
        """Instantiate the detector node with workspace bounds from laundry_pick.yaml."""
        pick_path = LaunchConfiguration('laundry_pick_config').perform(context)
        pick = load_pick_parameters(pick_path)
        recipes_path = (LaunchConfiguration('grasp_recipes_path').perform(context)
                        or pick.get('grasp_recipes_path', ''))
        return [Node(
            package='piper_laundry_manipulation', executable='laundry_object_pose_node',
            name='agx_laundry_object_detector', output='screen',
            parameters=[os.path.join(package_share, 'config', 'laundry_perception.yaml'),
                        {'model_path': LaunchConfiguration('model_path'),
                         'grasp_recipes_path': recipes_path,
                         'workspace_min': pick['workspace_min'],
                         'workspace_max': pick['workspace_max']}])]

    detector = OpaqueFunction(function=create_detector)
    # Optional debug visualization showing YOLO boxes, stability progress, and depth aim points.
    view = Node(
        package='rqt_image_view', executable='rqt_image_view',
        name='agx_laundry_detection_view', output='screen',
        arguments=['/agx_laundry/debug_image'],
        condition=IfCondition(LaunchConfiguration('show_detection_view')))
    camera_tf = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='agx_laundry_arm_camera_tf',
        condition=IfCondition(LaunchConfiguration('publish_camera_tf')),
        arguments=['--x', LaunchConfiguration('camera_x'), '--y',
                   LaunchConfiguration('camera_y'), '--z',
                   LaunchConfiguration('camera_z'), '--qx',
                   LaunchConfiguration('camera_qx'), '--qy',
                   LaunchConfiguration('camera_qy'), '--qz',
                   LaunchConfiguration('camera_qz'), '--qw',
                   LaunchConfiguration('camera_qw'), '--frame-id',
                   LaunchConfiguration('camera_parent_frame'), '--child-frame-id',
                   LaunchConfiguration('camera_child_frame')])
    return LaunchDescription(arguments + [camera, camera_tf, detector, view])
