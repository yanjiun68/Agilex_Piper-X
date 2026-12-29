from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_moveit(context):
    from shelf_manipulation.moveit_config import planning_params, robot_description

    params = planning_params()
    params['robot_description'] = robot_description(base_world=(0.0, 0.0, 0.75))
    params['robot_description_planning'].update(
        default_velocity_scaling_factor=1.0,
        default_acceleration_scaling_factor=1.0,
    )
    controllers = params['moveit_simple_controller_manager']
    controllers['controller_names'] = ['piper_mujoco']
    controllers['piper_mujoco'] = controllers.pop('piper_arm_controller')
    execute = IfCondition(LaunchConfiguration('allow_execution')).evaluate(context)
    sim_share = Path(get_package_share_directory('doing_laundry_mujoco'))
    sensors = []
    if IfCondition(LaunchConfiguration('enable_octomap')).evaluate(context):
        sensors.append(str(sim_share / 'config' / 'depth_octomap.yaml'))
    return [
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            name='piper_mujoco_state_publisher', output='screen',
            parameters=[{'robot_description': params['robot_description']}],
            remappings=[('joint_states', '/piper_mujoco/joint_states')],
        ),
        Node(
            package='moveit_ros_move_group', executable='move_group', output='screen',
            parameters=[params, *sensors, {
                'allow_trajectory_execution': execute,
                # MuJoCo trajectories advance in simulation time and can run
                # slower than wall time. The action enforces its own deadline.
                'trajectory_execution.execution_duration_monitoring': False,
            }],
            remappings=[('joint_states', '/piper_mujoco/joint_states')],
        ),
        Node(
            package='rviz2', executable='rviz2', output='screen',
            arguments=['-d', str(sim_share / 'config' / 'laundry_moveit.rviz')],
            parameters=[params],
            remappings=[('joint_states', '/piper_mujoco/joint_states')],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'world', default_value='doing_laundry_mujoco',
            choices=['doing_laundry_mujoco', 'serving_breakfast_mujoco'],
            description='Select the laundry or breakfast MuJoCo scene.',
        ),
        DeclareLaunchArgument(
            'viewer', default_value='true', choices=['true', 'false'],
            description='Show the MuJoCo window. Set false for headless simulation.',
        ),
        DeclareLaunchArgument(
            'moveit', default_value='true', choices=['true', 'false'],
            description='Start robot state publishing and MoveIt planning.',
        ),
        DeclareLaunchArgument(
            'rviz', default_value='true', choices=['true', 'false'],
            description='Open RViz2 with MotionPlanning when MoveIt is enabled.',
        ),
        DeclareLaunchArgument(
            'allow_execution', default_value='true', choices=['true', 'false'],
            description='Allow MoveIt to execute planned arm trajectories in MuJoCo.',
        ),
        DeclareLaunchArgument(
            'enable_octomap', default_value='true', choices=['true', 'false'],
            description='Publish overhead depth points and enable MoveIt occupancy mapping.',
        ),
        DeclareLaunchArgument(
            'depth_backend', default_value='egl', choices=['egl', 'glfw', 'osmesa'],
            description='OpenGL backend for the offscreen MuJoCo depth renderer.',
        ),
        OpaqueFunction(
            function=start_moveit, condition=IfCondition(LaunchConfiguration('moveit')),
        ),
        Node(
            package='doing_laundry_mujoco',
            executable='simulator.py',
            namespace='piper_mujoco',
            additional_env={'MUJOCO_GL': LaunchConfiguration('depth_backend')},
            output='screen',
            parameters=[{
                'world': LaunchConfiguration('world'),
                'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                'enable_octomap': ParameterValue(
                    LaunchConfiguration('enable_octomap'), value_type=bool),
            }],
        ),
    ])
