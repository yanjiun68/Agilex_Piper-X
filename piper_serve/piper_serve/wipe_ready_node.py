#!/usr/bin/env python3
"""Move the arm and gripper once to the configured ready pose and latch readiness."""
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, PlanningOptions
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectoryPoint


class ReadyStateNode(Node):
    """Move once to the recorded ready state after Step 1 is fully available."""

    def __init__(self):
        super().__init__('wipe_ready_node')
        defaults = {
            'state_name': 'ready',
            'joint_state_topic': '/feedback/joint_states',
            'arm_group': 'arm',
            'arm_positions': [0.0] * 6,
            'gripper_position': 0.0,
            'startup_delay_s': 2.0,
            'planning_time_s': 5.0,
            'velocity_scale': 0.10,
            'acceleration_scale': 0.10,
            'gripper_motion_s': 2.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        positions = self.get_parameter('arm_positions').value
        if len(positions) != 6:
            raise RuntimeError('ready arm_positions must contain joint1 through joint6')

        self.callback_group = ReentrantCallbackGroup()
        self.move_client = ActionClient(
            self, MoveGroup, '/move_action', callback_group=self.callback_group)
        self.gripper_client = ActionClient(
            self, FollowJointTrajectory,
            '/gripper_controller/follow_joint_trajectory',
            callback_group=self.callback_group)
        self.feedback_joints = set()
        # TRANSIENT_LOCAL latches readiness so late-starting coordinators receive the current state.
        ready_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.ready_pub = self.create_publisher(
            Bool, '/agx_wipe_table/ready_state_reached', ready_qos)
        self.ready_pub.publish(Bool(data=False))
        self.create_subscription(
            JointState, self.get_parameter('joint_state_topic').value,
            self.on_joint_state, 10, callback_group=self.callback_group)
        self.started = False
        threading.Thread(target=self.run_once, daemon=True).start()

    def on_joint_state(self, msg):
        self.feedback_joints.update(msg.name)

    @staticmethod
    def wait_future(future, timeout):
        """Poll an rclpy future until completion or timeout."""
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return future.result() if future.done() else None

    def wait_for_system(self):
        """Block up to 60 s until all joint feedback and MoveIt/gripper action servers exist."""
        required = {f'joint{i}' for i in range(1, 7)} | {'gripper'}
        deadline = time.monotonic() + 60.0
        while rclpy.ok() and time.monotonic() < deadline:
            feedback_ready = required.issubset(self.feedback_joints)
            move_ready = self.move_client.wait_for_server(timeout_sec=0.1)
            gripper_ready = self.gripper_client.wait_for_server(timeout_sec=0.1)
            if feedback_ready and move_ready and gripper_ready:
                return True
            time.sleep(0.1)
        return False

    def move_arm(self):
        """Plan and execute a MoveIt joint-space goal to arm_positions."""
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value
        request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value
        request.start_state.is_diff = True
        constraints = Constraints(name=self.get_parameter('state_name').value)
        for index, position in enumerate(self.get_parameter('arm_positions').value, 1):
            constraint = JointConstraint()
            constraint.joint_name = f'joint{index}'
            constraint.position = float(position)
            constraint.tolerance_above = 0.01
            constraint.tolerance_below = 0.01
            constraint.weight = 1.0
            constraints.joint_constraints.append(constraint)
        request.goal_constraints = [constraints]
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = False

        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        result = self.wait_future(handle.get_result_async(), 45.0)
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)

    def move_gripper(self):
        """Send a single-point trajectory to position the gripper."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ['gripper']
        point = JointTrajectoryPoint()
        point.positions = [float(self.get_parameter('gripper_position').value)]
        duration = float(self.get_parameter('gripper_motion_s').value)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [point]
        handle = self.wait_future(self.gripper_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        result = self.wait_future(handle.get_result_async(), duration + 5.0)
        return bool(result and result.result.error_code == 0)

    def run_once(self):
        """Background startup sequence: wait, delay, move arm, move gripper, then latch ready."""
        if self.started:
            return
        self.started = True
        state = self.get_parameter('state_name').value
        self.get_logger().info(f'Waiting for Step 1 before moving to {state}')
        if not self.wait_for_system():
            self.get_logger().error('Step 1 was not fully ready within 60 seconds; no motion sent')
            return
        delay = float(self.get_parameter('startup_delay_s').value)
        self.get_logger().info(f'Step 1 ready; waiting {delay:.1f} seconds')
        time.sleep(delay)
        self.get_logger().info(f'Planning arm motion to named state: {state}')
        if not self.move_arm():
            self.get_logger().error(f'MoveIt failed to reach {state}; gripper command skipped')
            return
        if not self.move_gripper():
            self.get_logger().error(f'Arm reached {state}, but gripper failed')
            return
        self.ready_pub.publish(Bool(data=True))
        self.get_logger().info(f'Reached named state: {state} (arm and gripper)')


def main(args=None):
    rclpy.init(args=args)
    node = ReadyStateNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
