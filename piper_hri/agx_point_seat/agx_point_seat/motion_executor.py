"""MoveIt and gripper transport used by the HRIC task coordinator."""
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PlanningOptions,
                             PositionConstraint)
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint


class MotionExecutor:
    """Own the low-level action/service clients for one serialized task."""

    def __init__(self, node, callback_group, is_cancelled):
        self.node = node
        self.is_cancelled = is_cancelled
        self.move_client = ActionClient(
            node, MoveGroup, '/move_action', callback_group=callback_group)
        self.execute_client = ActionClient(
            node, ExecuteTrajectory, node.get_parameter('execute_action').value,
            callback_group=callback_group)
        self.gripper_client = ActionClient(
            node, FollowJointTrajectory, node.get_parameter('gripper_action').value,
            callback_group=callback_group)
        self.cartesian_client = node.create_client(
            GetCartesianPath, node.get_parameter('cartesian_service').value,
            callback_group=callback_group)
        self.velocity_scale = 1.0
        self.acceleration_scale = 1.0
        self.active_goal_handle = None

    def set_scaling(self, velocity_scale, acceleration_scale):
        """Set active MoveIt and Cartesian velocity/acceleration scaling factors."""
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)

    def system_errors(self):
        """Return human-readable errors for any unavailable motion action/service server."""
        errors = []
        if not self.move_client.server_is_ready():
            errors.append('/move_action unavailable')
        if not self.gripper_client.server_is_ready():
            errors.append('gripper trajectory action unavailable')
        if not self.execute_client.server_is_ready():
            errors.append('execute trajectory action unavailable')
        if not self.cartesian_client.service_is_ready():
            errors.append('Cartesian path service unavailable')
        return errors

    def cancel_active_goal(self):
        """Request asynchronous cancellation of the currently active action goal, if any."""
        if self.active_goal_handle is not None:
            self.active_goal_handle.cancel_goal_async()

    def ensure_not_cancelled(self):
        """Raise RuntimeError if the owning task has been cancelled."""
        if self.is_cancelled():
            raise RuntimeError('cancelled')

    def wait_future(self, future, timeout):
        """Poll a ROS future until completion, timeout, or task cancellation."""
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.is_cancelled():
                return None
            time.sleep(0.02)
        return future.result() if future.done() else None

    def command_gripper(self, width):
        """Send a single-point gripper FollowJointTrajectory goal to the target opening (m)."""
        self.ensure_not_cancelled()
        if not self.gripper_client.wait_for_server(timeout_sec=3.0):
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ['gripper']
        point = JointTrajectoryPoint()
        point.positions = [float(width)]
        duration = float(self.node.get_parameter('gripper_motion_s').value)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [point]
        handle = self.wait_future(self.gripper_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), duration + 5.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code == 0)

    def base_move_goal(self):
        """Build a MoveGroup goal pre-populated with arm group, planning limits, and scaling."""
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.node.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.node.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.velocity_scale
        request.max_acceleration_scaling_factor = self.acceleration_scale
        request.start_state.is_diff = True
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = False
        return goal

    def move_pose(self, pose):
        """Plan and execute to a TCP pose using a 5 mm sphere and 0.06 rad axis tolerances."""
        self.ensure_not_cancelled()
        goal = self.base_move_goal()
        constraints = Constraints()
        position = PositionConstraint()
        position.header = pose.header
        position.link_name = self.node.get_parameter('end_effector_link').value
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]
        position.constraint_region.primitives = [sphere]
        position.constraint_region.primitive_poses = [pose.pose]
        position.weight = 1.0
        orientation = OrientationConstraint()
        orientation.header = pose.header
        orientation.link_name = position.link_name
        orientation.orientation = pose.pose.orientation
        orientation.absolute_x_axis_tolerance = 0.06
        orientation.absolute_y_axis_tolerance = 0.06
        orientation.absolute_z_axis_tolerance = 0.06
        orientation.weight = 1.0
        constraints.position_constraints = [position]
        constraints.orientation_constraints = [orientation]
        goal.request.goal_constraints = [constraints]
        return self.execute_move_group(goal)

    def move_joints(self, positions, constraint_name='joint_target'):
        """Plan and execute to a six-joint arm configuration (rad) with 0.01 rad tolerance."""
        self.ensure_not_cancelled()
        if len(positions) != 6:
            return False
        goal = self.base_move_goal()
        constraints = Constraints(name=constraint_name)
        for index, value in enumerate(positions, 1):
            joint = JointConstraint()
            joint.joint_name = f'joint{index}'
            joint.position = float(value)
            joint.tolerance_above = 0.01
            joint.tolerance_below = 0.01
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        goal.request.goal_constraints = [constraints]
        return self.execute_move_group(goal)

    def move_home(self):
        """Plan to the arm's MoveIt SRDF `home` state (all six joints at zero)."""
        return self.move_joints([0.0] * 6, constraint_name='home')

    def execute_move_group(self, goal):
        """Submit a MoveGroup goal and wait up to 60 s for MoveItErrorCodes.SUCCESS."""
        if not self.move_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 60.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)

    def move_cartesian(self, destination):
        """Compute, time-scale, and execute a collision-checked straight-line TCP path."""
        self.ensure_not_cancelled()
        if not self.cartesian_client.wait_for_service(timeout_sec=3.0):
            return False
        request = GetCartesianPath.Request()
        request.header = destination.header
        request.header.stamp = self.node.get_clock().now().to_msg()
        request.start_state.is_diff = True
        request.group_name = self.node.get_parameter('arm_group').value
        request.link_name = self.node.get_parameter('end_effector_link').value
        request.waypoints = [destination.pose]
        request.max_step = float(self.node.get_parameter('cartesian_step_m').value)
        request.jump_threshold = float(
            self.node.get_parameter('cartesian_jump_threshold').value)
        request.avoid_collisions = True
        response = self.wait_future(self.cartesian_client.call_async(request), 8.0)
        if not response or response.error_code.val != MoveItErrorCodes.SUCCESS:
            return False
        minimum = float(self.node.get_parameter('cartesian_min_fraction').value)
        if response.fraction < minimum:
            self.node.get_logger().warn(
                f'Cartesian path fraction {response.fraction:.3f} is below {minimum:.3f}')
            return False
        if not self.slow_cartesian_trajectory(response.solution):
            return False
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = response.solution
        if not self.execute_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.execute_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 30.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)

    def slow_cartesian_trajectory(self, trajectory):
        """Retime a Cartesian trajectory by active velocity_scale (v * s, a * s^2)."""
        if not 0.0 < self.velocity_scale <= 1.0:
            self.node.get_logger().error('active velocity scale must be within (0, 1]')
            return False
        previous = -1.0
        for point in trajectory.joint_trajectory.points:
            seconds = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            if seconds <= previous:
                self.node.get_logger().error(
                    'Cartesian trajectory has invalid timing; execution rejected')
                return False
            slowed = seconds / self.velocity_scale
            point.time_from_start.sec = int(slowed)
            point.time_from_start.nanosec = int((slowed - int(slowed)) * 1e9)
            point.velocities = [value * self.velocity_scale for value in point.velocities]
            point.accelerations = [
                value * self.velocity_scale * self.velocity_scale
                for value in point.accelerations]
            previous = seconds
        return bool(trajectory.joint_trajectory.points)
