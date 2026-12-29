"""Shared MoveIt and gripper primitives; no object dispatch."""
import copy
import math
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, OrientationConstraint, PlanningOptions, PositionConstraint
from moveit_msgs.srv import GetCartesianPath
from shape_msgs.msg import SolidPrimitive
from tf2_ros import TransformException
from trajectory_msgs.msg import JointTrajectoryPoint


def rotate_vector_by_quaternion(vector, quaternion):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx)]


class MotionMixin:
    def current_tcp_transform(self, context):
        try:
            return self.tf_buffer.lookup_transform(
                self.get_parameter('planning_frame').value,
                self.get_parameter('end_effector_link').value,
                rclpy.time.Time())
        except TransformException as exc:
            raise RuntimeError(f'TCP transform unavailable {context}: {exc}') from exc


    def approach_standoff_pose(self, transform, target_xyz, direction, standoff_m):
        pose = PoseStamped()
        pose.header.frame_id = self.get_parameter('planning_frame').value
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = target_xyz[0] - direction[0] * float(standoff_m)
        pose.pose.position.y = target_xyz[1] - direction[1] * float(standoff_m)
        pose.pose.position.z = target_xyz[2] - direction[2] * float(standoff_m)
        pose.pose.orientation = copy.deepcopy(transform.transform.rotation)
        return pose


    def valid_target(self, pose):
        return self.pose_in_bounds(pose, 'workspace_min', 'workspace_max')


    def valid_tcp_pose(self, pose):
        return self.pose_in_bounds(pose, 'tcp_workspace_min', 'tcp_workspace_max')


    def pose_in_bounds(self, pose, minimum, maximum):
        low = self.get_parameter(minimum).value
        high = self.get_parameter(maximum).value
        xyz = [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))


    def bounds_message(self, label, pose, minimum='workspace_min', maximum='workspace_max'):
        low = [float(value) for value in self.get_parameter(minimum).value]
        high = [float(value) for value in self.get_parameter(maximum).value]
        xyz = (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z)
        return (f'{label} outside workspace: xyz=[{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}], '
                f'allowed x[{low[0]:.3f}, {high[0]:.3f}] '
                f'y[{low[1]:.3f}, {high[1]:.3f}] z[{low[2]:.3f}, {high[2]:.3f}]')


    def ensure_not_cancelled(self):
        if self.cancelled:
            raise RuntimeError('cancelled')


    def wait_future(self, future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancelled:
                return None
            time.sleep(0.02)
        return future.result() if future.done() else None


    def command_gripper(self, width):
        self.ensure_not_cancelled()
        if not self.gripper_client.wait_for_server(timeout_sec=3.0):
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ['gripper']
        point = JointTrajectoryPoint()
        point.positions = [float(width)]
        duration = float(self.get_parameter('gripper_motion_s').value)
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
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value
        request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value
        request.start_state.is_diff = True
        goal.planning_options = PlanningOptions()
        return goal


    def move_pose(self, pose, orientation_tolerance, tool_roll_tolerance,
                  fixed_positions=None, fixed_joint_indices=(),
                  fixed_joint_tolerance=0.001, bounded_positions=None,
                  bounded_joint_indices=(), bounded_joint_tolerance=0.001):
        self.ensure_not_cancelled()
        goal = self.base_move_goal()
        constraints = Constraints()
        position = PositionConstraint()
        position.header = pose.header
        position.link_name = self.get_parameter('end_effector_link').value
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
        orientation.parameterization = OrientationConstraint.ROTATION_VECTOR
        orientation.absolute_x_axis_tolerance = float(orientation_tolerance)
        orientation.absolute_y_axis_tolerance = float(orientation_tolerance)
        orientation.absolute_z_axis_tolerance = float(tool_roll_tolerance)
        orientation.weight = 1.0
        constraints.position_constraints = [position]
        constraints.orientation_constraints = [orientation]
        fixed_joint_indices = tuple(fixed_joint_indices)
        bounded_joint_indices = tuple(bounded_joint_indices)
        if fixed_joint_indices:
            if fixed_positions is None or len(fixed_positions) != 6:
                return False
            for index in fixed_joint_indices:
                if index not in range(1, 7):
                    return False
                joint = JointConstraint()
                joint.joint_name = f'joint{index}'
                joint.position = float(fixed_positions[index - 1])
                joint.tolerance_above = float(fixed_joint_tolerance)
                joint.tolerance_below = float(fixed_joint_tolerance)
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)
        if bounded_joint_indices:
            if bounded_positions is None or len(bounded_positions) != 6:
                return False
            if (set(fixed_joint_indices) & set(bounded_joint_indices) or
                    not 0.0 < float(bounded_joint_tolerance) <= math.pi):
                return False
            for index in bounded_joint_indices:
                if index not in range(1, 7):
                    return False
                joint = JointConstraint()
                joint.joint_name = f'joint{index}'
                joint.position = float(bounded_positions[index - 1])
                joint.tolerance_above = float(bounded_joint_tolerance)
                joint.tolerance_below = float(bounded_joint_tolerance)
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)
        goal.request.goal_constraints = [constraints]
        if bounded_joint_indices:
            return self.plan_and_execute_with_joint_bounds(
                goal, fixed_positions, fixed_joint_indices, fixed_joint_tolerance,
                bounded_positions, bounded_joint_indices, bounded_joint_tolerance,
                'pose motion')
        if fixed_joint_indices:
            return self.plan_and_execute_with_fixed_joints(
                goal, fixed_positions, fixed_joint_indices,
                fixed_joint_tolerance, 'pose motion')
        return self.execute_move_group(goal)

    def move_position(self, pose):
        """Move TCP to a position while leaving wrist orientation to MoveIt."""
        self.ensure_not_cancelled()
        goal = self.base_move_goal()
        constraints = Constraints()
        position = PositionConstraint()
        position.header = pose.header
        position.link_name = self.get_parameter('end_effector_link').value
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]
        position.constraint_region.primitives = [sphere]
        position.constraint_region.primitive_poses = [pose.pose]
        position.weight = 1.0
        constraints.position_constraints = [position]
        goal.request.goal_constraints = [constraints]
        return self.execute_move_group(goal)

    def trajectory_stays_within_joint_bounds(self, trajectory, positions,
                                              joint_indices, tolerance, label):
        """Reject a trajectory before execution if a bounded joint leaves its window."""
        if positions is None or len(positions) != 6:
            return False
        indexes = tuple(joint_indices)
        if (not indexes or any(index not in range(1, 7) for index in indexes) or
                not 0.0 < float(tolerance) <= math.pi):
            return False
        joint_trajectory = trajectory.joint_trajectory
        required_names = {f'joint{index}' for index in indexes}
        if (not joint_trajectory.points or
                not required_names.issubset(set(joint_trajectory.joint_names))):
            return False
        names = {name: joint_trajectory.joint_names.index(name)
                 for name in required_names}
        for point in joint_trajectory.points:
            if len(point.positions) != len(joint_trajectory.joint_names):
                return False
            for joint_index in indexes:
                actual = point.positions[names[f'joint{joint_index}']]
                expected = float(positions[joint_index - 1])
                if not math.isfinite(actual) or abs(actual - expected) > tolerance:
                    self.get_logger().error(
                        f'Rejected {label}: joint{joint_index} leaves its allowed window')
                    return False
        return True


    def plan_and_execute_with_joint_bounds(self, goal, fixed_positions,
                                            fixed_joint_indices, fixed_tolerance,
                                            bounded_positions, bounded_joint_indices,
                                            bounded_tolerance, label):
        """Plan and execute only if exact and bounded joint requirements hold."""
        goal.planning_options.plan_only = True
        if not self.move_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 45.0)
        self.active_goal_handle = None
        if not result or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            return False
        trajectory = result.result.planned_trajectory
        if (fixed_joint_indices and not self.trajectory_keeps_joints(
                trajectory, fixed_positions, fixed_joint_indices,
                fixed_tolerance, label)):
            return False
        if not self.trajectory_stays_within_joint_bounds(
                trajectory, bounded_positions, bounded_joint_indices,
                bounded_tolerance, label):
            return False
        execute = ExecuteTrajectory.Goal()
        execute.trajectory = trajectory
        if not self.execute_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.execute_client.send_goal_async(execute), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 30.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)


    def move_joints(self, positions, constraint_name):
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


    def execute_move_group(self, goal):
        if not self.move_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 45.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)


    def plan_cartesian(self, destination, avoid_collisions):
        """Compute a Cartesian path; this helper never executes its result."""
        request = GetCartesianPath.Request()
        request.header = destination.header
        request.header.stamp = self.get_clock().now().to_msg()
        request.start_state.is_diff = True
        request.group_name = self.get_parameter('arm_group').value
        request.link_name = self.get_parameter('end_effector_link').value
        request.waypoints = [destination.pose]
        request.max_step = float(self.get_parameter('cartesian_step_m').value)
        request.jump_threshold = float(self.get_parameter('cartesian_jump_threshold').value)
        request.avoid_collisions = bool(avoid_collisions)
        return self.wait_future(self.cartesian_client.call_async(request), 8.0)


    def move_cartesian(self, destination, fixed_positions=None,
                       fixed_joint_indices=(), fixed_joint_tolerance=0.001):
        self.ensure_not_cancelled()
        if not self.cartesian_client.wait_for_service(timeout_sec=3.0):
            return False
        response = self.plan_cartesian(destination, True)
        if not response or response.error_code.val != MoveItErrorCodes.SUCCESS:
            return False
        minimum_fraction = float(self.get_parameter('cartesian_min_fraction').value)
        if response.fraction < minimum_fraction:
            self.get_logger().warn(f'Cartesian path fraction {response.fraction:.3f} is too low')
            # Diagnose a collision-limited path using the identical start,
            # destination and interpolation settings.  The collision-ignored
            # solution is intentionally discarded and can never be executed.
            diagnostic = self.plan_cartesian(destination, False)
            if (diagnostic and
                    diagnostic.error_code.val == MoveItErrorCodes.SUCCESS):
                self.get_logger().warn(
                    'Cartesian collision diagnostic PLAN_ONLY_NOT_EXECUTED: '
                    f'avoid_collisions=true fraction={response.fraction:.3f}; '
                    f'avoid_collisions=false fraction={diagnostic.fraction:.3f}')
                if diagnostic.fraction >= minimum_fraction:
                    self.get_logger().warn(
                        'Cartesian collision diagnostic: collision checking is '
                        'blocking this path; inspect collision link pairs, fixed '
                        'table geometry, and robot self-collision')
                else:
                    self.get_logger().warn(
                        'Cartesian collision diagnostic: collision checking alone does '
                        'not explain the incomplete path; inspect IK/joint limits')
            else:
                self.get_logger().warn(
                    'Cartesian collision diagnostic unavailable; no trajectory executed')
            return False
        trajectory = response.solution
        fixed_joint_indices = tuple(fixed_joint_indices)
        if fixed_joint_indices and not self.trajectory_keeps_joints(
                trajectory, fixed_positions, fixed_joint_indices,
                fixed_joint_tolerance, 'Cartesian motion'):
            return False
        scale = float(self.get_parameter('velocity_scale').value)
        if not 0.0 < scale <= 1.0:
            return False
        for point in trajectory.joint_trajectory.points:
            seconds = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            slowed = seconds / scale
            point.time_from_start.sec = int(slowed)
            point.time_from_start.nanosec = int((slowed - int(slowed)) * 1e9)
            point.velocities = [value * scale for value in point.velocities]
            point.accelerations = [value * scale * scale for value in point.accelerations]
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        if not self.execute_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.execute_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 30.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)


    def trajectory_keeps_joints(self, trajectory, fixed_positions,
                                fixed_joint_indices, tolerance, label):
        """Return false before execution when a constrained joint would move."""
        if fixed_positions is None or len(fixed_positions) != 6:
            return False
        indexes = tuple(fixed_joint_indices)
        if not indexes or any(index not in range(1, 7) for index in indexes):
            return False
        joint_trajectory = trajectory.joint_trajectory
        required_names = {f'joint{index}' for index in indexes}
        if (not joint_trajectory.points or
                not required_names.issubset(set(joint_trajectory.joint_names))):
            return False
        names = {name: joint_trajectory.joint_names.index(name)
                 for name in required_names}
        for point in joint_trajectory.points:
            if len(point.positions) != len(joint_trajectory.joint_names):
                return False
            for joint_index in indexes:
                actual = point.positions[names[f'joint{joint_index}']]
                expected = float(fixed_positions[joint_index - 1])
                if not math.isfinite(actual) or abs(actual - expected) > tolerance:
                    self.get_logger().error(
                        f'Rejected {label}: joint{joint_index} would move')
                    return False
        return True


    def plan_and_execute_with_fixed_joints(self, goal, fixed_positions,
                                           fixed_joint_indices, tolerance, label):
        """Plan first and execute only if every trajectory point holds fixed joints."""
        goal.planning_options.plan_only = True
        if not self.move_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 45.0)
        self.active_goal_handle = None
        if not result or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            return False
        trajectory = result.result.planned_trajectory
        if not self.trajectory_keeps_joints(
                trajectory, fixed_positions, fixed_joint_indices, tolerance, label):
            return False
        execute = ExecuteTrajectory.Goal()
        execute.trajectory = trajectory
        if not self.execute_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.execute_client.send_goal_async(execute), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        result = self.wait_future(handle.get_result_async(), 30.0)
        self.active_goal_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)


    def current_arm_positions(self, label):
        with self.data_lock:
            positions = [self.joints.get(f'joint{i}') for i in range(1, 7)]
        if any(value is None for value in positions):
            raise RuntimeError(f'arm joint feedback unavailable {label}')
        return [float(value) for value in positions]
