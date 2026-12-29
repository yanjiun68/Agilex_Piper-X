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
    """Rotate a 3D vector by a unit quaternion in [x, y, z, w] order."""
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx)]


def quaternion_multiply(left, right):
    """Return the Hamilton product of two [x, y, z, w] quaternions."""
    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    return [w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2]


def rotation_between_vectors(source, destination):
    """Return the shortest-arc unit quaternion [x, y, z, w] rotating source to destination."""
    a = [float(value) for value in source]
    b = [float(value) for value in destination]
    a_norm = math.sqrt(sum(value * value for value in a))
    b_norm = math.sqrt(sum(value * value for value in b))
    if a_norm < 1e-9 or b_norm < 1e-9:
        raise RuntimeError('cannot aim using a zero-length direction')
    a = [value / a_norm for value in a]
    b = [value / b_norm for value in b]
    dot = max(-1.0, min(1.0, sum(a[i] * b[i] for i in range(3))))
    if dot < -0.999999:
        helper = [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]
        axis = [a[1]*helper[2] - a[2]*helper[1],
                a[2]*helper[0] - a[0]*helper[2],
                a[0]*helper[1] - a[1]*helper[0]]
        norm = math.sqrt(sum(value * value for value in axis))
        return [value / norm for value in axis] + [0.0]
    cross = [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
             a[0]*b[1] - a[1]*b[0]]
    quaternion = cross + [1.0 + dot]
    norm = math.sqrt(sum(value * value for value in quaternion))
    return [value / norm for value in quaternion]



class MotionMixin:
    """Reusable MoveIt, Cartesian path, TF lookup, and gripper primitives."""

    def camera_right_offset_target(self, name, target):
        """Return a target shifted along RGB image-right (camera optical +X)."""
        offset = float(self.recipes[name].get('camera_right_offset_m', 0.0))
        if not math.isfinite(offset) or not -0.10 <= offset <= 0.10:
            raise RuntimeError(
                f'{name} camera_right_offset_m must be finite and within [-0.10, 0.10] m')
        shifted = copy.deepcopy(target)
        if abs(offset) < 1e-12:
            return shifted
        q = shifted.pose.orientation
        quaternion = [float(q.x), float(q.y), float(q.z), float(q.w)]
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm < 1e-9 or not math.isfinite(norm):
            raise RuntimeError(f'{name} target has an invalid camera orientation')
        camera_right_in_base = rotate_vector_by_quaternion(
            [offset, 0.0, 0.0], [value / norm for value in quaternion])
        shifted.pose.position.x += camera_right_in_base[0]
        shifted.pose.position.y += camera_right_in_base[1]
        shifted.pose.position.z += camera_right_in_base[2]
        return shifted


    def current_tcp_transform(self, context):
        """Look up planning_frame -> end_effector_link from the TF buffer."""
        try:
            return self.tf_buffer.lookup_transform(
                self.get_parameter('planning_frame').value,
                self.get_parameter('end_effector_link').value,
                rclpy.time.Time())
        except TransformException as exc:
            raise RuntimeError(f'TCP transform unavailable {context}: {exc}') from exc


    def preapproach_pose(self, transform, target_xyz, direction, path):
        """Build a standoff pose backed off along direction with tool_axis_tcp aligned."""
        clearance = float(path['preapproach_clearance_m'])
        pose = PoseStamped()
        pose.header.frame_id = self.get_parameter('planning_frame').value
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = target_xyz[0] - direction[0] * clearance
        pose.pose.position.y = target_xyz[1] - direction[1] * clearance
        pose.pose.position.z = target_xyz[2] - direction[2] * clearance
        current = transform.transform.rotation
        current_q = [current.x, current.y, current.z, current.w]
        current_axis = rotate_vector_by_quaternion(
            path['tool_axis_tcp'], current_q)
        desired_q = quaternion_multiply(
            rotation_between_vectors(current_axis, direction), current_q)
        norm = math.sqrt(sum(value * value for value in desired_q))
        pose.pose.orientation.x = desired_q[0] / norm
        pose.pose.orientation.y = desired_q[1] / norm
        pose.pose.orientation.z = desired_q[2] / norm
        pose.pose.orientation.w = desired_q[3] / norm
        return pose


    def approach_standoff_pose(self, transform, target_xyz, direction, standoff_m):
        """Build a standoff pose along direction while preserving current TCP orientation."""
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
        """Poll a ROS future until done, timed out, or cancelled."""
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancelled:
                return None
            time.sleep(0.02)
        return future.result() if future.done() else None


    def command_gripper(self, width):
        """Send a single-point FollowJointTrajectory goal (opening in metres) to the gripper."""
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


    def gripper_feedback_marker(self):
        """Return a marker that distinguishes post-command gripper feedback."""
        lock = getattr(self, 'data_lock', None)
        if lock is None:
            return None
        with lock:
            return int(getattr(self, 'gripper_feedback_sequence', 0))


    def wait_for_gripper_contact(self, marker, commanded_width, minimum_excess,
                                 timeout_s):
        """Confirm an object stopped the real gripper before its target gap.

        ``True`` means the measured opening is at least ``minimum_excess``
        wider than the close command. ``False`` means fresh feedback says the
        jaws reached the command (empty/too-thin contact); ``None`` means no
        fresh hardware feedback arrived, which must not be treated as a grasp.
        """
        if marker is None or not hasattr(self, 'data_lock'):
            return None
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            with self.data_lock:
                sequence = int(getattr(self, 'gripper_feedback_sequence', 0))
                width = getattr(self, 'gripper_feedback_width', None)
                received_at = float(getattr(self, 'gripper_feedback_time', 0.0))
            if sequence > marker and width is not None and math.isfinite(width):
                # A stale message must not validate a current close command.
                if time.monotonic() - received_at <= float(timeout_s):
                    return width >= float(commanded_width) + float(minimum_excess)
            time.sleep(0.02)
        return None


    def base_move_goal(self):
        """Create a MoveGroup goal populated with configured planning and scaling limits."""
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value
        request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value
        if getattr(self, 'observation_motion', False):
            request.max_velocity_scaling_factor = 0.10
            request.max_acceleration_scaling_factor = 0.10
        request.start_state.is_diff = True
        goal.planning_options = PlanningOptions()
        return goal


    def move_pose(self, pose, orientation_tolerance, tool_roll_tolerance,
                  fixed_positions=None, fixed_joint_indices=(),
                  fixed_joint_tolerance=0.001, bounded_positions=None,
                  bounded_joint_indices=(), bounded_joint_tolerance=0.001):
        """Plan and execute a TCP pose goal with optional fixed or bounded joints."""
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

    def move_position(self, pose, fixed_positions=None, fixed_joint_indices=(),
                      fixed_joint_tolerance=0.001):
        """Move TCP to a position while leaving wrist orientation to MoveIt.

        Optional fixed joints are planned and trajectory-verified exactly as
        in ``move_pose``.  This is useful when a wrist joint is safety
        critical but imposing a full TCP orientation would make an otherwise
        reachable position over-constrained.
        """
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
        fixed_joint_indices = tuple(fixed_joint_indices)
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
        goal.request.goal_constraints = [constraints]
        if fixed_joint_indices:
            return self.plan_and_execute_with_fixed_joints(
                goal, fixed_positions, fixed_joint_indices,
                fixed_joint_tolerance, 'position motion')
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


    def move_pose_with_retries(self, pose, label):
        """Retry move_pose with progressively relaxed orientation and roll tolerances."""
        attempts = (
            (0.10, 0.10),
            (0.15, 0.20),
            (0.25, 0.35),
        )
        for index, (orientation_tolerance, roll_tolerance) in enumerate(attempts, 1):
            self.get_logger().info(
                f'{label} MoveIt attempt {index}/{len(attempts)} '
                f'orientation_tol={orientation_tolerance:.3f} '
                f'roll_tol={roll_tolerance:.3f}')
            if self.move_pose(pose, orientation_tolerance, roll_tolerance):
                return True
        return False


    def move_joints(self, positions, constraint_name):
        """Plan and execute an unconstrained 6-joint target in radians."""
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


    def move_joint1_joint2_joint3_only(self, positions, fixed_positions, tolerance):
        return self.move_selected_joints(
            positions, fixed_positions, tolerance, (1, 2, 3),
            'pnp_fruit_aim_joint1_joint2_joint3_only')

    def move_joints_holding_joint5(self, positions, fixed_positions, tolerance):
        """Move J1--J4/J6 freely while every trajectory point holds J5 fixed."""
        return self.move_selected_joints(
            positions, fixed_positions, tolerance, (1, 2, 3, 4, 6),
            'pnp_hold_joint5_zero')

    def move_joints_holding_joint6(self, positions, fixed_positions, tolerance):
        """Plan a joint target while rejecting a trajectory that changes J6."""
        return self.move_selected_joints(
            positions, fixed_positions, tolerance, (1, 2, 3, 4, 5),
            'pnp_rack_pull_hold_joint6')

    def move_selected_joints(self, positions, fixed_positions, tolerance, movable, label):
        """Execute a planned joint target while trajectory-verifying fixed joints."""
        self.ensure_not_cancelled()
        if len(positions) != 6 or len(fixed_positions) != 6:
            return False
        goal = self.base_move_goal()
        goal.planning_options.plan_only = True
        constraints = Constraints(name=label)
        for index, value in enumerate(positions, 1):
            joint = JointConstraint()
            joint.joint_name = f'joint{index}'
            joint.position = float(value)
            joint.tolerance_above = 0.001
            joint.tolerance_below = 0.001
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        goal.request.goal_constraints = [constraints]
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
        joint_trajectory = trajectory.joint_trajectory
        required_names = {f'joint{i}' for i in range(1, 7)}
        if (not joint_trajectory.points or
                not required_names.issubset(set(joint_trajectory.joint_names))):
            return False
        indexes = {name: joint_trajectory.joint_names.index(name)
                   for name in required_names}
        for point in joint_trajectory.points:
            if len(point.positions) != len(joint_trajectory.joint_names):
                return False
            if not all(math.isfinite(v) for v in point.positions):
                return False
            for joint_index in set(range(1, 7)) - set(movable):
                if abs(point.positions[indexes[f'joint{joint_index}']] -
                       float(fixed_positions[joint_index - 1])) > tolerance:
                    self.get_logger().error(
                        f'Rejected {label}: joint{joint_index} would move')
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


    def execute_move_group(self, goal):
        """Send a MoveGroup goal and wait for completion (cancelling views on abort)."""
        if not self.move_client.wait_for_server(timeout_sec=3.0):
            return False
        handle = self.wait_future(self.move_client.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted:
            return False
        self.active_goal_handle = handle
        is_view = getattr(self, 'stage', '') == 'MOVING_TO_VIEW'
        if is_view and self.view_cancel_requested:
            handle.cancel_goal_async()
        completion = handle.get_result_async()
        result = self.wait_future(completion, 45.0)
        if is_view and result is None:
            handle.cancel_goal_async()
            self.wait_future(completion, 5.0)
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
        """Compute, validate, time-scale, and execute a collision-aware Cartesian path."""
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
                        'Cartesian collision diagnostic: planning-scene collision '
                        'checking is blocking this path; inspect collision link pairs, fixed '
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
        # Retime MoveIt's Cartesian solution uniformly by velocity_scale
        # (time / scale, velocity * scale, acceleration * scale^2).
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
        """Return the latest 6 arm joint angles [J1..J6] in radians or raise."""
        with self.data_lock:
            positions = [self.joints.get(f'joint{i}') for i in range(1, 7)]
        if any(value is None for value in positions):
            raise RuntimeError(f'arm joint feedback unavailable {label}')
        return [float(value) for value in positions]


    def arm_feedback_marker(self):
        """Snapshot arm-feedback sequence before a motion that needs verification."""
        with self.data_lock:
            return int(getattr(self, 'arm_feedback_sequence', 0))


    def wait_for_joint_angle(self, marker, joint_index, target_rad, tolerance_rad,
                             timeout_s=1.0):
        """Wait for fresh feedback and verify one revolute joint's wrapped angle.

        ``True`` means the hardware reported the requested angle; ``False``
        means it reported a different value; ``None`` means no fresh feedback
        arrived.  The latter must never validate a safety-critical constraint.
        """
        if marker is None or not 1 <= int(joint_index) <= 6:
            return None
        deadline = time.monotonic() + float(timeout_s)
        joint_name = f'joint{int(joint_index)}'
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            with self.data_lock:
                sequence = int(getattr(self, 'arm_feedback_sequence', 0))
                received_at = float(getattr(self, 'arm_feedback_time', 0.0))
                actual = self.joints.get(joint_name)
            if sequence > marker and actual is not None and math.isfinite(float(actual)):
                if time.monotonic() - received_at <= float(timeout_s):
                    error = math.atan2(math.sin(float(actual) - float(target_rad)),
                                       math.cos(float(actual) - float(target_rad)))
                    return abs(error) <= float(tolerance_rad)
            time.sleep(0.02)
        return None
