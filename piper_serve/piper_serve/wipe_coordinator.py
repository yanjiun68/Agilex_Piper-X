#!/usr/bin/env python3
"""Towel grasping and table-wiping actions; the AGX arm packages are untouched."""
import copy
import math
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped, TransformStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PositionConstraint)
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import (ActionClient, ActionServer, CancelResponse,
                          GoalResponse)
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from piper_serve_interfaces.action import (GraspTowel, ReleaseGripper,
                                              WipeTable)


def rotate(vector, quaternion):
    """Rotate a 3D vector by unit quaternion [x, y, z, w]."""
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return [vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx]


def multiply(left, right):
    """Compose two quaternions given in [x, y, z, w] order."""
    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    return [w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2]


def rotation_between(source, destination):
    """Return the shortest-arc quaternion [x, y, z, w] aligning source with destination."""
    source_norm = math.sqrt(sum(value * value for value in source))
    destination_norm = math.sqrt(sum(value * value for value in destination))
    if source_norm < 1e-9 or destination_norm < 1e-9:
        raise RuntimeError('cannot align a zero-length vector')
    source = [value / source_norm for value in source]
    destination = [value / destination_norm for value in destination]
    dot = max(-1.0, min(1.0, sum(source[i] * destination[i] for i in range(3))))
    if dot < -0.999999:
        # 180-degree rotation: pick an orthogonal helper axis to avoid a zero cross product.
        helper = [1.0, 0.0, 0.0] if abs(source[0]) < 0.9 else [0.0, 1.0, 0.0]
        axis = [source[1]*helper[2] - source[2]*helper[1],
                source[2]*helper[0] - source[0]*helper[2],
                source[0]*helper[1] - source[1]*helper[0]]
        norm = math.sqrt(sum(value * value for value in axis))
        return [value / norm for value in axis] + [0.0]
    cross = [source[1]*destination[2] - source[2]*destination[1],
             source[2]*destination[0] - source[0]*destination[2],
             source[0]*destination[1] - source[1]*destination[0]]
    result = cross + [1.0 + dot]
    norm = math.sqrt(sum(value * value for value in result))
    return [value / norm for value in result]


class WipeCoordinator(Node):
    """Action server coordinating grasp, six-pass wipe, and gripper-release motions."""

    def __init__(self):
        super().__init__('agx_wipe_table_coordinator')
        defaults = {
            'arm_group': 'arm', 'planning_frame': 'base_link', 'end_effector_link': 'tcp_link',
            'target_topic': '/agx_wipe_table/towel_pose',
            'startup_ready_topic': '/agx_wipe_table/ready_state_reached',
            'joint_state_topic': '/feedback/joint_states',
            'gripper_action': '/gripper_controller/follow_joint_trajectory',
            'cartesian_service': '/compute_cartesian_path', 'execute_action': '/execute_trajectory',
            'require_startup_ready': True, 'planning_time_s': 6.0, 'velocity_scale': 0.30,
            'acceleration_scale': 0.15, 'gripper_open_m': 0.0995, 'gripper_closed_m': 0.0,
            'gripper_motion_s': 2.0, 'target_max_age_s': 10.0, 'grasp_axis_tcp': [0., 0., 1.],
            'pregrasp_distance_m': .10, 'preapproach_distance_m': .02,
            'final_approach_distance_m': .02, 'cartesian_step_m': .005,
            # A vision point on a towel is very close to the table: never use
            # it as a TCP contact pose in normal position-controlled operation.
            # A vision point on a towel is very close to the table: never use
            # it as a TCP contact pose in normal position-controlled operation.
            'safe_grasp_enabled': True, 'min_target_standoff_m': .06,
            'min_vertical_clearance_m': .05,
            'cartesian_min_fraction': .95, 'cartesian_jump_threshold': 0.0,
            'workspace_min': [-1.2, -1.2, -.5], 'workspace_max': [1.2, 1.2, 1.5],
            'tcp_workspace_min': [.15, -.45, 0.], 'tcp_workspace_max': [.65, .45, .6],
            # Allows only normal camera/TF floating-point noise at a workspace boundary.
            'bounds_tolerance_m': .005,
            'camera_extrinsics_configured': False, 'tcp_configured': False,
            'wipe_point_1': [0.] * 6, 'wipe_point_2': [0.] * 6,
            'wipe_point_3': [0.] * 6, 'home_arm_positions': [0.] * 6,
        }
        for name, value in defaults.items(): self.declare_parameter(name, value)
        self.callback_group = ReentrantCallbackGroup()
        self.move = ActionClient(self, MoveGroup, '/move_action', callback_group=self.callback_group)
        self.execute = ActionClient(self, ExecuteTrajectory, self.get_parameter('execute_action').value,
                                    callback_group=self.callback_group)
        self.gripper = ActionClient(self, FollowJointTrajectory, self.get_parameter('gripper_action').value,
                                    callback_group=self.callback_group)
        self.cartesian = self.create_client(GetCartesianPath, self.get_parameter('cartesian_service').value,
                                            callback_group=self.callback_group)
        self.tf_buffer = Buffer(); self.tf_listener = TransformListener(self.tf_buffer, self)
        self.frozen_pub = StaticTransformBroadcaster(self)
        self.status = self.create_publisher(String, '/agx_wipe_table/state', 10)
        self.create_subscription(PoseStamped, self.get_parameter('target_topic').value, self.on_target, 10)
        self.create_subscription(Bool, '/agx_wipe_table/towel_stable', self.on_stable, 10)
        self.create_subscription(Bool, '/agx_wipe_table/towel_locked', self.on_locked, 10)
        self.create_subscription(JointState, self.get_parameter('joint_state_topic').value, self.on_joints, 20)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, self.get_parameter('startup_ready_topic').value, self.on_ready, qos)
        self.wipe_server = ActionServer(
            self, WipeTable, '/agx_wipe_table/wipe', self.execute_wipe,
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback,
            callback_group=self.callback_group)
        self.release_server = ActionServer(
            self, ReleaseGripper, '/agx_wipe_table/release', self.execute_release,
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback,
            callback_group=self.callback_group)
        self.grasp_server = ActionServer(
            self, GraspTowel, '/agx_wipe_table/grasp', self.execute_grasp,
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback,
            callback_group=self.callback_group)
        # Single-action guard shared across all three action servers.
        self.motion_lock = threading.Lock(); self.target = None; self.stable = self.locked = self.ready = False
        self.joints = {}; self.running = False; self.cancel_requested = False
        self.active_motion_handle = None; self.set_state('IDLE')

    def set_state(self, value):
        self.status.publish(String(data=value)); self.get_logger().info(value)
    def on_target(self, msg): self.target = copy.deepcopy(msg)
    def on_stable(self, msg): self.stable = bool(msg.data)
    def on_locked(self, msg): self.locked = bool(msg.data)
    def on_ready(self, msg): self.ready = bool(msg.data)
    def on_joints(self, msg): self.joints.update(dict(zip(msg.name, msg.position)))
    def errors(self, need_cartesian=False):
        """Return prerequisite failures preventing motion execution."""
        errors = []
        if not ({f'joint{i}' for i in range(1, 7)} | {'gripper'}).issubset(self.joints): errors.append('complete real joint feedback is unavailable')
        if self.get_parameter('require_startup_ready').value and not self.ready: errors.append('Step 1 has not reached wipe-ready')
        if not self.move.server_is_ready(): errors.append('/move_action unavailable')
        if not self.gripper.server_is_ready(): errors.append('gripper trajectory action unavailable')
        if need_cartesian and not self.execute.server_is_ready(): errors.append('execute trajectory action unavailable')
        if need_cartesian and not self.cartesian.service_is_ready(): errors.append('Cartesian path service unavailable')
        return errors

    def goal_callback(self, _goal_request):
        with self.motion_lock:
            if self.running:
                self.get_logger().warn('action goal rejected: motion busy')
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle):
        """Flag cancellation and forward it to any active MoveIt/gripper goal."""
        self.cancel_requested = True
        if self.active_motion_handle is not None:
            self.active_motion_handle.cancel_goal_async()
        return CancelResponse.ACCEPT

    def begin_action(self, need_cartesian=False):
        """Atomically verify prerequisites and mark the coordinator busy."""
        with self.motion_lock:
            if self.running:
                return 'motion busy'
            errors = self.errors(need_cartesian)
            if errors:
                return '; '.join(errors)
            self.running = True
            self.cancel_requested = False
            self.active_motion_handle = None
        return None

    def end_action(self):
        with self.motion_lock:
            self.running = False
            self.active_motion_handle = None

    def report(self, goal_handle, feedback_type, state, current_step, total_steps):
        self.set_state(state)
        feedback = feedback_type()
        feedback.state = state
        feedback.current_step = current_step
        feedback.total_steps = total_steps
        feedback.progress = float(current_step) / total_steps if total_steps else 0.0
        goal_handle.publish_feedback(feedback)

    def completed(self, goal_handle, action_type, success, message):
        result = action_type.Result()
        result.success = bool(success)
        result.message = message
        if self.cancel_requested or goal_handle.is_cancel_requested:
            goal_handle.canceled()
            result.success = False
            result.message = 'cancelled'
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def ensure_not_cancelled(self):
        if self.cancel_requested:
            raise RuntimeError('cancelled')

    def execute_wipe(self, goal_handle):
        """Run two passes over wipe_point_1..3 followed by returning to home."""
        error = self.begin_action()
        if error:
            return self.completed(goal_handle, WipeTable, False, error)
        try:
            sequence = ('wipe_point_1', 'wipe_point_2', 'wipe_point_3', 'wipe_point_1', 'wipe_point_2', 'wipe_point_3')
            for number, name in enumerate(sequence, 1):
                self.ensure_not_cancelled()
                self.report(goal_handle, WipeTable.Feedback, f'WIPE_{number}_OF_6', number, 7)
                if not self.move_joints(self.get_parameter(name).value, name): raise RuntimeError(f'failed to reach {name}')
            self.ensure_not_cancelled()
            self.report(goal_handle, WipeTable.Feedback, 'MOVEIT_HOME', 7, 7)
            if not self.move_joints(self.get_parameter('home_arm_positions').value, 'home'): raise RuntimeError('failed to reach MoveIt home goal state')
            self.report(goal_handle, WipeTable.Feedback, 'WIPE_DONE_HOME', 7, 7)
            return self.completed(goal_handle, WipeTable, True, 'wipe complete; arm reached home')
        except Exception as exc:
            self.set_state(f'ERROR: {exc}')
            return self.completed(goal_handle, WipeTable, False, str(exc))
        finally:
            self.end_action()

    def execute_release(self, goal_handle):
        """Open the gripper to the configured release width."""
        error = self.begin_action()
        if error:
            return self.completed(goal_handle, ReleaseGripper, False, error)
        try:
            self.report(goal_handle, ReleaseGripper.Feedback, 'OPEN_GRIPPER', 0, 1)
            if not self.command_gripper(self.get_parameter('gripper_open_m').value): raise RuntimeError('gripper open failed')
            self.report(goal_handle, ReleaseGripper.Feedback, 'RELEASED', 1, 1)
            return self.completed(goal_handle, ReleaseGripper, True, 'gripper opened')
        except Exception as exc:
            self.set_state(f'ERROR: {exc}')
            return self.completed(goal_handle, ReleaseGripper, False, str(exc))
        finally:
            self.end_action()

    def execute_grasp(self, goal_handle):
        """Validate the locked towel pose and execute open -> pregrasp -> approach -> close."""
        error = self.begin_action(need_cartesian=True)
        if error:
            return self.completed(goal_handle, GraspTowel, False, error)
        try:
            self.report(goal_handle, GraspTowel.Feedback, 'WAIT_TOWEL', 0, 5)
            target, error = self.valid_towel_target()
            if error:
                raise RuntimeError(error)
            self.freeze_towel(target); pregrasp, preapproach, final = self.grasp_poses(target)
            for name, pose in [('pregrasp', pregrasp), ('preapproach', preapproach), ('final grasp', final)]:
                if not self.in_bounds(pose, 'tcp_workspace_min', 'tcp_workspace_max'):
                    raise RuntimeError(self.bounds_message(name, pose, 'tcp_workspace_min', 'tcp_workspace_max'))
            self.report(goal_handle, GraspTowel.Feedback, 'OPEN_GRIPPER', 1, 5)
            if not self.command_gripper(self.get_parameter('gripper_open_m').value): raise RuntimeError('gripper open failed')
            self.ensure_not_cancelled()
            self.report(goal_handle, GraspTowel.Feedback, 'PREGRASP_10CM', 2, 5)
            # The first movement may require a large translation and orientation
            # change. Use the normal MoveIt planner here, not a Cartesian path.
            if not self.move_pose(pregrasp): raise RuntimeError('could not reach pregrasp')
            self.ensure_not_cancelled()
            self.report(goal_handle, GraspTowel.Feedback, 'PREAPPROACH_SAFE_CLEARANCE', 3, 5)
            if not self.same_position(pregrasp, preapproach) and not self.move_cartesian(preapproach):
                raise RuntimeError('could not reach safe preapproach')
            self.ensure_not_cancelled()
            self.report(goal_handle, GraspTowel.Feedback, 'FINAL_SAFE_STANDOFF', 4, 5)
            if not self.same_position(preapproach, final) and not self.move_cartesian(final):
                raise RuntimeError('could not complete safe final approach')
            self.ensure_not_cancelled()
            self.report(goal_handle, GraspTowel.Feedback, 'CLOSE_GRIPPER', 5, 5)
            if not self.command_gripper(self.get_parameter('gripper_closed_m').value): raise RuntimeError('gripper close failed')
            self.report(goal_handle, GraspTowel.Feedback, 'TOWEL_GRASPED', 5, 5)
            return self.completed(goal_handle, GraspTowel, True, 'towel grasped')
        except Exception as exc:
            self.set_state(f'ERROR: {exc}')
            return self.completed(goal_handle, GraspTowel, False, str(exc))
        finally:
            self.end_action()

    def valid_towel_target(self):
        """Validate configuration flags, stability/lock state, frame, age, and workspace bounds."""
        if not self.get_parameter('camera_extrinsics_configured').value: return None, 'camera extrinsics are not configured'
        if not self.get_parameter('tcp_configured').value: return None, 'TCP offset is not configured'
        if not self.target or not self.stable or not self.locked: return None, 'no stable locked towel target'
        target = copy.deepcopy(self.target)
        if target.header.frame_id != self.get_parameter('planning_frame').value: return None, 'towel target is not in base_link'
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(target.header.stamp)).nanoseconds / 1e9
        if age < -.1 or age > self.get_parameter('target_max_age_s').value: return None, 'towel target is stale'
        if not self.in_bounds(target, 'workspace_min', 'workspace_max'): return None, self.bounds_message('towel target', target)
        return target, None
    def freeze_towel(self, target):
        """Publish the snapshot towel pose as a static TF frame for debugging."""
        frozen = TransformStamped(); frozen.header = copy.deepcopy(target.header); frozen.header.stamp = self.get_clock().now().to_msg()
        frozen.child_frame_id = 'agx_wip e_table_frozen_towel'; frozen.transform.translation.x = target.pose.position.x; frozen.transform.translation.y = target.pose.position.y; frozen.transform.translation.z = target.pose.position.z; frozen.transform.rotation = copy.deepcopy(target.pose.orientation); self.frozen_pub.sendTransform(frozen)

    def grasp_poses(self, target):
        """Compute pregrasp, preapproach, and final poses along the current-TCP-to-target ray."""
        try: transform = self.tf_buffer.lookup_transform(self.get_parameter('planning_frame').value, self.get_parameter('end_effector_link').value, rclpy.time.Time())
        except TransformException as exc: raise RuntimeError(f'current TCP transform unavailable: {exc}') from exc
        current = transform.transform.translation; vector = [target.pose.position.x-current.x, target.pose.position.y-current.y, target.pose.position.z-current.z]
        distance = math.sqrt(sum(value*value for value in vector)); pregrasp = float(self.get_parameter('pregrasp_distance_m').value)
        if distance <= pregrasp: raise RuntimeError('towel is too close to form the 10 cm pregrasp')
        direction = [value/distance for value in vector]; current_q = transform.transform.rotation; q = [current_q.x, current_q.y, current_q.z, current_q.w]
        aimed = multiply(rotation_between(rotate(self.get_parameter('grasp_axis_tcp').value, q), direction), q)
        def pose(standoff):
            result = PoseStamped(); result.header.frame_id = self.get_parameter('planning_frame').value; result.header.stamp = self.get_clock().now().to_msg()
            result.pose.position.x = target.pose.position.x-direction[0]*standoff; result.pose.position.y = target.pose.position.y-direction[1]*standoff; result.pose.position.z = target.pose.position.z-direction[2]*standoff; result.pose.orientation.x, result.pose.orientation.y, result.pose.orientation.z, result.pose.orientation.w = aimed
            return result
        preapproach = float(self.get_parameter('preapproach_distance_m').value)
        final_distance = float(self.get_parameter('final_approach_distance_m').value)
        if final_distance > preapproach:
            raise RuntimeError('final_approach_distance_m cannot exceed preapproach_distance_m')
        final_standoff = preapproach - final_distance
        if self.get_parameter('safe_grasp_enabled').value:
            # The target is a depth point on the towel/table.  Maintain both a
            # radial standoff and a base-frame Z clearance above it.  A nearly
            # horizontal or upward approach cannot provide table clearance.
            downward = -direction[2]
            if downward <= 1e-3:
                raise RuntimeError('safe grasp rejected: target is not below the TCP')
            safe_standoff = max(
                float(self.get_parameter('min_target_standoff_m').value),
                float(self.get_parameter('min_vertical_clearance_m').value) / downward)
            if safe_standoff >= distance:
                raise RuntimeError(
                    f'safe grasp rejected: TCP is only {distance:.3f} m from the target; '
                    f'requires at least {safe_standoff:.3f} m standoff')
            pregrasp = max(pregrasp, safe_standoff)
            preapproach = max(preapproach, safe_standoff)
            final_standoff = max(final_standoff, safe_standoff)
        # A zero-standoff final pose would command the TCP to the table-level
        # depth point.  Keep the final pose above it unless a separate,
        # force-controlled grasp implementation is added.
        return pose(pregrasp), pose(preapproach), pose(final_standoff)

    @staticmethod
    def same_position(first, second, tolerance=1e-4):
        a, b = first.pose.position, second.pose.position
        return ((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2) ** .5 <= tolerance
    def in_bounds(self, pose, minimum, maximum):
        low, high = self.get_parameter(minimum).value, self.get_parameter(maximum).value; p = pose.pose.position
        tolerance = float(self.get_parameter('bounds_tolerance_m').value)
        return (tolerance >= 0.0 and len(low) == len(high) == 3 and
                all(float(low[i]) - tolerance <= (p.x, p.y, p.z)[i] <=
                    float(high[i]) + tolerance for i in range(3)))
    def bounds_message(self, name, pose, minimum='workspace_min', maximum='workspace_max'):
        low, high = self.get_parameter(minimum).value, self.get_parameter(maximum).value; p = pose.pose.position
        return f'{name} outside workspace: [{p.x:.3f}, {p.y:.3f}, {p.z:.3f}], allowed x[{low[0]:.3f},{high[0]:.3f}] y[{low[1]:.3f},{high[1]:.3f}] z[{low[2]:.3f},{high[2]:.3f}]'

    def wait(self, future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancel_requested:
                return None
            time.sleep(.02)
        return future.result() if future.done() else None
    def command_gripper(self, width):
        if not self.gripper.wait_for_server(timeout_sec=3.0): return False
        goal = FollowJointTrajectory.Goal(); goal.trajectory.joint_names = ['gripper']; point = JointTrajectoryPoint(); point.positions = [float(width)]
        seconds = float(self.get_parameter('gripper_motion_s').value); point.time_from_start.sec = int(seconds); point.time_from_start.nanosec = int((seconds-int(seconds))*1e9); goal.trajectory.points = [point]
        handle = self.wait(self.gripper.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted: return False
        self.active_motion_handle = handle
        result = self.wait(handle.get_result_async(), seconds + 5.0)
        if self.active_motion_handle is handle: self.active_motion_handle = None
        return bool(result and result.result.error_code == 0)
    def move_pose(self, pose):
        """Plan the long movement to pregrasp with MoveIt, including collision checks."""
        if not self.move.wait_for_server(timeout_sec=3.0): return False
        goal = MoveGroup.Goal(); request = goal.request
        request.group_name = self.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value
        request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value
        request.start_state.is_diff = True
        constraints = Constraints(name='pregrasp')
        position = PositionConstraint(); position.header = pose.header
        position.link_name = self.get_parameter('end_effector_link').value
        sphere = SolidPrimitive(); sphere.type = SolidPrimitive.SPHERE; sphere.dimensions = [0.005]
        position.constraint_region.primitives = [sphere]
        position.constraint_region.primitive_poses = [pose.pose]
        position.weight = 1.0
        orientation = OrientationConstraint(); orientation.header = pose.header
        orientation.link_name = position.link_name; orientation.orientation = pose.pose.orientation
        orientation.absolute_x_axis_tolerance = 0.06
        orientation.absolute_y_axis_tolerance = 0.06
        orientation.absolute_z_axis_tolerance = 0.06
        orientation.weight = 1.0
        constraints.position_constraints = [position]
        constraints.orientation_constraints = [orientation]
        request.goal_constraints = [constraints]
        handle = self.wait(self.move.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted: return False
        self.active_motion_handle = handle
        result = self.wait(handle.get_result_async(), 45.0)
        if self.active_motion_handle is handle: self.active_motion_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)
    def move_joints(self, positions, state_name):
        if len(positions) != 6 or not self.move.wait_for_server(timeout_sec=3.0): return False
        goal = MoveGroup.Goal(); request = goal.request; request.group_name = self.get_parameter('arm_group').value; request.num_planning_attempts = 5; request.allowed_planning_time = self.get_parameter('planning_time_s').value; request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value; request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value; request.start_state.is_diff = True
        constraints = Constraints(name=state_name)
        for index, value in enumerate(positions, 1):
            joint = JointConstraint(); joint.joint_name = f'joint{index}'; joint.position = float(value); joint.tolerance_above = joint.tolerance_below = .01; joint.weight = 1.; constraints.joint_constraints.append(joint)
        request.goal_constraints = [constraints]; handle = self.wait(self.move.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted: return False
        self.active_motion_handle = handle
        result = self.wait(handle.get_result_async(), 45.0)
        if self.active_motion_handle is handle: self.active_motion_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)
    def move_cartesian(self, pose):
        """Compute a collision-aware linear Cartesian path and re-time it by velocity_scale."""
        if not self.cartesian.wait_for_service(timeout_sec=3.0): return False
        request = GetCartesianPath.Request(); request.header = pose.header; request.header.stamp = self.get_clock().now().to_msg(); request.start_state.is_diff = True; request.group_name = self.get_parameter('arm_group').value; request.link_name = self.get_parameter('end_effector_link').value; request.waypoints = [pose.pose]; request.max_step = float(self.get_parameter('cartesian_step_m').value); request.jump_threshold = float(self.get_parameter('cartesian_jump_threshold').value); request.avoid_collisions = True
        response = self.wait(self.cartesian.call_async(request), 8.0)
        if not response or response.error_code.val != MoveItErrorCodes.SUCCESS or response.fraction < self.get_parameter('cartesian_min_fraction').value: return False
        # Time-scale timestamps, velocities, and accelerations (quadratic in scale).
        scale = float(self.get_parameter('velocity_scale').value)
        for point in response.solution.joint_trajectory.points:
            duration = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9; slowed = duration / scale; point.time_from_start.sec = int(slowed); point.time_from_start.nanosec = int((slowed-int(slowed))*1e9); point.velocities = [value*scale for value in point.velocities]; point.accelerations = [value*scale*scale for value in point.accelerations]
        goal = ExecuteTrajectory.Goal(); goal.trajectory = response.solution
        if not self.execute.wait_for_server(timeout_sec=3.0): return False
        handle = self.wait(self.execute.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted: return False
        self.active_motion_handle = handle
        result = self.wait(handle.get_result_async(), 30.0)
        if self.active_motion_handle is handle: self.active_motion_handle = None
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)


def main(args=None):
    rclpy.init(args=args); node = WipeCoordinator(); executor = MultiThreadedExecutor(num_threads=4); executor.add_node(node)
    try: executor.spin()
    except KeyboardInterrupt: pass
    finally: executor.shutdown(); node.destroy_node(); rclpy.try_shutdown()
