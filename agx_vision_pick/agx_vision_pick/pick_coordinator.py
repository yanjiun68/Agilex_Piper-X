#!/usr/bin/env python3
import copy
import math
import threading
import time

import rclpy
from agx_arm_msgs.action import Trigger as TriggerAction
from agx_arm_msgs.msg import GripperStatus
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PlanningOptions,
                             PositionConstraint)
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint


def rotate_vector_by_quaternion(vector, quaternion):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    # q * v * q^-1, expanded to avoid another dependency.
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx)]


class PickCoordinator(Node):
    """Service-driven, guarded grasp coordinator for Piper and an eye-in-hand camera."""

    def __init__(self):
        super().__init__('agx_pick_coordinator')
        defaults = {
            'arm_group': 'arm',
            'planning_frame': 'base_link',
            'end_effector_link': 'tcp_link',
            'target_topic': '/agx_pick/target_pose',
            'joint_state_topic': '/feedback/joint_states',
            'gripper_status_topic': '/feedback/gripper_status',
            'gripper_action': '/gripper_controller/follow_joint_trajectory',
            'cartesian_service': '/compute_cartesian_path',
            'execute_action': '/execute_trajectory',
            'startup_ready_topic': '/agx_pick/ready_state_reached',
            'require_startup_ready': True,
            'require_detection_pose': True,
            'detect_low_enabled': False,
            'detect_low_positions': [0.0] * 6,
            'detect_medium_enabled': False,
            'detect_medium_positions': [0.0] * 6,
            'detect_high_enabled': False,
            'detect_high_positions': [0.0] * 6,
            'planning_time_s': 6.0,
            'velocity_scale': 0.10,
            'acceleration_scale': 0.08,
            'target_max_age_s': 1.0,
            'target_wait_timeout_s': 15.0,
            'pregrasp_distance_m': 0.10,
            'gripper_open_m': 0.0995,
            'gripper_closed_m': 0.0,
            'gripper_motion_s': 2.0,
            'cartesian_step_m': 0.005,
            'cartesian_min_fraction': 0.95,
            'cartesian_jump_threshold': 0.0,
            'workspace_min': [0.15, -0.45, -0.15],
            'workspace_max': [0.72, 0.45, 0.60],
            'tcp_workspace_min': [0.15, -0.45, -0.13],
            'tcp_workspace_max': [0.66, 0.45, 0.60],
            'camera_extrinsics_configured': False,
            'tcp_configured': False,
            'fixed_position_offset_base': [-0.004, -0.080, -0.073],
            'fixed_approach_distance_m': 0.06,
            'approach_axis_tcp': [0.0, 0.0, 1.0],
            'ready_arm_positions': [0.0] * 6,
            'release_wait_configured': False,
            'release_wait_arm_positions': [0.0] * 6,
            'home_arm_positions': [0.0] * 6,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.callback_group = ReentrantCallbackGroup()
        self.move_client = ActionClient(
            self, MoveGroup, '/move_action', callback_group=self.callback_group)
        self.execute_client = ActionClient(
            self, ExecuteTrajectory, self.get_parameter('execute_action').value,
            callback_group=self.callback_group)
        self.gripper_client = ActionClient(
            self, FollowJointTrajectory, self.get_parameter('gripper_action').value,
            callback_group=self.callback_group)
        self.cartesian_client = self.create_client(
            GetCartesianPath, self.get_parameter('cartesian_service').value,
            callback_group=self.callback_group)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.status_pub = self.create_publisher(String, '/agx_pick/state', 10)
        self.create_subscription(
            PoseStamped, self.get_parameter('target_topic').value,
            self.on_target, 10, callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_pick/target_stable', self.on_stable, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_pick/target_locked', self.on_locked, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            JointState, self.get_parameter('joint_state_topic').value,
            self.on_joints, 20, callback_group=self.callback_group)
        self.create_subscription(
            GripperStatus, self.get_parameter('gripper_status_topic').value,
            self.on_gripper_status, 10, callback_group=self.callback_group)
        ready_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Bool, self.get_parameter('startup_ready_topic').value,
            self.on_startup_ready, ready_qos, callback_group=self.callback_group)

        self.command_actions = []
        for command in ('check_ready', 'detect_low', 'detect_medium', 'detect_high',
                        'start', 'cancel', 'release', 'reset'):
            self.command_actions.append(ActionServer(
                self, TriggerAction, f'/agx_pick/{command}',
                lambda goal, name=command: self.execute_command(goal, name),
                cancel_callback=self.cancel_command,
                callback_group=self.callback_group))

        self.data_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.target = None
        self.target_received_at = 0.0
        self.stable = False
        self.locked = False
        self.joints = {}
        self.gripper_width = None
        self.gripper_force = None
        self.startup_ready = False
        self.running = False
        self.cancelled = False
        self.active_goal_handle = None
        self.active_command_goal = None
        self.detection_pose = None
        self.detection_pose_reached_at = 0.0
        self.state = 'IDLE'
        self.set_state('IDLE')

    def set_state(self, state):
        self.state = state
        self.status_pub.publish(String(data=state))
        self.get_logger().info(state)

    def on_target(self, msg):
        with self.data_lock:
            self.target = msg
            self.target_received_at = time.monotonic()

    def on_stable(self, msg):
        with self.data_lock:
            self.stable = bool(msg.data)

    def on_locked(self, msg):
        with self.data_lock:
            self.locked = bool(msg.data)

    def on_joints(self, msg):
        with self.data_lock:
            self.joints.update(dict(zip(msg.name, msg.position)))

    def on_gripper_status(self, msg):
        with self.data_lock:
            self.gripper_width = float(msg.width)
            self.gripper_force = float(msg.force)

    def on_startup_ready(self, msg):
        self.startup_ready = bool(msg.data)

    def cancel_command(self, _goal_handle):
        self.request_cancel()
        return CancelResponse.ACCEPT

    def finish_command(self, goal_handle, success, message):
        result = TriggerAction.Result()
        result.success = bool(success)
        result.message = message
        feedback = TriggerAction.Feedback()
        feedback.state = self.state
        goal_handle.publish_feedback(feedback)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def request_cancel(self):
        self.cancelled = True
        handle = self.active_goal_handle
        if handle is not None:
            handle.cancel_goal_async()

    def execute_command(self, goal_handle, command):
        if command == 'check_ready':
            success, message = self.check_readiness()
            return self.finish_command(goal_handle, success, message)
        if command == 'cancel':
            self.request_cancel()
            return self.finish_command(goal_handle, True, 'cancel requested')

        with self.motion_lock:
            if self.running:
                return self.finish_command(goal_handle, False, 'motion is already running')
            if command == 'start' and self.state.startswith('HOLDING'):
                return self.finish_command(goal_handle, False, 'object is being held; release it first')
            if command == 'reset' and self.state.startswith('HOLDING'):
                return self.finish_command(goal_handle, False, 'release the held object first')
            if command == 'release' and self.state != 'HOLDING_RELEASE_READY':
                return self.finish_command(
                    goal_handle, False,
                    'complete a successful pick and reach HOLDING_RELEASE_READY first')
            if command == 'release':
                success, message = self.release_configuration_errors()
                if not success:
                    return self.finish_command(goal_handle, False, message)
            if command.startswith('detect_'):
                success, message = self.detection_pose_errors(command)
                if not success:
                    return self.finish_command(goal_handle, False, message)
            if command == 'start':
                success, message = self.check_readiness()
                if not success:
                    return self.finish_command(goal_handle, False, message)
            self.running = True
            self.cancelled = False
            self.active_command_goal = goal_handle

        try:
            if command.startswith('detect_'):
                success, message = self.move_to_detection_pose(command)
            elif command == 'start':
                success, message = self.fixed_pick_and_ready_sequence()
            elif command == 'release':
                success, message = self.release()
            elif command == 'reset':
                success, message = self.reset_to_ready()
            else:
                success, message = False, f'unsupported command: {command}'
        finally:
            with self.motion_lock:
                self.running = False
                self.active_command_goal = None
        return self.finish_command(goal_handle, success, message)

    def detection_pose_errors(self, command):
        level = command.removeprefix('detect_')
        enabled = bool(self.get_parameter(f'detect_{level}_enabled').value)
        positions = self.get_parameter(f'detect_{level}_positions').value
        if not enabled:
            return False, f'{level} detection pose is not configured; no motion sent'
        if len(positions) != 6:
            return False, f'{level} detection pose must contain six joint values'
        if not all(math.isfinite(float(value)) for value in positions):
            return False, f'{level} detection pose contains a non-finite joint value'
        with self.data_lock:
            names = set(self.joints)
        required = {f'joint{i}' for i in range(1, 7)} | {'gripper'}
        if not required.issubset(names):
            return False, 'complete real joint feedback is unavailable'
        if (self.get_parameter('require_startup_ready').value and
                not self.startup_ready):
            return False, 'Step 1 has not finished moving to ready'
        if not self.move_client.server_is_ready():
            return False, '/move_action unavailable'
        return True, 'ready'

    def move_to_detection_pose(self, command):
        level = command.removeprefix('detect_')
        self.set_state(f'MOVE_TO_DETECT_{level.upper()}')
        positions = self.get_parameter(f'detect_{level}_positions').value
        if not self.move_joints(positions):
            self.set_state(f'ERROR: {level} detection pose failed')
            return False, f'failed to reach {level} detection pose'
        self.detection_pose = level
        self.detection_pose_reached_at = time.monotonic()
        self.set_state(f'DETECT_{level.upper()}_READY')
        return True, f'{level} detection pose reached; wait for a fresh locked target before start'

    def system_errors(self):
        errors = []
        with self.data_lock:
            names = set(self.joints)
        required = {f'joint{i}' for i in range(1, 7)} | {'gripper'}
        if not required.issubset(names):
            errors.append('complete real joint feedback is unavailable')
        if (self.get_parameter('require_startup_ready').value and
                not self.startup_ready):
            errors.append('Step 1 has not finished moving to ready')
        if not self.move_client.server_is_ready():
            errors.append('/move_action unavailable')
        if not self.gripper_client.server_is_ready():
            errors.append('gripper trajectory action unavailable')
        if not self.execute_client.server_is_ready():
            errors.append('execute trajectory action unavailable')
        if not self.cartesian_client.service_is_ready():
            errors.append('Cartesian path service unavailable')
        return errors

    def check_readiness(self):
        errors = self.fixed_pick_configuration_errors() + self.system_errors()
        release_wait_ready, release_wait_message = self.release_wait_configuration_errors()
        if not release_wait_ready:
            errors.append(release_wait_message)
        received_after = 0.0
        if self.get_parameter('require_detection_pose').value:
            if self.detection_pose is None:
                errors.append('reach a configured detect_low, detect_medium, or detect_high pose first')
            else:
                received_after = self.detection_pose_reached_at
        target = self.fresh_target(received_after=received_after)
        if target is None:
            errors.append('no fresh stable and locked target in base_link after the detection pose')
        else:
            errors.extend(self.fixed_target_errors(target))
        return not errors, 'READY' if not errors else 'NOT_READY: ' + '; '.join(errors)

    def current_attitude_pregrasp(self, target):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.get_parameter('planning_frame').value,
                self.get_parameter('end_effector_link').value,
                rclpy.time.Time())
        except TransformException as exc:
            raise RuntimeError(f'current TCP transform unavailable: {exc}') from exc
        pregrasp = copy.deepcopy(target)
        offset = self.get_parameter('fixed_position_offset_base').value
        if len(offset) != 3:
            raise RuntimeError('fixed_position_offset_base must contain XYZ')
        pregrasp.pose.position.x += float(offset[0])
        pregrasp.pose.position.y += float(offset[1])
        pregrasp.pose.position.z += float(offset[2])
        q = transform.transform.rotation
        pregrasp.pose.orientation = copy.deepcopy(q)
        axis = [float(v) for v in self.get_parameter('approach_axis_tcp').value]
        norm = math.sqrt(sum(v * v for v in axis))
        if norm < 1e-6:
            raise RuntimeError('approach_axis_tcp is invalid')
        direction = rotate_vector_by_quaternion(
            [v / norm for v in axis], [q.x, q.y, q.z, q.w])
        distance = max(0.10, float(self.get_parameter('pregrasp_distance_m').value))
        pregrasp.pose.position.x -= direction[0] * distance
        pregrasp.pose.position.y -= direction[1] * distance
        pregrasp.pose.position.z -= direction[2] * distance
        return pregrasp, distance

    def fixed_pick_configuration_errors(self):
        errors = []
        for parameter, instruction in (
                ('camera_extrinsics_configured', 'camera extrinsics are not configured'),
                ('tcp_configured', 'TCP offset is not configured')):
            if not self.get_parameter(parameter).value:
                errors.append(instruction)
        offset = self.get_parameter('fixed_position_offset_base').value
        if len(offset) != 3:
            errors.append('fixed_position_offset_base must contain XYZ')
        for minimum, maximum in (
                ('workspace_min', 'workspace_max'),
                ('tcp_workspace_min', 'tcp_workspace_max')):
            low = self.get_parameter(minimum).value
            high = self.get_parameter(maximum).value
            if (len(low) != 3 or len(high) != 3 or
                    any(float(low[i]) >= float(high[i]) for i in range(3))):
                errors.append(f'{minimum}/{maximum} must contain ordered XYZ bounds')
        distance = float(self.get_parameter('fixed_approach_distance_m').value)
        if not 0.0 < distance <= 0.06:
            errors.append('fixed_approach_distance_m must be within (0, 0.06]')
        return errors

    def fixed_target_errors(self, target):
        """Validate the detected target and every TCP endpoint to be used."""
        errors = []
        if not self.valid_target(target):
            errors.append(self.bounds_message('target', target))
            return errors
        try:
            pregrasp, _ = self.current_attitude_pregrasp(target)
        except RuntimeError as exc:
            errors.append(str(exc))
            return errors
        if not self.valid_tcp_pose(pregrasp):
            errors.append(self.bounds_message(
                'pregrasp', pregrasp,
                'tcp_workspace_min', 'tcp_workspace_max'))
            return errors
        try:
            destination = self.fixed_approach_destination(pregrasp)
        except RuntimeError as exc:
            errors.append(str(exc))
            return errors
        if not self.valid_tcp_pose(destination):
            errors.append(self.bounds_message(
                'fixed approach destination', destination,
                'tcp_workspace_min', 'tcp_workspace_max'))
        return errors

    def fixed_approach_destination(self, pregrasp):
        """Return the final 6 cm Cartesian endpoint for a fixed pregrasp."""
        destination = copy.deepcopy(pregrasp)
        q = pregrasp.pose.orientation
        axis = [float(v) for v in self.get_parameter('approach_axis_tcp').value]
        norm = math.sqrt(sum(v * v for v in axis))
        if norm < 1e-6:
            raise RuntimeError('approach_axis_tcp is invalid')
        direction = rotate_vector_by_quaternion(
            [v / norm for v in axis], [q.x, q.y, q.z, q.w])
        distance = float(self.get_parameter('fixed_approach_distance_m').value)
        destination.pose.position.x += direction[0] * distance
        destination.pose.position.y += direction[1] * distance
        destination.pose.position.z += direction[2] * distance
        return destination

    def bounds_message(self, label, pose,
                       minimum='workspace_min', maximum='workspace_max'):
        low = [float(v) for v in self.get_parameter(minimum).value]
        high = [float(v) for v in self.get_parameter(maximum).value]
        xyz = (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z)
        return (
            f'{label} outside workspace: xyz='
            f'[{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}], '
            f'allowed x[{low[0]:.3f}, {high[0]:.3f}] '
            f'y[{low[1]:.3f}, {high[1]:.3f}] '
            f'z[{low[2]:.3f}, {high[2]:.3f}]')

    def reset_to_ready(self):
        self.set_state('RESET_RETURN_READY')
        ok = self.move_joints(self.get_parameter('ready_arm_positions').value)
        self.set_state('IDLE' if ok else 'ERROR: reset return ready failed')
        return (ok, 'reset complete; arm returned to ready' if ok else
                'reset failed while returning to ready')

    def fixed_pick_and_ready_sequence(self):
        """Frozen-target pick followed by a closed-gripper move to release wait."""
        success = False
        message = 'fixed pick-and-ready failed'
        try:
            self.set_state('WAIT_OBJECT')
            target = self.wait_for_target()
            if target is None:
                raise RuntimeError('no fresh stable and locked target')
            self.set_state('FREEZE_TARGET')
            pregrasp, _ = self.current_attitude_pregrasp(target)
            if not self.valid_target(target) or not self.valid_tcp_pose(pregrasp):
                raise RuntimeError('target or pregrasp outside conservative bounds')

            self.set_state('MOVE_PREGRASP_10CM')
            if not self.move_pose(pregrasp):
                raise RuntimeError('fixed pregrasp failed')
            self.set_state('OPEN_GRIPPER')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('gripper open failed')

            destination = self.fixed_approach_destination(pregrasp)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    'fixed approach destination', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state('CARTESIAN_APPROACH_6CM')
            if not self.move_cartesian(destination):
                raise RuntimeError('6 cm Cartesian approach failed')

            self.set_state('CLOSE_GRIPPER')
            if not self.command_gripper(self.get_parameter('gripper_closed_m').value):
                raise RuntimeError('gripper close failed')
            time.sleep(0.5)
            with self.data_lock:
                width, force = self.gripper_width, self.gripper_force
            self.get_logger().info(
                f'post-close feedback width={width}m force={force}N')

            # The object is held throughout the move to the verified release pose.
            self.set_state('HOLDING_MOVE_TO_RELEASE_WAIT')
            if not self.move_joints(
                    self.get_parameter('release_wait_arm_positions').value):
                raise RuntimeError('holding object but move to release wait failed')
            self.set_state('HOLDING_RELEASE_READY')
            success = True
            message = 'pick complete; object held at release wait position'
        except Exception as exc:
            message = 'cancelled' if self.cancelled else str(exc)
            self.get_logger().error(message)
            if self.state.startswith('HOLDING'):
                self.set_state(f'HOLDING_ERROR: {message}')
            else:
                self.set_state('CANCELLED' if self.cancelled else f'ERROR: {message}')
        return success, message

    def fresh_target(self, received_after=0.0):
        with self.data_lock:
            if not self.target or not self.stable or not self.locked:
                return None
            if self.target_received_at < received_after:
                return None
            target = copy.deepcopy(self.target)
        if target.header.frame_id != self.get_parameter('planning_frame').value:
            return None
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(
            target.header.stamp)).nanoseconds / 1e9
        if age < -0.1 or age > self.get_parameter('target_max_age_s').value:
            return None
        return target

    def wait_for_target(self, received_after=0.0):
        deadline = time.monotonic() + self.get_parameter('target_wait_timeout_s').value
        while rclpy.ok() and not self.cancelled and time.monotonic() < deadline:
            target = self.fresh_target(received_after)
            if target is not None:
                return target
            time.sleep(0.05)
        return None

    def valid_target(self, target):
        low = self.get_parameter('workspace_min').value
        high = self.get_parameter('workspace_max').value
        xyz = [target.pose.position.x, target.pose.position.y, target.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))

    def valid_tcp_pose(self, pose):
        low = self.get_parameter('tcp_workspace_min').value
        high = self.get_parameter('tcp_workspace_max').value
        xyz = [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))

    def release_wait_configuration_errors(self):
        if not self.get_parameter('release_wait_configured').value:
            return False, 'release wait pose is not configured; no motion sent'
        positions = self.get_parameter('release_wait_arm_positions').value
        if len(positions) != 6:
            return False, 'release wait pose must contain six joint values'
        if not all(math.isfinite(float(value)) for value in positions):
            return False, 'release wait pose contains a non-finite joint value'
        if not self.move_client.server_is_ready():
            return False, '/move_action unavailable'
        return True, 'ready'

    def release_configuration_errors(self):
        positions = self.get_parameter('home_arm_positions').value
        if len(positions) != 6:
            return False, 'home pose must contain six joint values'
        if not all(math.isfinite(float(value)) for value in positions):
            return False, 'home pose contains a non-finite joint value'
        if not self.move_client.server_is_ready():
            return False, '/move_action unavailable'
        if not self.gripper_client.server_is_ready():
            return False, 'gripper trajectory action unavailable'
        return True, 'ready'

    def release(self):
        success = False
        message = 'release failed'
        gripper_opened = False
        try:
            self.set_state('OPEN_GRIPPER')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('release failed')
            gripper_opened = True
            self.set_state('RETURN_HOME')
            if not self.move_joints(self.get_parameter('home_arm_positions').value):
                raise RuntimeError('release completed but return home failed')
            self.set_state('DONE')
            success = True
            message = 'release complete; arm returned home'
        except Exception as exc:
            message = 'release cancelled' if self.cancelled else str(exc)
            if gripper_opened:
                self.set_state(f'RELEASED_HOME_ERROR: {message}')
            else:
                self.set_state('HOLDING_RELEASE_CANCELLED' if self.cancelled else
                               f'HOLDING_RELEASE_ERROR: {message}')
        return success, message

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
        # JointTrajectoryController rejects effort fields. The AGX driver applies
        # its configured gripper_default_effort to position-only commands.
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

    def base_move_goal(self, plan_only=False):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.get_parameter('arm_group').value
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.get_parameter('planning_time_s').value
        request.max_velocity_scaling_factor = self.get_parameter('velocity_scale').value
        request.max_acceleration_scaling_factor = self.get_parameter('acceleration_scale').value
        request.start_state.is_diff = True
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = bool(plan_only)
        return goal

    def move_pose(self, pose, plan_only=False):
        self.ensure_not_cancelled()
        goal = self.base_move_goal(plan_only=plan_only)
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
        orientation.absolute_x_axis_tolerance = 0.06
        orientation.absolute_y_axis_tolerance = 0.06
        orientation.absolute_z_axis_tolerance = 0.06
        orientation.weight = 1.0
        constraints.position_constraints = [position]
        constraints.orientation_constraints = [orientation]
        goal.request.goal_constraints = [constraints]
        return self.execute_move_group(goal)

    def move_joints(self, positions):
        self.ensure_not_cancelled()
        if len(positions) != 6:
            return False
        goal = self.base_move_goal()
        constraints = Constraints(name='ready')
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

    def move_cartesian(self, destination):
        self.ensure_not_cancelled()
        if not self.cartesian_client.wait_for_service(timeout_sec=3.0):
            return False
        request = GetCartesianPath.Request()
        request.header = destination.header
        request.header.stamp = self.get_clock().now().to_msg()
        request.start_state.is_diff = True
        request.group_name = self.get_parameter('arm_group').value
        request.link_name = self.get_parameter('end_effector_link').value
        request.waypoints = [destination.pose]
        request.max_step = float(self.get_parameter('cartesian_step_m').value)
        request.jump_threshold = float(self.get_parameter('cartesian_jump_threshold').value)
        request.avoid_collisions = True
        response = self.wait_future(self.cartesian_client.call_async(request), 8.0)
        if not response or response.error_code.val != MoveItErrorCodes.SUCCESS:
            return False
        minimum = float(self.get_parameter('cartesian_min_fraction').value)
        if response.fraction < minimum:
            self.get_logger().warn(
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
        scale = float(self.get_parameter('velocity_scale').value)
        if not 0.0 < scale <= 1.0:
            self.get_logger().error('velocity_scale must be within (0, 1]')
            return False
        previous = -1.0
        for point in trajectory.joint_trajectory.points:
            seconds = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            if seconds <= previous:
                self.get_logger().error('Cartesian trajectory has invalid timing; execution rejected')
                return False
            slowed = seconds / scale
            point.time_from_start.sec = int(slowed)
            point.time_from_start.nanosec = int((slowed - int(slowed)) * 1e9)
            point.velocities = [value * scale for value in point.velocities]
            point.accelerations = [value * scale * scale for value in point.accelerations]
            previous = seconds
        return bool(trajectory.joint_trajectory.points)


def main(args=None):
    rclpy.init(args=args)
    node = PickCoordinator()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
