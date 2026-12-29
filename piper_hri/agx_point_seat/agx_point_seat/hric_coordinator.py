#!/usr/bin/env python3
"""Action-server coordinator executing chair pointing, bag grasping, and bag placement."""
import copy
import math
import threading
import time

import rclpy
from piper_hri_interfaces.action import GrabBag, PlaceBag, Point
from piper_hri_interfaces.msg import TargetSelection
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from agx_point_seat.motion_executor import MotionExecutor
from agx_point_seat.task_geometry import (quaternion_multiply,
                                          rotate_vector_by_quaternion,
                                          rotation_between_vectors)


class HricCoordinator(Node):
    """Single owner of every high-level AGX HRIC arm motion."""

    def __init__(self):
        super().__init__('agx_hric_coordinator')
        defaults = {
            'arm_group': 'arm',
            'planning_frame': 'arm_base_link',
            'end_effector_link': 'tcp_link',
            'chair_target_topic': '/agx_point_seat/target_pose',
            'bag_target_topic': '/agx_carry_luggage/target_pose',
            'joint_state_topic': '/feedback/joint_states',
            'gripper_action': '/gripper_controller/follow_joint_trajectory',
            'cartesian_service': '/compute_cartesian_path',
            'execute_action': '/execute_trajectory',
            'planning_time_s': 6.0,
            'point_velocity_scale': 0.30,
            'point_acceleration_scale': 0.15,
            'bag_velocity_scale': 0.05,
            'bag_acceleration_scale': 0.08,
            'chair_target_max_age_s': 10.0,
            'bag_target_max_age_s': 1.0,
            'target_wait_timeout_s': 15.0,
            'point_hold_s': 3.0,
            'pointing_distance_m': 0.25,
            'pointing_axis_tcp': [0.0, 0.0, 1.0],
            'pointing_right_offset_m': 0.06,
            'right_axis_tcp': [1.0, 0.0, 0.0],
            'target_clearance_m': 0.05,
            'bag_pregrasp_distance_m': 0.15,
            'bag_position_offset_base': [-0.004, -0.080, -0.023],
            'bag_approach_distance_m': 0.09,
            'bag_approach_axis_tcp': [0.0, 0.0, 1.0],
            'gripper_open_m': 0.0995,
            'gripper_closed_m': 0.0,
            'gripper_motion_s': 2.0,
            'cartesian_step_m': 0.005,
            'cartesian_min_fraction': 0.95,
            'cartesian_jump_threshold': 0.0,
            'chair_workspace_min': [-1.20, -1.20, -0.50],
            'chair_workspace_max': [1.20, 1.20, 1.50],
            'bag_workspace_min': [0.15, -0.45, 0.02],
            'bag_workspace_max': [0.65, 0.45, 0.60],
            'tcp_workspace_min': [0.15, -0.45, 0.00],
            'tcp_workspace_max': [0.65, 0.45, 0.60],
            'camera_extrinsics_configured': False,
            'tcp_configured': False,
            'platform_configured': True,
            'platform_preplace_arm_positions': [
                0.03569198320328404, 1.9546989490635696,
                -1.3269738302912888, 0.0, 0.8954586260282108,
                -0.1171814059788993],
            'ready_arm_positions': [0.0] * 6,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.callback_group = ReentrantCallbackGroup()
        self.motion = MotionExecutor(
            self, self.callback_group, lambda: self.cancelled)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.detect_handler_client = self.create_client(
            Trigger, '/agx_hric/detect_handler', callback_group=self.callback_group)

        state_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(
            String, '/agx_hric/state', state_qos)
        self.create_subscription(
            TargetSelection, '/agx_hric/target_selection', self.on_target_selection,
            state_qos, callback_group=self.callback_group)
        self.create_subscription(
            PoseStamped, self.get_parameter('chair_target_topic').value,
            self.on_chair_target, 10, callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_point_seat/target_stable', self.on_chair_stable, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_point_seat/target_locked', self.on_chair_locked, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            PoseStamped, self.get_parameter('bag_target_topic').value,
            self.on_bag_target, 10, callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_carry_luggage/target_stable', self.on_bag_stable, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            Bool, '/agx_carry_luggage/target_locked', self.on_bag_locked, 10,
            callback_group=self.callback_group)
        self.create_subscription(
            JointState, self.get_parameter('joint_state_topic').value,
            self.on_joints, 20, callback_group=self.callback_group)
        self.contract_actions = {
            'point': ActionServer(
                self, Point, '/agx_hric/tasks/point', self.execute_contract_point,
                goal_callback=self.accept_task_goal,
                cancel_callback=self.cancel_task_goal,
                callback_group=self.callback_group),
            'grab_bag': ActionServer(
                self, GrabBag, '/agx_hric/tasks/grab_bag',
                self.execute_contract_grab_bag,
                goal_callback=self.accept_task_goal,
                cancel_callback=self.cancel_task_goal,
                callback_group=self.callback_group),
            'place_bag': ActionServer(
                self, PlaceBag, '/agx_hric/tasks/place_bag',
                self.execute_contract_place_bag,
                goal_callback=self.accept_task_goal,
                cancel_callback=self.cancel_task_goal,
                callback_group=self.callback_group),
        }
        self.data_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.chair_target = None
        self.chair_stable = False
        self.chair_locked = False
        self.bag_target = None
        self.bag_stable = False
        self.bag_locked = False
        self.joints = {}
        self.running = False
        self.cancelled = False
        self.active_contract_goal = None
        self.active_contract_type = None
        self.holding_bag = False
        self.selection_kind = None
        self.selection_id = 0
        self.selection_time = None
        self.selected_target = None
        self.selection_stable_reset_seen = False
        self.selection_locked_reset_seen = False
        self.motion.set_scaling(
            self.get_parameter('point_velocity_scale').value,
            self.get_parameter('point_acceleration_scale').value)
        self.state = 'IDLE'
        self.set_state('IDLE')

    def set_state(self, state):
        """Update, publish, log, and emit action feedback for the current coordinator state."""
        self.state = state
        self.status_pub.publish(String(data=state))
        if self.active_contract_goal is not None:
            feedback = self.active_contract_type.Feedback()
            feedback.state = state
            self.active_contract_goal.publish_feedback(feedback)
        self.get_logger().info(state)

    def on_chair_target(self, msg):
        with self.data_lock:
            self.chair_target = msg
            self.capture_selected_target()

    def on_chair_stable(self, msg):
        with self.data_lock:
            self.chair_stable = bool(msg.data)
            if self.selection_kind == 'chair' and not msg.data:
                self.selection_stable_reset_seen = True
            self.capture_selected_target()

    def on_chair_locked(self, msg):
        with self.data_lock:
            self.chair_locked = bool(msg.data)
            if self.selection_kind == 'chair' and not msg.data:
                self.selection_locked_reset_seen = True
            self.capture_selected_target()

    def on_bag_target(self, msg):
        with self.data_lock:
            self.bag_target = msg

    def on_bag_stable(self, msg):
        with self.data_lock:
            self.bag_stable = bool(msg.data)

    def on_bag_locked(self, msg):
        with self.data_lock:
            self.bag_locked = bool(msg.data)

    def on_joints(self, msg):
        with self.data_lock:
            self.joints.update(dict(zip(msg.name, msg.position)))

    def on_target_selection(self, msg):
        """Capture a post-selection chair snapshot for the pointing workflow."""
        if msg.target_kind != 'chair':
            return
        selection_time = rclpy.time.Time.from_msg(msg.stamp)
        with self.data_lock:
            # The manager's counter restarts with its process.  Timestamp is
            # therefore the cross-restart ordering key; ID only identifies a
            # selection within one manager lifetime.
            if (self.selection_time is not None and
                    selection_time <= self.selection_time):
                return
            self.selection_kind = 'chair'
            self.selection_id = msg.selection_id
            self.selection_time = selection_time
            self.selected_target = None
            self.selection_stable_reset_seen = False
            self.selection_locked_reset_seen = False
            self.chair_stable = False
            self.chair_locked = False
        self.get_logger().info(
            f'Selection {msg.selection_id}: waiting to lock a fresh chair target')

    def capture_selected_target(self):
        """Capture exactly one post-selection stable/locked pose as a snapshot.

        This method is called while data_lock is held.  The reset observations
        prevent retained pre-selection Bool messages from being paired with a
        newly arriving pose.
        """
        if (self.selection_kind != 'chair' or self.selected_target is not None or
                not self.selection_stable_reset_seen or
                not self.selection_locked_reset_seen):
            return
        target = self.chair_target
        stable = self.chair_stable
        locked = self.chair_locked
        if target is None or not stable or not locked:
            return
        stamp = rclpy.time.Time.from_msg(target.header.stamp)
        if stamp < self.selection_time:
            return
        self.selected_target = copy.deepcopy(target)
        self.get_logger().info(
            f'Selection {self.selection_id}: locked chair target snapshot')

    def system_errors(self):
        """Check that full arm+gripper joint feedback and all motion servers are available."""
        errors = []
        with self.data_lock:
            names = set(self.joints)
        required = {f'joint{i}' for i in range(1, 7)} | {'gripper'}
        if not required.issubset(names):
            errors.append('complete real joint feedback is unavailable')
        errors.extend(self.motion.system_errors())
        return errors

    def pointing_poses(self, target):
        """Compute the aimed TCP orientation and forward/right pointing destination pose."""
        try:
            transform = self.tf_buffer.lookup_transform(
                self.get_parameter('planning_frame').value,
                self.get_parameter('end_effector_link').value,
                rclpy.time.Time())
        except TransformException as exc:
            raise RuntimeError(f'current TCP transform unavailable: {exc}') from exc
        aim = PoseStamped(); aim.header.frame_id = self.get_parameter('planning_frame').value
        aim.header.stamp = self.get_clock().now().to_msg()
        aim.pose.position.x = transform.transform.translation.x
        aim.pose.position.y = transform.transform.translation.y
        aim.pose.position.z = transform.transform.translation.z
        q = transform.transform.rotation
        current_q = [q.x, q.y, q.z, q.w]
        delta = [target.pose.position.x-aim.pose.position.x,
                 target.pose.position.y-aim.pose.position.y,
                 target.pose.position.z-aim.pose.position.z]
        target_distance = math.sqrt(sum(v*v for v in delta))
        travel = float(self.get_parameter('pointing_distance_m').value)
        clearance = float(self.get_parameter('target_clearance_m').value)
        if target_distance <= travel + clearance:
            raise RuntimeError('chair is too close for the configured pointing motion')
        direction = [v/target_distance for v in delta]
        axis = [float(v) for v in self.get_parameter('pointing_axis_tcp').value]
        current_axis = rotate_vector_by_quaternion(axis, current_q)
        aimed_q = quaternion_multiply(rotation_between_vectors(current_axis, direction), current_q)
        aim.pose.orientation.x, aim.pose.orientation.y, aim.pose.orientation.z, aim.pose.orientation.w = aimed_q
        destination = copy.deepcopy(aim)
        destination.pose.position.x += direction[0] * travel
        destination.pose.position.y += direction[1] * travel
        destination.pose.position.z += direction[2] * travel
        right_axis = [float(v) for v in self.get_parameter('right_axis_tcp').value]
        right_direction = rotate_vector_by_quaternion(right_axis, aimed_q)
        right_norm = math.sqrt(sum(v*v for v in right_direction))
        if right_norm < 1e-9:
            raise RuntimeError('right_axis_tcp is invalid')
        right_offset = float(self.get_parameter('pointing_right_offset_m').value)
        destination.pose.position.x += right_direction[0] / right_norm * right_offset
        destination.pose.position.y += right_direction[1] / right_norm * right_offset
        destination.pose.position.z += right_direction[2] / right_norm * right_offset
        return aim, destination, target_distance

    def accept_task_goal(self, _goal_request):
        """Accept so a rejected task is reported as an action result."""
        return GoalResponse.ACCEPT

    def cancel_task_goal(self, _goal_handle):
        """Flag the running task as cancelled and forward cancellation to the active goal."""
        with self.motion_lock:
            if not self.running:
                return CancelResponse.REJECT
            self.cancelled = True
        self.motion.cancel_active_goal()
        return CancelResponse.ACCEPT

    def begin_point(self):
        """Validate preconditions, acquire the motion lock, and configure point scaling."""
        with self.motion_lock:
            if self.running or self.holding_bag:
                return 'motion busy or bag is being held'
            errors = self.point_configuration_errors() + self.system_errors()
            if errors:
                return '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.set_motion_scaling('point')
        return None

    def begin_grab_bag(self):
        """Validate preconditions, acquire the motion lock, and configure bag scaling."""
        with self.motion_lock:
            if self.running or self.holding_bag:
                return 'motion busy or bag is already being held'
            errors = self.bag_configuration_errors() + self.system_errors()
            if errors:
                return '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.set_motion_scaling('bag')
        return None

    def begin_contract_grab_bag(self):
        return self.begin_grab_bag()

    def begin_put_bag(self):
        """Verify a bag is held and platform config is valid, then acquire the motion lock."""
        with self.motion_lock:
            if self.running:
                return f'motion busy: {self.state}'
            if not self.holding_bag:
                return 'no bag is currently being held'
            errors = self.platform_configuration_errors() + self.system_errors()
            if errors:
                return '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.set_motion_scaling('bag')
        return None

    def execute_task(self, goal_handle, begin, sequence, contract_type):
        """Run a serialized task sequence and convert its outcome into an action result."""
        error = begin()
        if error:
            return self.finish_task(
                goal_handle, False, error, contract_type, failed_step='PRECONDITION')
        self.active_contract_goal = goal_handle
        self.active_contract_type = contract_type
        try:
            success, message = sequence()
        finally:
            self.active_contract_goal = None
            self.active_contract_type = None
        return self.finish_task(goal_handle, success, message, contract_type)

    def execute_contract_point(self, goal_handle):
        return self.execute_task(
            goal_handle, self.begin_point, self.point_sequence, Point)

    def execute_contract_grab_bag(self, goal_handle):
        return self.execute_task(
            goal_handle, self.begin_contract_grab_bag, self.grab_bag_sequence, GrabBag)

    def execute_contract_place_bag(self, goal_handle):
        return self.execute_task(
            goal_handle, self.begin_put_bag, self.put_bag_sequence, PlaceBag)

    def finish_task(self, goal_handle, success, message, contract_type,
                    failed_step=None):
        """Terminate the ROS action goal with canceled/succeeded/aborted status."""
        result = contract_type.Result()
        result.goal_reached = bool(success)
        result.failed_step = '' if success else (failed_step or self.state)
        result.reason = message
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def set_motion_scaling(self, mode):
        self.motion.set_scaling(
            self.get_parameter(f'{mode}_velocity_scale').value,
            self.get_parameter(f'{mode}_acceleration_scale').value)

    def point_configuration_errors(self):
        """Validate parameters and safety flags required for chair pointing."""
        errors = []
        for parameter, instruction in (
                ('camera_extrinsics_configured', 'camera extrinsics are not configured'),
                ('tcp_configured', 'TCP offset is not configured')):
            if not self.get_parameter(parameter).value:
                errors.append(instruction)
        for minimum, maximum in (
                ('chair_workspace_min', 'chair_workspace_max'),
                ('tcp_workspace_min', 'tcp_workspace_max')):
            low = self.get_parameter(minimum).value
            high = self.get_parameter(maximum).value
            if (len(low) != 3 or len(high) != 3 or
                    any(float(low[i]) >= float(high[i]) for i in range(3))):
                errors.append(f'{minimum}/{maximum} must contain ordered XYZ bounds')
        distance = float(self.get_parameter('pointing_distance_m').value)
        if not 0.0 < distance <= 0.30:
            errors.append('pointing_distance_m must be within (0, 0.30]')
        hold = float(self.get_parameter('point_hold_s').value)
        if not 0.0 <= hold <= 10.0:
            errors.append('point_hold_s must be within [0, 10]')
        axis = self.get_parameter('pointing_axis_tcp').value
        if len(axis) != 3 or math.sqrt(sum(float(v)**2 for v in axis)) < 1e-6:
            errors.append('pointing_axis_tcp must be a non-zero XYZ vector')
        right_axis = self.get_parameter('right_axis_tcp').value
        if (len(right_axis) != 3 or
                math.sqrt(sum(float(v)**2 for v in right_axis)) < 1e-6):
            errors.append('right_axis_tcp must be a non-zero XYZ vector')
        right_offset = float(self.get_parameter('pointing_right_offset_m').value)
        if not -0.10 <= right_offset <= 0.10:
            errors.append('pointing_right_offset_m must be within [-0.10, 0.10]')
        return errors

    def bag_configuration_errors(self):
        """Validate parameters and safety flags required for bag grasping."""
        errors = []
        for parameter, instruction in (
                ('camera_extrinsics_configured', 'camera extrinsics are not configured'),
                ('tcp_configured', 'TCP offset is not configured')):
            if not self.get_parameter(parameter).value:
                errors.append(instruction)
        offset = self.get_parameter('bag_position_offset_base').value
        if len(offset) != 3:
            errors.append('bag_position_offset_base must contain XYZ')
        axis = self.get_parameter('bag_approach_axis_tcp').value
        if len(axis) != 3 or math.sqrt(sum(float(v)**2 for v in axis)) < 1e-6:
            errors.append('bag_approach_axis_tcp must be a non-zero XYZ vector')
        distance = float(self.get_parameter('bag_approach_distance_m').value)
        if not 0.0 < distance <= 0.10:
            errors.append('bag_approach_distance_m must be within (0, 0.10]')
        pregrasp = float(self.get_parameter('bag_pregrasp_distance_m').value)
        if not 0.05 <= pregrasp <= 0.30:
            errors.append('bag_pregrasp_distance_m must be within [0.05, 0.30]')
        for minimum, maximum in (
                ('bag_workspace_min', 'bag_workspace_max'),
                ('tcp_workspace_min', 'tcp_workspace_max')):
            low = self.get_parameter(minimum).value
            high = self.get_parameter(maximum).value
            if (len(low) != 3 or len(high) != 3 or
                    any(float(low[i]) >= float(high[i]) for i in range(3))):
                errors.append(f'{minimum}/{maximum} must contain ordered XYZ bounds')
        return errors

    def platform_configuration_errors(self):
        """Verify the platform release joint pose is configured and non-zero."""
        if not self.get_parameter('platform_configured').value:
            return ['platform placement pose is not configured']
        positions = self.get_parameter('platform_preplace_arm_positions').value
        errors = []
        if len(positions) != 6 or not all(math.isfinite(float(v)) for v in positions):
            errors.append('platform_preplace_arm_positions must contain six finite values')
        elif all(abs(float(v)) < 1e-9 for v in positions):
            errors.append('platform_preplace_arm_positions still contains the zero placeholder')
        return errors

    def point_target_errors(self, target):
        errors = []
        if not self.valid_target(target, 'chair'):
            errors.append(self.bounds_message(
                'chair target', target, 'chair_workspace_min', 'chair_workspace_max'))
            return errors
        try:
            aim, destination, _ = self.pointing_poses(target)
        except RuntimeError as exc:
            errors.append(str(exc))
            return errors
        for label, pose in (('aim pose', aim), ('point destination', destination)):
            if not self.valid_tcp_pose(pose):
                errors.append(self.bounds_message(
                    label, pose, 'tcp_workspace_min', 'tcp_workspace_max'))
        return errors

    def bag_target_errors(self, target):
        if not self.valid_target(target, 'bag'):
            return [self.bounds_message(
                'bag target', target, 'bag_workspace_min', 'bag_workspace_max')]
        try:
            pregrasp, _ = self.current_attitude_pregrasp(target)
        except RuntimeError as exc:
            return [str(exc)]
        if not self.valid_tcp_pose(pregrasp):
            return [self.bounds_message(
                'bag pregrasp', pregrasp,
                'tcp_workspace_min', 'tcp_workspace_max')]
        return []

    def bounds_message(self, label, pose,
                       minimum='chair_workspace_min', maximum='chair_workspace_max'):
        low = [float(v) for v in self.get_parameter(minimum).value]
        high = [float(v) for v in self.get_parameter(maximum).value]
        xyz = (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z)
        return (
            f'{label} outside workspace: xyz='
            f'[{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}], '
            f'allowed x[{low[0]:.3f}, {high[0]:.3f}] '
            f'y[{low[1]:.3f}, {high[1]:.3f}] '
            f'z[{low[2]:.3f}, {high[2]:.3f}]')

    def point_sequence(self):
        """Move to ready, point at a frozen chair, then return to MoveIt home."""
        try:
            self.set_state('POINT_MOVE_READY')
            if not self.motion.move_joints(self.get_parameter('ready_arm_positions').value):
                raise RuntimeError('could not reach point ready state')
            self.set_state('POINT_WAIT_CHAIR')
            target = self.wait_for_target('chair')
            if target is None:
                raise RuntimeError('no fresh stable and locked target')
            target_errors = self.point_target_errors(target)
            if target_errors:
                raise RuntimeError('; '.join(target_errors))
            self.set_state('POINT_USE_CHAIR_TARGET')
            aim, destination, target_distance = self.pointing_poses(target)
            if not self.valid_tcp_pose(aim) or not self.valid_tcp_pose(destination):
                raise RuntimeError('aim or pointing destination outside conservative bounds')
            self.get_logger().info(
                'frozen chair xyz=(%.3f, %.3f, %.3f), TCP distance=%.3fm' % (
                    target.pose.position.x, target.pose.position.y,
                    target.pose.position.z, target_distance))

            self.set_state('POINT_CLOSE_GRIPPER')
            if not self.motion.command_gripper(self.get_parameter('gripper_closed_m').value):
                raise RuntimeError('gripper close failed')
            self.set_state('POINT_AIM_AT_CHAIR')
            if not self.motion.move_pose(aim):
                raise RuntimeError('could not aim gripper at chair')
            distance_cm = round(float(
                self.get_parameter('pointing_distance_m').value) * 100.0)
            right_cm = round(float(
                self.get_parameter('pointing_right_offset_m').value) * 100.0)
            self.set_state(f'POINT_FORWARD_{distance_cm}CM_RIGHT_{right_cm}CM')
            if not self.motion.move_cartesian(destination):
                raise RuntimeError(f'{distance_cm} cm pointing motion failed')
            hold = float(self.get_parameter('point_hold_s').value)
            self.set_state(f'POINT_HOLD_{hold:.1f}S')
            deadline = time.monotonic() + hold
            while time.monotonic() < deadline:
                self.motion.ensure_not_cancelled()
                time.sleep(0.05)
            self.set_state('POINT_RETURN_HOME')
            if not self.motion.move_home():
                raise RuntimeError('point return to MoveIt home failed')
            self.set_state('IDLE')
            return True, 'chair pointing complete; returned to MoveIt home'
        except Exception as exc:
            message = 'cancelled' if self.cancelled else str(exc)
            self.get_logger().error(message)
            if self.cancelled:
                self.set_state('CANCELLED')
                return False, message
            self.set_state(f'POINT_RETURN_HOME_AFTER_FAILURE: {message}')
            try:
                returned_home = self.motion.move_home()
            except Exception as home_exc:
                returned_home = False
                self.get_logger().error(f'point home recovery failed: {home_exc}')
            if returned_home:
                self.set_state('ERROR: point failed; returned to MoveIt home')
                return False, f'{message}; returned to MoveIt home'
            self.set_state(f'ERROR: point failed; MoveIt home recovery failed: {message}')
            return False, f'{message}; MoveIt home recovery failed'
        finally:
            with self.motion_lock:
                self.running = False

    def current_attitude_pregrasp(self, target):
        """Compute a pregrasp pose backed off along the current TCP approach axis."""
        try:
            transform = self.tf_buffer.lookup_transform(
                self.get_parameter('planning_frame').value,
                self.get_parameter('end_effector_link').value,
                rclpy.time.Time())
        except TransformException as exc:
            raise RuntimeError(f'current TCP transform unavailable: {exc}') from exc
        pregrasp = copy.deepcopy(target)
        offset = self.get_parameter('bag_position_offset_base').value
        pregrasp.pose.position.x += float(offset[0])
        pregrasp.pose.position.y += float(offset[1])
        pregrasp.pose.position.z += float(offset[2])
        q = transform.transform.rotation
        pregrasp.pose.orientation = copy.deepcopy(q)
        axis = [float(v) for v in self.get_parameter('bag_approach_axis_tcp').value]
        norm = math.sqrt(sum(v*v for v in axis))
        if norm < 1e-6:
            raise RuntimeError('bag_approach_axis_tcp is invalid')
        direction = rotate_vector_by_quaternion(
            [v/norm for v in axis], [q.x, q.y, q.z, q.w])
        distance = max(
            0.10, float(self.get_parameter('bag_pregrasp_distance_m').value))
        pregrasp.pose.position.x -= direction[0] * distance
        pregrasp.pose.position.y -= direction[1] * distance
        pregrasp.pose.position.z -= direction[2] * distance
        return pregrasp, distance

    def grab_bag_sequence(self):
        """Activate bag perception, wait for a handle, pregrasp, plunge, close, and return ready."""
        try:
            self.set_state('BAG_ACTIVATE_PERCEPTION')
            self.activate_bag_perception()
            self.set_state('BAG_WAIT_HANDLE')
            # Grasp the latest live stable/locked pose. A bag selection is an
            # optional integration event and must not pin this action to an
            # old snapshot.
            target = self.wait_for_target('bag')
            if target is None:
                raise RuntimeError('no fresh stable and locked bag-handle target')
            pregrasp, _ = self.current_attitude_pregrasp(target)
            if not self.valid_target(target, 'bag') or not self.valid_tcp_pose(pregrasp):
                raise RuntimeError('bag target or pregrasp outside conservative bounds')
            self.set_state('BAG_MOVE_PREGRASP')
            if not self.motion.move_pose(pregrasp):
                raise RuntimeError('bag pregrasp failed')
            self.set_state('BAG_OPEN_GRIPPER')
            if not self.motion.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('gripper open failed')

            destination = copy.deepcopy(pregrasp)
            q = pregrasp.pose.orientation
            axis = [float(v) for v in self.get_parameter('bag_approach_axis_tcp').value]
            norm = math.sqrt(sum(v*v for v in axis))
            direction = rotate_vector_by_quaternion(
                [v/norm for v in axis], [q.x, q.y, q.z, q.w])
            distance = float(self.get_parameter('bag_approach_distance_m').value)
            destination.pose.position.x += direction[0] * distance
            destination.pose.position.y += direction[1] * distance
            destination.pose.position.z += direction[2] * distance
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    'bag approach destination', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state('BAG_CARTESIAN_APPROACH')
            if not self.motion.move_cartesian(destination):
                raise RuntimeError('bag Cartesian approach failed')
            self.set_state('BAG_CLOSE_GRIPPER')
            if not self.motion.command_gripper(self.get_parameter('gripper_closed_m').value):
                raise RuntimeError('gripper close failed')
            self.holding_bag = True
            self.set_state('BAG_HOLDING_RETURN_READY')
            if not self.motion.move_joints(self.get_parameter('ready_arm_positions').value):
                raise RuntimeError('holding bag but return to ready failed')
            self.set_state('BAG_HOLDING_READY')
            return True, 'bag grasp complete; bag is being held'
        except Exception as exc:
            message = 'cancelled' if self.cancelled else str(exc)
            self.get_logger().error(message)
            prefix = 'BAG_HOLDING_ERROR' if self.holding_bag else 'ERROR'
            self.set_state(f'{prefix}: {message}')
            return False, message
        finally:
            with self.motion_lock:
                self.running = False

    def put_bag_sequence(self):
        """Move to the platform release pose, open the gripper, and return to MoveIt home."""
        try:
            self.set_state('BAG_MOVE_PLATFORM_RELEASE_POSE')
            positions = self.get_parameter('platform_preplace_arm_positions').value
            if not self.motion.move_joints(positions):
                raise RuntimeError('failed to reach platform release pose')
            self.set_state('BAG_RELEASE_ON_PLATFORM')
            if not self.motion.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to release bag on platform')
            self.holding_bag = False
            self.set_state('BAG_RETURN_HOME')
            if not self.motion.move_home():
                raise RuntimeError('bag released but return to MoveIt home failed')
            self.set_state('IDLE')
            return True, 'bag placement complete; returned to MoveIt home'
        except Exception as exc:
            message = 'cancelled' if self.cancelled else str(exc)
            self.get_logger().error(message)
            prefix = 'BAG_HOLDING_ERROR' if self.holding_bag else 'ERROR'
            self.set_state(f'{prefix}: {message}')
            return False, message
        finally:
            with self.motion_lock:
                self.running = False

    def activate_bag_perception(self):
        """Ensure the bag detector is active without requiring a client call."""
        if not self.detect_handler_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError('bag perception service is unavailable')
        future = self.detect_handler_client.call_async(Trigger.Request())
        deadline = time.monotonic() + 2.0
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancelled:
                raise RuntimeError('cancelled')
            time.sleep(0.05)
        if not future.done():
            raise RuntimeError('bag perception service did not respond')
        response = future.result()
        if not response.success:
            raise RuntimeError(f'could not activate bag perception: {response.message}')

    def fresh_target(self, kind):
        """Return a fresh, stable, locked target in planning_frame (snapshot for selected chair)."""
        with self.data_lock:
            # A selected target is immutable for the duration of its selection.
            # Bag grasping deliberately uses the current live target instead:
            # an old selection must not make a currently locked handle stale.
            if kind == 'chair' and self.selection_kind == 'chair':
                if self.selected_target is None:
                    return None
                target = copy.deepcopy(self.selected_target)
            else:
                target = self.chair_target if kind == 'chair' else self.bag_target
                stable = self.chair_stable if kind == 'chair' else self.bag_stable
                locked = self.chair_locked if kind == 'chair' else self.bag_locked
                if target is None or not stable or not locked:
                    return None
                target = copy.deepcopy(target)
        if target.header.frame_id != self.get_parameter('planning_frame').value:
            return None
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(
            target.header.stamp)).nanoseconds / 1e9
        max_age = self.get_parameter(f'{kind}_target_max_age_s').value
        if age < -0.1 or age > max_age:
            return None
        return target

    def wait_for_target(self, kind):
        """Poll fresh_target(kind) until available, cancelled, or target_wait_timeout_s expires."""
        deadline = time.monotonic() + self.get_parameter('target_wait_timeout_s').value
        while rclpy.ok() and not self.cancelled and time.monotonic() < deadline:
            target = self.fresh_target(kind)
            if target is not None:
                return target
            time.sleep(0.05)
        return None

    def valid_target(self, target, kind):
        """Return True if target XYZ lies inside <kind>_workspace_min/max."""
        low = self.get_parameter(f'{kind}_workspace_min').value
        high = self.get_parameter(f'{kind}_workspace_max').value
        xyz = [target.pose.position.x, target.pose.position.y, target.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))

    def valid_tcp_pose(self, pose):
        """Return True if pose XYZ lies inside tcp_workspace_min/max."""
        low = self.get_parameter('tcp_workspace_min').value
        high = self.get_parameter('tcp_workspace_max').value
        xyz = [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))

def main(args=None):
    """Spin the HRIC coordinator with a 4-thread executor so action/service waits don't deadlock."""
    rclpy.init(args=args)
    node = HricCoordinator()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
