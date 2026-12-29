#!/usr/bin/env python3
"""Step3 机械臂协调节点，负责感知与工作流 Action 的安全状态机。"""
import copy
import json
import math
import threading
import time

import rclpy
from piper_laundry_manipulation_interfaces.action import (
    Basket, Fold, PickBasket, PickWasher, Place, Stack,
)
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener


from piper_laundry_manipulation.configuration import (config_path, load_mapping, load_recipes,
                                          observation_pose)
from piper_laundry_manipulation.motion import MotionMixin, rotate_vector_by_quaternion
from piper_laundry_manipulation.services.motion_controller import MotionController
from piper_laundry_manipulation.services.target_store import TargetStore
from piper_laundry_manipulation.services.workflow_runner import WorkflowRunner
from piper_laundry_manipulation.workflows.pick_basket import PickBasketWorkflow
from piper_laundry_manipulation.workflows.pick_washer import PickWasherWorkflow
from piper_laundry_manipulation.workflows.place import PlaceWorkflow
from piper_laundry_manipulation.workflows.fold import FoldWorkflow


# Default MoveIt home posture and calibrated collar-observation posture (radians).
MOVEIT_HOME_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
FOLD_ALIGNMENT_JOINT_POSITIONS = [
    0.0, 0.6527705935383993, -1.0398148084606618,
    0.0, 0.8306370976091413, 0.0,
]
class LaundryGrabCoordinator(MotionMixin, Node):
    """拥有工作流 Action 及失败恢复到 watch_front 的唯一控制权。"""

    def __init__(self):
        super().__init__('agx_laundry_grab_coordinator')
        # 此处是所有跨物品的通用参数；每种物品专属 pregrasp、夹爪与路径参数放在
        # laundry_grasp_recipes.yaml，观察关节姿势放在 laundry_observation.yaml。
        defaults = {
            'arm_group': 'arm', 'planning_frame': 'arm_base_link',
            'end_effector_link': 'tcp_link',
            'object_target_topic_prefix': '/agx_laundry/objects/',
            'object_stable_topic_suffix': '/stable',
            'object_target_topic_suffix': '/target_pose',
            'grasp_recipes_path': '', 'observation_config_path': '',
            'joint_state_topic': '/feedback/joint_states',
            'gripper_action': '/gripper_controller/follow_joint_trajectory',
            'cartesian_service': '/compute_cartesian_path',
            'execute_action': '/execute_trajectory',
            'planning_time_s': 6.0,
            'velocity_scale': 0.30, 'acceleration_scale': 0.15,
            'target_max_age_s': 2.0, 'cartesian_step_m': 0.005,
            'cartesian_min_fraction': 0.95, 'cartesian_jump_threshold': 0.0,
            'gripper_open_m': 0.0995, 'gripper_closed_m': 0.0,
            'gripper_motion_s': 2.0,
            'workspace_min': [-1.20, -1.20, -0.50],
            'workspace_max': [1.20, 1.20, 1.50],
            'tcp_workspace_min': [0.15, -0.45, -0.50],
            'tcp_workspace_max': [0.65, 0.45, 0.60],
            # Fold first aligns to the eye-in-hand collar observation, then
            # performs the configured vertical grasp and lift sequence.
            'fold_joint_positions': FOLD_ALIGNMENT_JOINT_POSITIONS,
            'fold_collar_standoff_m': 0.18,
            'fold_collar_vertical_offset_m': 0.04,
            'fold_collar_target_timeout_s': 15.0,
            'fold_grasp_descent_m': 0.035,
            'fold_grasp_lift_m': 0.20,
            'fold_post_lift_joint1_first_rad': math.radians(-25.0),
            'fold_post_lift_joint1_final_rad': math.radians(-10.0),
            'fold_post_release_joint_positions': [
                -0.6283185307179586, 1.0010161391888277,
                -1.2834453187465502, 0.0, 0.9950820197320471, 0.0,
            ],
            'fold_crumpled_shirt_standoff_m': 0.10,
            'fold_crumpled_shirt_vertical_offset_m': -0.10,
            'fold_crumpled_shirt_descent_m': 0.03,
            'fold_crumpled_shirt_lift_m': 0.23,
            'fold_crumpled_shirt_tcp_forward_m': 0.20,
            'fold_post_crumpled_shirt_forward_joint4_rad': 0.0,
            'fold_post_crumpled_shirt_forward_joint5_rad': 0.0,
            'pick_basket_joint_positions': [
                0.0, 0.9126326658678349, -0.6845879458022559,
                0.0, 0.7838622736556933, 0.0,
            ],
            'pick_basket_target_timeout_s': 15.0,
            'pick_basket_preapproach_m': 0.02,
            'pick_basket_post_grasp_joint_positions': [
                0.0, 0.660816561390093, -0.690050826360998,
                0.0, 0.16913985781077048, 0.0,
            ],
            'pick_washer_joint_positions': [
                0.0, 1.3541486067448405, -1.1602425268482706,
                0.0, 0.5183802411348358, 0.0,
            ],
            'pick_washer_target_timeout_s': 15.0,
            'pick_washer_approach_m': 0.13,
            'pick_washer_preapproach_m': 0.02,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        # 节点启动时载入并校验配置；运行中不会热更新，避免动作中标定值发生变化。
        self.recipes_path = config_path('laundry_grasp_recipes.yaml',
                                       self.get_parameter('grasp_recipes_path').value)
        self.observation_path = config_path('laundry_observation.yaml',
                                           self.get_parameter('observation_config_path').value)
        self.recipes = load_recipes(self.recipes_path)
        self.objects = tuple(self.recipes)
        self.observations = load_mapping(self.observation_path, 'observation_poses')
        self.watch_positions = observation_pose(self.observations, 'watch_front')
        self.minimum_target_stamp_ns = 0
        self.get_logger().info(f'Recipes: {self.recipes_path}; observations: {self.observation_path}')
        # 一个 recipe 可以明确指定它订阅的 YOLO 类/topic。
        self.perception_sources = {}
        for name, recipe in self.recipes.items():
            source = str(recipe.get('perception_object', name)).strip().lower()
            if not source:
                raise RuntimeError(f'{name} perception_object must be non-empty')
            self.perception_sources[name] = source
        # 运动 action、感知 subscription 与 ActionServer 同时存在；使用可重入 group 和
        # main() 的多线程 executor，避免等待底层 goal 时阻塞取消/反馈 callback。
        self.callback_group = ReentrantCallbackGroup()
        self.move_client = ActionClient(self, MoveGroup, '/move_action',
                                        callback_group=self.callback_group)
        self.execute_client = ActionClient(
            self, ExecuteTrajectory, self.get_parameter('execute_action').value,
            callback_group=self.callback_group)
        self.gripper_client = ActionClient(
            self, FollowJointTrajectory,
            self.get_parameter('gripper_action').value,
            callback_group=self.callback_group)
        self.cartesian_client = self.create_client(
            GetCartesianPath, self.get_parameter('cartesian_service').value,
            callback_group=self.callback_group)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 保留最后一个生命周期状态，让晚启动的 UI、日志也能立即读到。
        state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(
            String, '/agx_laundry/grab/state', state_qos)
        self.workflow_event_pub = self.create_publisher(
            String, '/agx_laundry/workflow/events', state_qos)
        prefix = self.get_parameter('object_target_topic_prefix').value.rstrip('/')
        for name in self.objects:
            source = self.perception_sources[name]
            self.create_subscription(
                PoseStamped, f'{prefix}/{source}' + self.get_parameter(
                    'object_target_topic_suffix').value,
                lambda message, object_name=name: self.on_object_target(object_name, message),
                10, callback_group=self.callback_group)
            self.create_subscription(
                Bool, f'{prefix}/{source}' + self.get_parameter(
                    'object_stable_topic_suffix').value,
                lambda message, object_name=name: self.on_object_stable(object_name, message),
                10, callback_group=self.callback_group)
        self.create_subscription(
            JointState, self.get_parameter('joint_state_topic').value,
            self.on_joints, 20, callback_group=self.callback_group)
        # Laundry workflow APIs are added as their sensing and motion policies
        # are defined. Fold is implemented below; the remaining endpoints are
        # intentionally motion-free placeholders.
        self.reset_observations_client = self.create_client(
            Trigger, '/agx_laundry/perception/reset_observations',
            callback_group=self.callback_group)
        self.place_server = ActionServer(
            self, Place, '/agx_laundry/watch/place',
            execute_callback=self.execute_place,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.pick_washer_server = ActionServer(
            self, PickWasher, '/agx_laundry/pick_washer',
            execute_callback=self.execute_pick_washer,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.pick_basket_server = ActionServer(
            self, PickBasket, '/agx_laundry/pick_basket',
            execute_callback=self.execute_pick_basket,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.basket_server = self.create_reserved_action_server(
            Basket, '/agx_laundry/basket', 'basket')
        self.custom_place_server = self.create_reserved_action_server(
            Place, '/agx_laundry/place', 'place')
        self.fold_server = ActionServer(
            self, Fold, '/agx_laundry/fold',
            execute_callback=self.execute_fold,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.stack_server = self.create_reserved_action_server(
            Stack, '/agx_laundry/stack', 'stack')

        # 感知 callback 与动作工作线程会并发访问这些数据；data_lock 保护传感器缓存，
        # motion_lock 保护状态机与一次只允许一个机械臂任务的规则。
        self.data_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.target_store = TargetStore(
            self.objects, self.data_lock,
            clock_now_ns=lambda: self.get_clock().now().nanoseconds)
        # Temporary compatibility aliases for the Fold workflow. New workflows
        # use TargetStore directly and no longer mutate these dictionaries.
        self.targets = self.target_store.targets
        self.target_times = self.target_store.target_times
        self.stable = self.target_store.stable
        self.joints = {}
        self.stage = 'IDLE'
        self.running = False
        self.cancelled = False
        self.active_goal_handle = None
        self.active_action_goal_handle = None
        self.active_action_feedback_type = None
        self.active_workflow_name = ''
        self.active_workflow_id = ''
        self.action_last_step = 'IDLE'
        self.action_completion_event = threading.Event()
        self.action_terminal_state = 'IDLE'
        self.motion = MotionController(
            move_joints_fn=self.move_joints,
            move_pose_fn=self.move_pose,
            move_cartesian_fn=self.move_cartesian,
            command_gripper_fn=self.command_gripper,
            current_tcp_transform_fn=self.current_tcp_transform,
            valid_target_fn=self.valid_target,
            valid_tcp_pose_fn=self.valid_tcp_pose,
            bounds_message_fn=self.bounds_message)
        self.workflow_runner = WorkflowRunner(self)
        self.pick_basket_workflow = PickBasketWorkflow(
            self, self.motion, self.target_store)
        self.pick_washer_workflow = PickWasherWorkflow(
            self, self.motion, self.target_store)
        self.place_workflow = PlaceWorkflow(self, self.motion, self.target_store)
        self.fold_workflow = FoldWorkflow(self)
        self.set_state('IDLE')

    def set_state(self, state):
        """将同一状态同时发布到持久 topic 和当前 Action feedback。"""
        if state not in ('IDLE', 'CANCELLED') and not state.startswith(
                ('ERROR:', 'PREPARE_ERROR:', 'FAILURE_RECOVERY_')):
            self.action_last_step = state
        self.status_pub.publish(String(data=state))
        self.trace_workflow_event('STATE', state=state)
        goal_handle = getattr(self, 'active_action_goal_handle', None)
        feedback_type = getattr(self, 'active_action_feedback_type', None)
        if goal_handle is not None and feedback_type is not None:
            feedback = feedback_type()
            feedback.state = state
            goal_handle.publish_feedback(feedback)
        self.get_logger().info(state)

    def trace_workflow_event(self, event, **details):
        """Publish one machine-readable event for replayable field debugging."""
        record = {
            'timestamp_ns': self.get_clock().now().nanoseconds,
            'workflow': self.active_workflow_name,
            'run_id': self.active_workflow_id,
            'event': event,
            **details,
        }
        payload = json.dumps(record, ensure_ascii=False, sort_keys=True)
        self.workflow_event_pub.publish(String(data=payload))
        self.get_logger().info(f'workflow_event={payload}')

    def finish_motion(self, stage, state):
        """收束后台动作：更新状态机，并唤醒等待 result 的 Action。"""
        with self.motion_lock:
            self.stage = stage
            self.running = False
            self.action_terminal_state = state
            self.set_state(state)
        completion_event = getattr(self, 'action_completion_event', None)
        if completion_event is not None:
            completion_event.set()

    def on_object_target(self, name, message):
        """接收 detector 的 base-frame pose；丢弃 PREPARE 移动前采集的旧目标。"""
        stamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if stamp_ns <= self.minimum_target_stamp_ns:
            return
        self.target_store.update_target(name, message)

    def on_object_stable(self, name, message):
        """接收 detector 的稳定窗口结论，与对应 target_pose 配合使用。"""
        self.target_store.update_stable(name, message.data)

    def on_joints(self, message):
        """缓存真实关节反馈，供安全检查和局部视觉伺服固定关节约束使用。"""
        with self.data_lock:
            self.joints.update(dict(zip(message.name, message.position)))

    def action_goal_callback(self, _goal):
        """任何时刻只执行一条机械臂轨迹。"""
        with self.motion_lock:
            if self.running or self.active_action_goal_handle is not None:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def action_cancel_callback(self, _goal_handle):
        """处理用户取消：标记取消并转发给当前 MoveIt 或夹爪子 goal。"""
        with self.motion_lock:
            self.cancelled = True
        LaundryGrabCoordinator.cancel_active_motion(self)
        return CancelResponse.ACCEPT

    def create_reserved_action_server(self, action_type, name, operation_name):
        """Expose a future workflow action without allowing any motion yet."""
        return ActionServer(
            self, action_type, name,
            execute_callback=lambda goal_handle: self.execute_reserved_action(
                goal_handle, action_type, operation_name),
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)

    def execute_reserved_action(self, goal_handle, action_type, operation_name):
        """Safely reject an unimplemented action without commanding hardware."""
        self.set_state(f'{operation_name.upper()}_NOT_IMPLEMENTED')
        goal_handle.abort()
        return self.action_result(
            action_type, False, 'NOT_IMPLEMENTED',
            f'{operation_name} interface is reserved; its motion algorithm is not implemented')

    @staticmethod
    def action_result(action_type, goal_reached, failed_step='', reason=''):
        """建立 Action 的最终回执。"""
        result = action_type.Result()
        result.goal_reached = bool(goal_reached)
        result.failed_step = failed_step
        result.reason = reason
        return result

    def cancel_active_motion(self):
        """取消并等待当前底层动作停止；失败恢复前绝不与旧轨迹并行运动。"""
        with self.motion_lock:
            motion_goal_handle = getattr(self, 'active_goal_handle', None)
        if motion_goal_handle is None:
            return True
        cancel_future = motion_goal_handle.cancel_goal_async()
        if cancel_future is not None:
            self.wait_future(cancel_future, 5.0)
        if hasattr(motion_goal_handle, 'get_result_async'):
            result_future = motion_goal_handle.get_result_async()
            return self.wait_future(result_future, 5.0) is not None
        return True

    @staticmethod
    def failure_reason(state, operation_name):
        """从终态提取策略抛出的原因；无异常文字时保留最终状态供诊断。"""
        if ': ' in state:
            return state.split(': ', 1)[1]
        return f'{operation_name} did not reach its goal (final state: {state})'

    def recover_failed_task_to_watch_front(self):
        """内部失败后回已知安全的 watch_front；夹爪不打开，保留当前宽度。"""
        with self.motion_lock:
            self.running = True
            self.stage = 'RECOVERING'
        self.set_state('FAILURE_RECOVERY_TO_WATCH_FRONT')
        if not LaundryGrabCoordinator.cancel_active_motion(self):
            recovery_reason = 'could not confirm the failed motion stopped; recovery was not started'
        else:
            try:
                if self.move_joints(self.watch_positions, 'laundry_failure_recovery_watch'):
                    with self.motion_lock:
                        self.stage = 'ERROR'
                        self.running = False
                    self.set_state('FAILURE_RECOVERY_AT_WATCH_FRONT')
                    return ''
                recovery_reason = 'MoveIt could not plan or execute return to watch_front'
            except Exception as exc:
                recovery_reason = f'failed to return to watch_front: {exc}'
        with self.motion_lock:
            self.stage = 'ERROR'
            self.running = False
        self.set_state(f'FAILURE_RECOVERY_ERROR: {recovery_reason}')
        return recovery_reason

    def execute_pick_basket(self, goal_handle):
        """Pick a freshly observed crumpled shirt from the configured basket pose."""
        return self.workflow_runner.execute(
            goal_handle, PickBasket, self.pick_basket_workflow)

    def execute_pick_washer(self, goal_handle):
        """Pick a freshly observed crumpled shirt from the washer pose and return home."""
        return self.workflow_runner.execute(
            goal_handle, PickWasher, self.pick_washer_workflow)

    def execute_place(self, goal_handle):
        """Execute the fixed two-pose watch Place workflow."""
        return self.workflow_runner.execute(goal_handle, Place, self.place_workflow)

    def execute_fold(self, goal_handle):
        """Release the aligned collar, then grasp and lift a crumpled shirt."""
        return self.workflow_runner.execute(goal_handle, Fold, self.fold_workflow)

    def system_errors(self):
        """检查所有物品共用的硬件、MoveIt、夹爪和 Cartesian 前置条件。"""
        errors = []
        with self.data_lock:
            joint_names = set(self.joints)
        required = {f'joint{i}' for i in range(1, 7)} | {'gripper'}
        if not required.issubset(joint_names):
            errors.append('complete real joint feedback is unavailable')
        if not self.move_client.server_is_ready():
            errors.append('/move_action unavailable')
        if not self.gripper_client.server_is_ready():
            errors.append('gripper trajectory action unavailable')
        if not self.execute_client.server_is_ready():
            errors.append('execute trajectory action unavailable')
        if not self.cartesian_client.service_is_ready():
            errors.append('Cartesian path service unavailable')
        return errors

    def fresh_stable_target(self, name):
        """取得仍在有效期内、已稳定且位于 planning_frame 的最新目标。"""
        return self.target_store.fresh_stable_target(
            name,
            float(self.get_parameter('target_max_age_s').value),
            self.get_parameter('planning_frame').value)

    def fold_alignment_parameters(self):
        """Read and validate the collar alignment, grasp, and lift parameters."""
        positions = list(self.get_parameter('fold_joint_positions').value)
        if len(positions) != 6:
            raise RuntimeError('fold_joint_positions must contain six joint values')
        try:
            positions = [float(value) for value in positions]
            standoff_m = float(self.get_parameter('fold_collar_standoff_m').value)
            vertical_offset_m = float(
                self.get_parameter('fold_collar_vertical_offset_m').value)
            timeout_s = float(self.get_parameter('fold_collar_target_timeout_s').value)
            descent_m = float(self.get_parameter('fold_grasp_descent_m').value)
            lift_m = float(self.get_parameter('fold_grasp_lift_m').value)
            joint1_first_rad = float(
                self.get_parameter('fold_post_lift_joint1_first_rad').value)
            joint1_final_rad = float(
                self.get_parameter('fold_post_lift_joint1_final_rad').value)
            post_release_positions = [float(value) for value in
                                      self.get_parameter(
                                          'fold_post_release_joint_positions').value]
            shirt_standoff_m = float(
                self.get_parameter('fold_crumpled_shirt_standoff_m').value)
            shirt_vertical_offset_m = float(self.get_parameter(
                'fold_crumpled_shirt_vertical_offset_m').value)
            shirt_descent_m = float(self.get_parameter(
                'fold_crumpled_shirt_descent_m').value)
            shirt_lift_m = float(self.get_parameter(
                'fold_crumpled_shirt_lift_m').value)
            shirt_tcp_forward_m = float(self.get_parameter(
                'fold_crumpled_shirt_tcp_forward_m').value)
            shirt_post_forward_joint4_rad = float(self.get_parameter(
                'fold_post_crumpled_shirt_forward_joint4_rad').value)
            shirt_post_forward_joint5_rad = float(self.get_parameter(
                'fold_post_crumpled_shirt_forward_joint5_rad').value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('fold alignment parameters must be numeric') from exc
        if not all(math.isfinite(value) for value in positions):
            raise RuntimeError('fold_joint_positions must be finite')
        if not math.isfinite(standoff_m) or not 0.01 <= standoff_m <= 0.20:
            raise RuntimeError('fold_collar_standoff_m must be within [0.01, 0.20] m')
        if not math.isfinite(vertical_offset_m) or not -0.10 <= vertical_offset_m <= 0.10:
            raise RuntimeError('fold_collar_vertical_offset_m must be within [-0.10, 0.10] m')
        if not math.isfinite(timeout_s) or not 0.1 <= timeout_s <= 60.0:
            raise RuntimeError('fold_collar_target_timeout_s must be within [0.1, 60] s')
        if not math.isfinite(descent_m) or not 0.005 <= descent_m <= 0.10:
            raise RuntimeError('fold_grasp_descent_m must be within [0.005, 0.10] m')
        if not math.isfinite(lift_m) or not 0.01 <= lift_m <= 0.20:
            raise RuntimeError('fold_grasp_lift_m must be within [0.01, 0.20] m')
        if len(post_release_positions) != 6 or not all(
                math.isfinite(value) for value in post_release_positions):
            raise RuntimeError('fold_post_release_joint_positions must contain six finite values')
        for name, value, lower, upper in (
                ('fold_crumpled_shirt_standoff_m', shirt_standoff_m, 0.01, 0.20),
                ('fold_crumpled_shirt_vertical_offset_m', shirt_vertical_offset_m,
                 -0.10, 0.10),
                ('fold_crumpled_shirt_descent_m', shirt_descent_m, 0.005, 0.10),
                ('fold_crumpled_shirt_lift_m', shirt_lift_m, 0.01, 0.40),
                ('fold_crumpled_shirt_tcp_forward_m', shirt_tcp_forward_m,
                 0.005, 0.20)):
            if not math.isfinite(value) or not lower <= value <= upper:
                raise RuntimeError(f'{name} must be within [{lower}, {upper}] m')
        for name, value in (
                ('fold_post_lift_joint1_first_rad', joint1_first_rad),
                ('fold_post_lift_joint1_final_rad', joint1_final_rad),
                ('fold_post_crumpled_shirt_forward_joint4_rad',
                 shirt_post_forward_joint4_rad),
                ('fold_post_crumpled_shirt_forward_joint5_rad',
                 shirt_post_forward_joint5_rad)):
            if not math.isfinite(value) or not -math.pi <= value <= math.pi:
                raise RuntimeError(f'{name} must be within [-pi, pi]')
        return (positions, standoff_m, vertical_offset_m, timeout_s, descent_m,
                lift_m, joint1_first_rad, joint1_final_rad, post_release_positions,
                shirt_standoff_m, shirt_vertical_offset_m, shirt_descent_m,
                shirt_lift_m, shirt_tcp_forward_m, shirt_post_forward_joint4_rad,
                shirt_post_forward_joint5_rad)

    def begin_fold(self):
        """Start a Fold action independent of the normal selected-object flow."""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            try:
                self.fold_alignment_parameters()
            except RuntimeError as exc:
                return False, str(exc)
            errors = self.system_errors()
            if not self.reset_observations_client.service_is_ready():
                errors.append('perception reset service unavailable; start Step 2')
            if errors:
                return False, '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.stage = 'FOLD_MOVING_TO_ALIGNMENT_POSE'
        threading.Thread(target=self.run_fold_collar_alignment, daemon=True).start()
        return True, 'FOLD_STARTED'

    def run_fold_collar_alignment(self):
        """Align to the collar, lower the TCP, close the gripper, and lift."""
        try:
            (positions, standoff_m, vertical_offset_m, timeout_s, descent_m,
             lift_m, joint1_first_rad, joint1_final_rad,
             post_release_positions, shirt_standoff_m, shirt_vertical_offset_m,
             shirt_descent_m, shirt_lift_m,
             shirt_tcp_forward_m,
             shirt_post_forward_joint4_rad,
             shirt_post_forward_joint5_rad) = self.fold_alignment_parameters()
            self.set_state('FOLD_MOVING_TO_ALIGNMENT_POSE')
            if not self.move_joints(positions, 'laundry_fold_alignment_pose'):
                raise RuntimeError('failed to reach fold alignment joint pose')

            # The camera is eye-in-hand, so every collar observation taken before
            # this motion is invalid for the final Cartesian alignment.
            with self.data_lock:
                self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
                self.targets['collar'] = None
                self.target_times['collar'] = 0.0
                self.stable['collar'] = False
            self.set_state('FOLD_RESETTING_COLLAR_OBSERVATION')
            reset_result = self.wait_future(
                self.reset_observations_client.call_async(Trigger.Request()), 5.0)
            if reset_result is None or not reset_result.success:
                raise RuntimeError('failed to reset perception after fold alignment pose')
            self.set_state('FOLD_WAITING_FOR_FRESH_COLLAR')
            deadline = time.monotonic() + timeout_s
            collar = None
            while rclpy.ok() and time.monotonic() < deadline:
                self.ensure_not_cancelled()
                collar = self.fresh_stable_target('collar')
                if collar is not None and self.valid_target(collar):
                    break
                collar = None
                time.sleep(0.05)
            if collar is None:
                raise RuntimeError('no fresh stable collar target after fold alignment pose')

            # Apply only the configured planning-frame Z offset; the default is
            # +4 cm, so the target is above the collar centre, never image-right/left.
            target_xyz = [collar.pose.position.x, collar.pose.position.y,
                          collar.pose.position.z + vertical_offset_m]
            transform = self.current_tcp_transform('before fold collar alignment')
            current_xyz = [transform.transform.translation.x,
                           transform.transform.translation.y,
                           transform.transform.translation.z]
            direction = [target_xyz[index] - current_xyz[index] for index in range(3)]
            distance_m = math.sqrt(sum(value * value for value in direction))
            if distance_m <= standoff_m:
                raise RuntimeError(
                    f'fold collar target is only {distance_m:.3f} m from TCP; '
                    f'cannot preserve {standoff_m:.3f} m clearance')
            direction = [value / distance_m for value in direction]
            destination = self.approach_standoff_pose(
                transform, target_xyz, direction, standoff_m)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    'fold collar alignment', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(
                f'FOLD_ALIGNING_COLLAR_UP_{vertical_offset_m * 100.0:G}CM_'
                f'STANDOFF_{standoff_m * 100.0:G}CM')
            if not self.move_cartesian(destination):
                raise RuntimeError('failed Cartesian alignment to collar')

            self.set_state('FOLD_OPENING_GRIPPER')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper before fold collar grasp')
            transform = self.current_tcp_transform('before fold collar grasp descent')
            descent = PoseStamped()
            descent.header.frame_id = self.get_parameter('planning_frame').value
            descent.header.stamp = self.get_clock().now().to_msg()
            descent.pose.position.x = transform.transform.translation.x
            descent.pose.position.y = transform.transform.translation.y
            descent.pose.position.z = transform.transform.translation.z - descent_m
            descent.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(descent):
                raise RuntimeError(self.bounds_message(
                    'fold collar grasp descent', descent,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'FOLD_DESCENDING_{descent_m * 100.0:G}CM_TO_GRASP')
            if not self.move_cartesian(descent):
                raise RuntimeError('failed Cartesian descent to fold collar')
            self.set_state('FOLD_CLOSING_GRIPPER')
            if not self.command_gripper(self.get_parameter('gripper_closed_m').value):
                raise RuntimeError('failed to close gripper on fold collar')
            transform = self.current_tcp_transform('before fold collar lift')
            lift = PoseStamped()
            lift.header.frame_id = self.get_parameter('planning_frame').value
            lift.header.stamp = self.get_clock().now().to_msg()
            lift.pose.position.x = transform.transform.translation.x
            lift.pose.position.y = transform.transform.translation.y
            lift.pose.position.z = transform.transform.translation.z + lift_m
            lift.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(lift):
                raise RuntimeError(self.bounds_message(
                    'fold collar lift', lift,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'FOLD_LIFTING_{lift_m * 100.0:G}CM')
            if not self.move_cartesian(lift):
                raise RuntimeError('failed Cartesian lift after fold collar grasp')
            post_lift_positions = self.current_arm_positions('after fold collar lift')
            post_lift_positions[0] = joint1_first_rad
            self.set_state(
                f'FOLD_SETTING_JOINT1_{math.degrees(joint1_first_rad):G}DEG')
            if not self.move_joints(post_lift_positions,
                                    'laundry_fold_post_lift_joint1_first'):
                raise RuntimeError('failed to set joint1 to the first post-lift angle')
            post_lift_positions[0] = joint1_final_rad
            self.set_state(
                f'FOLD_SETTING_JOINT1_{math.degrees(joint1_final_rad):G}DEG')
            if not self.move_joints(post_lift_positions,
                                    'laundry_fold_post_lift_joint1_final'):
                raise RuntimeError('failed to restore joint1 after fold collar lift')
            self.set_state('FOLD_OPENING_GRIPPER_AFTER_JOINT1')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper after fold joint1 motion')
            self.set_state('FOLD_MOVING_TO_POST_RELEASE_POSE')
            if not self.move_joints(post_release_positions,
                                    'laundry_fold_post_release_pose'):
                raise RuntimeError('failed to move to fold post-release pose')

            # The eye-in-hand camera moved with the robot, so only accept a
            # crumpled-shirt target detected after the second view pose.
            with self.data_lock:
                self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
                self.targets['crumpled_shirt'] = None
                self.target_times['crumpled_shirt'] = 0.0
                self.stable['crumpled_shirt'] = False
            self.set_state('FOLD_RESETTING_CRUMPLED_SHIRT_OBSERVATION')
            reset_result = self.wait_future(
                self.reset_observations_client.call_async(Trigger.Request()), 5.0)
            if reset_result is None or not reset_result.success:
                raise RuntimeError('failed to reset perception after fold post-release pose')
            self.set_state('FOLD_WAITING_FOR_FRESH_CRUMPLED_SHIRT')
            deadline = time.monotonic() + timeout_s
            shirt = None
            while rclpy.ok() and time.monotonic() < deadline:
                self.ensure_not_cancelled()
                shirt = self.fresh_stable_target('crumpled_shirt')
                if shirt is not None and self.valid_target(shirt):
                    break
                shirt = None
                time.sleep(0.05)
            if shirt is None:
                raise RuntimeError('no fresh stable crumpled_shirt target after fold post-release pose')

            # The grasp reference is 10 cm below the detected shirt centre;
            # approach it from the current TCP with a 10 cm standoff.
            shirt_xyz = [shirt.pose.position.x, shirt.pose.position.y,
                         shirt.pose.position.z + shirt_vertical_offset_m]
            transform = self.current_tcp_transform('before crumpled shirt approach')
            current_xyz = [transform.transform.translation.x,
                           transform.transform.translation.y,
                           transform.transform.translation.z]
            direction = [shirt_xyz[index] - current_xyz[index] for index in range(3)]
            distance_m = math.sqrt(sum(value * value for value in direction))
            if distance_m <= shirt_standoff_m:
                raise RuntimeError(
                    f'crumpled shirt target is only {distance_m:.3f} m from TCP; '
                    f'cannot preserve {shirt_standoff_m:.3f} m clearance')
            direction = [value / distance_m for value in direction]
            destination = self.approach_standoff_pose(
                transform, shirt_xyz, direction, shirt_standoff_m)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    'fold crumpled shirt approach', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(
                f'FOLD_APPROACHING_CRUMPLED_SHIRT_DOWN_'
                f'{abs(shirt_vertical_offset_m) * 100.0:G}CM_STANDOFF_'
                f'{shirt_standoff_m * 100.0:G}CM')
            if not self.move_cartesian(destination):
                raise RuntimeError('failed Cartesian approach to crumpled shirt')

            transform = self.current_tcp_transform('before crumpled shirt grasp descent')
            descent = PoseStamped()
            descent.header.frame_id = self.get_parameter('planning_frame').value
            descent.header.stamp = self.get_clock().now().to_msg()
            descent.pose.position.x = transform.transform.translation.x
            descent.pose.position.y = transform.transform.translation.y
            descent.pose.position.z = transform.transform.translation.z - shirt_descent_m
            descent.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(descent):
                raise RuntimeError(self.bounds_message(
                    'fold crumpled shirt grasp descent', descent,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(
                f'FOLD_DESCENDING_{shirt_descent_m * 100.0:G}CM_TO_CRUMPLED_SHIRT')
            if not self.move_cartesian(descent):
                raise RuntimeError('failed Cartesian descent to crumpled shirt')
            self.set_state('FOLD_CLOSING_GRIPPER_ON_CRUMPLED_SHIRT')
            if not self.command_gripper(self.get_parameter('gripper_closed_m').value):
                raise RuntimeError('failed to close gripper on crumpled shirt')
            transform = self.current_tcp_transform('before crumpled shirt lift')
            lift = PoseStamped()
            lift.header.frame_id = self.get_parameter('planning_frame').value
            lift.header.stamp = self.get_clock().now().to_msg()
            lift.pose.position.x = transform.transform.translation.x
            lift.pose.position.y = transform.transform.translation.y
            lift.pose.position.z = transform.transform.translation.z + shirt_lift_m
            lift.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(lift):
                raise RuntimeError(self.bounds_message(
                    'fold crumpled shirt lift', lift,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'FOLD_LIFTING_CRUMPLED_SHIRT_{shirt_lift_m * 100.0:G}CM')
            if not self.move_cartesian(lift):
                raise RuntimeError('failed Cartesian lift after crumpled shirt grasp')
            # Phase 3: Advance along the current TCP local +Z axis, level J4/J5, release, and home.
            transform = self.current_tcp_transform('before crumpled shirt TCP +Z motion')
            rotation = transform.transform.rotation
            quaternion = [rotation.x, rotation.y, rotation.z, rotation.w]
            quaternion_norm = math.sqrt(sum(value * value for value in quaternion))
            if not math.isfinite(quaternion_norm) or quaternion_norm < 1e-9:
                raise RuntimeError('TCP orientation is invalid before crumpled shirt TCP +Z motion')
            local_z_in_base = rotate_vector_by_quaternion(
                [0.0, 0.0, 1.0],
                [value / quaternion_norm for value in quaternion])
            forward = PoseStamped()
            forward.header.frame_id = self.get_parameter('planning_frame').value
            forward.header.stamp = self.get_clock().now().to_msg()
            forward.pose.position.x = (
                transform.transform.translation.x + local_z_in_base[0] * shirt_tcp_forward_m)
            forward.pose.position.y = (
                transform.transform.translation.y + local_z_in_base[1] * shirt_tcp_forward_m)
            forward.pose.position.z = (
                transform.transform.translation.z + local_z_in_base[2] * shirt_tcp_forward_m)
            forward.pose.orientation = copy.deepcopy(rotation)
            if not self.valid_tcp_pose(forward):
                raise RuntimeError(self.bounds_message(
                    'fold crumpled shirt TCP +Z motion', forward,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(
                f'FOLD_MOVING_CRUMPLED_SHIRT_TCP_PLUS_Z_{shirt_tcp_forward_m * 100.0:G}CM')
            if not self.move_cartesian(forward):
                raise RuntimeError('failed Cartesian TCP +Z motion after crumpled shirt lift')
            post_forward_positions = self.current_arm_positions(
                'after crumpled shirt TCP +Z motion')
            post_forward_positions[3] = shirt_post_forward_joint4_rad
            post_forward_positions[4] = shirt_post_forward_joint5_rad
            self.set_state(
                f'FOLD_SETTING_JOINT4_JOINT5_'
                f'{math.degrees(shirt_post_forward_joint4_rad):G}_'
                f'{math.degrees(shirt_post_forward_joint5_rad):G}DEG')
            if not self.move_joints(
                    post_forward_positions,
                    'laundry_fold_post_crumpled_shirt_forward_joint4_joint5'):
                raise RuntimeError('failed to set joint4 and joint5 after crumpled shirt TCP +Z motion')
            self.set_state('FOLD_OPENING_GRIPPER_AFTER_CRUMPLED_SHIRT_LIFT')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper after crumpled shirt lift')
            self.set_state('FOLD_RETURNING_HOME_AFTER_CRUMPLED_SHIRT_RELEASE')
            if not self.move_joints(MOVEIT_HOME_JOINT_POSITIONS, 'laundry_fold_home'):
                raise RuntimeError('failed to return home after crumpled shirt release')
            completion_stage, completion_state = (
                'IDLE', 'FOLD_CRUMPLED_SHIRT_RELEASED_AT_HOME')
        except Exception as exc:
            completion_stage = 'ERROR'
            completion_state = ('CANCELLED' if self.cancelled else f'ERROR: {exc}')
        finally:
            self.finish_motion(completion_stage, completion_state)

def main(args=None):
    """以多线程 executor 运行感知 callback、ActionServer 与后台动作结果。"""
    rclpy.init(args=args)
    node = LaundryGrabCoordinator()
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
