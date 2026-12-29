#!/usr/bin/env python3
"""Step3 抓取协调节点：把选择、感知、策略与机械臂动作串成一个安全状态机。

此节点不做 YOLO 推理，也不把每种物品的抓法写死在自身逻辑中。它读取 recipe，锁定已选
物品及其稳定三维目标，再把 Pick 分派给对应 strategy；共享的 motion mixin 负责 MoveIt、
Cartesian、夹爪与 TF。对外只提供 Pick 和 Place action；终端选物会自动进入观察姿势。
"""
import copy
import math
import threading
import time

import rclpy
from piper_restaurant_manipulation_interfaces.action import Pick, Place
from piper_restaurant_manipulation_interfaces.srv import SelectObject
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped, Vector3Stamped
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


from piper_restaurant_manipulation.configuration import (basic_grasp_errors, config_path,
                                          load_mapping, load_recipes,
                                          observation_pose, recipe_aliases)
from piper_restaurant_manipulation.motion import MotionMixin
from piper_restaurant_manipulation.observation import ObservationMixin
from piper_restaurant_manipulation.strategies.side_grasp import SideGraspStrategy
from piper_restaurant_manipulation.strategies.top_down import TopDownStrategy
from piper_restaurant_manipulation.strategies.fruit_aim import FruitAimStrategy


MOVEIT_HOME_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class RestaurantGrabCoordinator(ObservationMixin, SideGraspStrategy,
                                TopDownStrategy, FruitAimStrategy,
                                MotionMixin, Node):
    """拥有选物、目标锁定、生命周期 Action 及失败恢复到 watch_front 的唯一控制权。"""

    def __init__(self):
        super().__init__('agx_restaurant_grab_coordinator')
        # 此处是所有跨物品的通用参数；每种物品专属 pregrasp、夹爪与路径参数放在
        # restaurant_grasp_recipes.yaml，观察关节姿势放在 restaurant_observation.yaml。
        defaults = {
            'arm_group': 'arm', 'planning_frame': 'arm_base_link',
            'end_effector_link': 'tcp_link',
            'object_target_topic_prefix': '/agx_restaurant/objects/',
            'object_stable_topic_suffix': '/stable',
            'object_target_topic_suffix': '/target_pose',
            'object_red_point_error_topic_suffix': '/red_point_error_px',
            'grasp_recipes_path': '', 'observation_config_path': '',
            'prepare_timeout_s': 15.0, 'observation_settle_s': 1.0,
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
            'tcp_workspace_min': [0.15, -0.45, 0.00],
            'tcp_workspace_max': [0.65, 0.45, 0.60],
            'camera_extrinsics_configured': False, 'tcp_configured': False,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        # 节点启动时载入并校验配置；运行中不会热更新，避免动作中标定值发生变化。
        self.recipes_path = config_path('restaurant_grasp_recipes.yaml',
                                       self.get_parameter('grasp_recipes_path').value)
        self.observation_path = config_path('restaurant_observation.yaml',
                                           self.get_parameter('observation_config_path').value)
        self.recipes = load_recipes(self.recipes_path)
        self.objects = tuple(self.recipes)
        self.aliases = recipe_aliases(self.recipes)
        self.observations = load_mapping(self.observation_path, 'observation_poses')
        self.watch_positions = observation_pose(self.observations, 'watch_front')
        for name, recipe in self.recipes.items():
            if recipe['observation'] not in self.observations:
                raise ValueError(f'{name}: unknown observation {recipe["observation"]}')
        self.current_observation = ''
        self.minimum_target_stamp_ns = 0
        self.get_logger().info(f'Recipes: {self.recipes_path}; observations: {self.observation_path}')
        # 一个 recipe 可以明确指定它订阅的 YOLO 类/topic。
        self.perception_sources = {}
        for name, recipe in self.recipes.items():
            source = str(recipe.get('perception_object', name)).strip().lower()
            if not source:
                raise RuntimeError(f'{name} perception_object must be non-empty')
            self.perception_sources[name] = source
        self.start_handlers = {
            'side_grasp': self.run_side_grasp,
            'top_down': self.run_top_down_grasp,
            'fruit_aim': self.run_fruit_aim,
        }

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

        # 保留最后一个生命周期状态，让晚启动的 UI、日志或 selector 也能立即读到。
        state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(
            String, '/agx_restaurant/grab/state', state_qos)
        selection_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.selection_pub = self.create_publisher(
            String, '/agx_restaurant/selected_object', selection_qos)
        self.catalog_pub = self.create_publisher(
            String, '/agx_restaurant/object_catalog', selection_qos)
        # 启动时明确为“未选择”，并发布 catalog 给终端/UI 建立可选物品清单。
        self.selection_pub.publish(String(data=''))
        self.catalog_pub.publish(String(data=self.object_catalog_json()))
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
        error_suffix = self.get_parameter('object_red_point_error_topic_suffix').value
        for source in set(self.perception_sources.values()):
            self.create_subscription(
                Vector3Stamped, f'{prefix}/{source}{error_suffix}',
                lambda message, object_source=source: self.on_red_point_error(
                    object_source, message),
                10, callback_group=self.callback_group)
        # 终端选择会自动开始内部观察；Pick/Place 是唯一的公开 action。
        self.create_service(SelectObject, '/agx_restaurant/select_object',
                            self.select_object, callback_group=self.callback_group)
        self.reset_observations_client = self.create_client(
            Trigger, '/agx_restaurant/perception/reset_observations',
            callback_group=self.callback_group)
        self.pick_server = ActionServer(
            self, Pick, '/agx_restaurant/watch/pick',
            execute_callback=self.execute_pick,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.place_server = ActionServer(
            self, Place, '/agx_restaurant/watch/place',
            execute_callback=self.execute_place,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)

        # 感知 callback 与动作工作线程会并发访问这些数据；data_lock 保护传感器缓存，
        # motion_lock 保护状态机、选择与一次只允许一个机械臂任务的规则。
        self.data_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.targets = {name: None for name in self.objects}
        self.target_times = {name: 0.0 for name in self.objects}
        self.stable = {name: False for name in self.objects}
        self.red_point_errors = {source: None for source in self.perception_sources.values()}
        self.red_point_error_times = {source: 0.0 for source in self.perception_sources.values()}
        self.red_point_error_sequences = {source: 0 for source in self.perception_sources.values()}
        self.joints = {}
        self.selected_object = ''
        self.locked_object = ''
        self.locked_target = None
        self.stage = 'IDLE'
        self.running = False
        self.cancelled = False
        self.active_goal_handle = None
        self.active_action_goal_handle = None
        self.active_action_feedback_type = None
        self.action_last_step = 'IDLE'
        self.action_completion_event = threading.Event()
        self.action_terminal_state = 'IDLE'
        self.set_state('IDLE')

    def set_state(self, state):
        """将同一状态同时发布到持久 topic 和当前 Action feedback。"""
        if state not in ('IDLE', 'CANCELLED') and not state.startswith(
                ('ERROR:', 'PREPARE_ERROR:', 'FAILURE_RECOVERY_')):
            self.action_last_step = state
        self.status_pub.publish(String(data=state))
        goal_handle = getattr(self, 'active_action_goal_handle', None)
        feedback_type = getattr(self, 'active_action_feedback_type', None)
        if goal_handle is not None and feedback_type is not None:
            feedback = feedback_type()
            feedback.state = state
            goal_handle.publish_feedback(feedback)
        self.get_logger().info(state)

    def finish_motion(self, stage, state, *, observation=None, reset=False):
        """收束后台动作：更新状态机、可选清空选择，并唤醒等待 result 的 Action。"""
        with self.motion_lock:
            if reset:
                self.locked_object = ''
                self.locked_target = None
                self.selected_object = ''
                self.selection_pub.publish(String(data=''))
            if observation is not None:
                self.current_observation = observation
            self.stage = stage
            self.running = False
            self.action_terminal_state = state
            self.set_state(state)
        completion_event = getattr(self, 'action_completion_event', None)
        if completion_event is not None:
            completion_event.set()

    def on_object_target(self, name, message):
        """接收 detector 的 base-frame pose；丢弃 PREPARE 移动前采集的旧目标。"""
        with self.data_lock:
            stamp_ns = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
            if stamp_ns <= self.minimum_target_stamp_ns:
                return
            self.targets[name] = message
            self.target_times[name] = time.monotonic()

    def on_object_stable(self, name, message):
        """接收 detector 的稳定窗口结论，与对应 target_pose 配合使用。"""
        with self.data_lock:
            self.stable[name] = bool(message.data)

    def on_joints(self, message):
        """缓存真实关节反馈，供安全检查和局部视觉伺服固定关节约束使用。"""
        with self.data_lock:
            self.joints.update(dict(zip(message.name, message.position)))

    def on_red_point_error(self, source, message):
        """缓存框中心的像素误差及序号，供 fruit 视觉伺服读取新帧。"""
        with self.data_lock:
            error = (float(message.vector.x), float(message.vector.y))
            self.red_point_errors[source] = error
            self.red_point_error_times[source] = time.monotonic()
            self.red_point_error_sequences[source] += 1
    @staticmethod
    def respond(response, success, message):
        """填充 Trigger 风格 service 回应，统一所有同步接口的返回格式。"""
        response.success = bool(success)
        response.message = message
        return response

    def object_catalog_json(self):
        """生成供 selector/UI 使用的持久 JSON 物品目录。"""
        import json
        return json.dumps({
            name: {'aliases': recipe.get('aliases', []), 'enabled': recipe['enabled']}
            for name, recipe in self.recipes.items()}, ensure_ascii=False)

    def select_object(self, request, response):
        """选择物品后自动移动到其观察位，并等待稳定检测锁定目标。"""
        typed = request.object_name.strip().lower()
        name = self.aliases.get(typed, typed)
        if hasattr(response, 'object_name'):
            response.object_name = ''
            response.auto_prepare = False
        with self.motion_lock:
            if self.running:
                response.success = False
                response.message = 'motion is busy'
                return response
            if name not in self.objects:
                response.success = False
                response.message = f'unsupported object {name!r}; choose one of {list(self.objects)}'
                return response
            self.selected_object = name
            # A new terminal selection invalidates the previous selection's lock.
            self.locked_object = ''
            self.locked_target = None
            self.selection_pub.publish(String(data=name))
            self.set_state(f'{name.upper()}_SELECTED')
            profile = self.recipes[name]['observation']
            try:
                positions = observation_pose(self.observations, profile)
            except (TypeError, ValueError) as exc:
                response.success = False
                response.message = str(exc)
                return response
            errors = self.system_errors()
            if not self.reset_observations_client.service_is_ready():
                errors.append('perception reset service unavailable; start Step 2')
            if errors:
                response.success = False
                response.message = '; '.join(errors)
                return response
            self.running = True
            self.cancelled = False
            self.stage = 'PREPARING'
            self.current_observation = ''
        threading.Thread(target=self.prepare_observation,
                         args=(name, profile, positions), daemon=True).start()
        response.success = True
        response.message = f'{name.upper()}_SELECTED; moving to {profile} and locking stable target'
        if hasattr(response, 'object_name'):
            response.object_name = name
            response.auto_prepare = True
        return response

    def action_goal_callback(self, _goal):
        """Pick 与 Place 没有先后状态限制，但任何时刻只执行一条机械臂轨迹。"""
        with self.motion_lock:
            if self.running or self.active_action_goal_handle is not None:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def action_cancel_callback(self, _goal_handle):
        """处理用户取消：标记取消并转发给当前 MoveIt 或夹爪子 goal。"""
        with self.motion_lock:
            self.cancelled = True
        RestaurantGrabCoordinator.cancel_active_motion(self)
        return CancelResponse.ACCEPT

    @staticmethod
    def action_result(action_type, goal_reached, failed_step='', reason=''):
        """建立 Pick 或 Place 的最终回执。"""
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
        if not RestaurantGrabCoordinator.cancel_active_motion(self):
            recovery_reason = 'could not confirm the failed motion stopped; recovery was not started'
        else:
            try:
                if self.move_joints(self.watch_positions, 'restaurant_failure_recovery_watch'):
                    with self.motion_lock:
                        self.current_observation = 'watch_front'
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

    def execute_pick(self, goal_handle):
        return self.execute_action(goal_handle, Pick, 'pick', self.begin_pick,
                                   lambda state, stage: stage in ('HOLDING', 'ALIGNED'))

    def execute_place(self, goal_handle):
        return self.execute_action(
            goal_handle, Place, 'place', self.begin_place,
            lambda state, stage: state.endswith('_PLACED') and stage == 'IDLE')

    def execute_action(self, goal_handle, action_type, operation_name, begin, succeeded):
        """运行 Pick/Place，保留取消、反馈和失败回 watch 的统一处理。"""
        with self.motion_lock:
            if self.running or self.active_action_goal_handle is not None:
                result = self.action_result(action_type, False, 'GOAL_ACCEPTANCE', 'motion busy')
                goal_handle.abort()
                return result
            self.active_action_goal_handle = goal_handle
            self.active_action_feedback_type = action_type.Feedback
            self.action_last_step = f'{operation_name.upper()}_PRECHECK'
            self.action_completion_event.clear()
        try:
            accepted, reason = begin()
            if not accepted:
                goal_handle.abort()
                return self.action_result(action_type, False, self.action_last_step, reason)
            if goal_handle.is_cancel_requested:
                self.action_cancel_callback(goal_handle)
            while rclpy.ok() and not self.action_completion_event.wait(timeout=0.05):
                if goal_handle.is_cancel_requested:
                    self.action_cancel_callback(goal_handle)
            state = self.action_terminal_state
            stage = self.stage
            if goal_handle.is_cancel_requested or self.cancelled:
                goal_handle.canceled()
                return self.action_result(
                    action_type, False, self.action_last_step,
                    f'{operation_name} cancelled by client')
            if succeeded(state, stage):
                goal_handle.succeed()
                return self.action_result(action_type, True)
            else:
                failed_step = self.action_last_step
                reason = self.failure_reason(state, operation_name)
                recovery_reason = self.recover_failed_task_to_watch_front()
                if recovery_reason:
                    reason = f'{reason}; watch_front recovery failed: {recovery_reason}'
                else:
                    reason = f'{reason}; returned to watch_front with gripper unchanged'
                if goal_handle.is_cancel_requested or self.cancelled:
                    goal_handle.canceled()
                    return self.action_result(
                        action_type, False, failed_step,
                        f'{operation_name} cancelled by client during failure recovery')
                goal_handle.abort()
                return self.action_result(action_type, False, failed_step, reason)
        finally:
            with self.motion_lock:
                self.active_action_goal_handle = None
                self.active_action_feedback_type = None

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


    def start_recipe_errors(self, name):
        """检查该物品的 recipe/标定/strategy；这些专属检查不放在通用 ready()。"""
        recipe = self.recipes[name]
        if not recipe['enabled']:
            return [f'{name} grasp recipe is disabled; start is disabled']
        commissioning_mode = str(
            recipe.get('commissioning', {}).get('mode', '')).strip()
        alignment_only = commissioning_mode == 'top_alignment_only'
        top_mode = commissioning_mode in ('top_alignment_only', 'top_grasp')
        if not recipe['calibrated'] and not alignment_only:
            return [f'{name} grasp recipe is not calibrated; start is disabled']
        handler = str(recipe['start_handler']).strip()
        if top_mode and handler != 'fruit_aim':
            return [f'{commissioning_mode} commissioning requires fruit_aim']
        if handler not in self.start_handlers:
            return [f'{name} start code is not implemented; start is disabled']
        errors = basic_grasp_errors(recipe)
        try:
            observation_pose(self.observations, recipe['observation'])
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        for key in ('camera_extrinsics_configured', 'tcp_configured'):
            if not self.get_parameter(key).value:
                errors.append(f'{key} is false')
        if not recipe['perception_enabled']:
            errors.append(f'{name} perception is not enabled')
        if errors:
            return errors
        if handler == 'fruit_aim':
            errors.extend(self.fruit_aim_start_errors(name))
        return errors

    def fresh_stable_target(self, name):
        """取得仍在有效期内、已稳定且位于 planning_frame 的最新目标。"""
        with self.data_lock:
            target = copy.deepcopy(self.targets[name])
            received_at = self.target_times[name]
            stable = self.stable[name]
        if target is None or not stable:
            return None
        max_age = float(self.get_parameter('target_max_age_s').value)
        stamp_ns = target.header.stamp.sec * 1000000000 + target.header.stamp.nanosec
        capture_age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if (not math.isfinite(max_age) or max_age <= 0.0 or
                time.monotonic() - received_at > max_age or
                not 0.0 <= capture_age <= max_age):
            return None
        if target.header.frame_id != self.get_parameter('planning_frame').value:
            return None
        return target

    def begin_pick(self):
        """开始一次 Pick；只使用选择后锁定的 pose，不重新要求 stable topic。"""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            if not self.locked_object or self.locked_target is None:
                return False, 'no locked target; type an object and wait for stable detection'
            errors = self.system_errors()
            errors.extend(self.start_recipe_errors(self.locked_object))
            if errors:
                return False, '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.stage = 'MOVING_TO_PREGRASP'
            self.current_observation = ''
            name = self.locked_object
        threading.Thread(target=self.dispatch_locked_start, daemon=True).start()
        return True, f'{name.upper()}_PICK_STARTED_WITH_LOCKED_TARGET'

    def begin_place(self):
        """开始 Place；只需当前选择，不依赖 stable target 或 Pick。"""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            # A target pose is irrelevant to a configured joint-space place
            # sequence.  Prefer a lock when one exists, otherwise place the
            # currently selected object directly.
            name = self.locked_object or self.selected_object
            if not name:
                return False, 'no selected object; type an object before Place'
            try:
                self.object_place_positions(name)
            except Exception as exc:
                return False, f'place is not ready: {exc}'
            errors = self.system_errors()
            if errors:
                return False, '; '.join(errors)
            self.running = True
            self.cancelled = False
        threading.Thread(target=self.place_locked_object,
                         args=(name,), daemon=True).start()
        return True, f'{name.upper()}_PLACE_STARTED'

    def dispatch_locked_start(self):
        """只按已锁定物品的标定 start_handler 分派，防止选择在动作中改变。"""
        handler_name = str(self.recipes[self.locked_object]['start_handler']).strip()
        handler = self.start_handlers.get(handler_name)
        if handler is not None:
            handler()
            return
        self.finish_motion('ERROR', f'ERROR: no start handler for {self.locked_object}')

    def object_place_positions(self, name):
        """读取并严格校验物品专用的六关节放置配置。"""
        recipe = self.recipes.get(name, {})
        poses = recipe.get('poses', {}) if isinstance(recipe, dict) else {}
        if poses.get('place_at_pregrasp', False):
            positions = poses.get('pregrasp_joint_positions', [])
        else:
            positions = poses.get('place_joint_positions', [])
        if not isinstance(positions, list) or len(positions) != 6:
            raise RuntimeError(f'{name} place position is not configured')
        try:
            positions = [float(value) for value in positions]
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f'{name} place joint positions are non-numeric') from exc
        if not all(math.isfinite(value) for value in positions):
            raise RuntimeError(f'{name} place joint positions are not finite')
        return positions

    def place_locked_object(self, object_name=None):
        """Place 后台工作体：到放置位、按 recipe 动作、放下并回 home。"""
        try:
            name = object_name or self.locked_object or self.selected_object
            if not name:
                raise RuntimeError('no selected object for Place')
            place_positions = self.object_place_positions(name)
            place_config = self.recipes[name].get('poses', {})
            initial_descent_m = float(place_config.get('place_initial_descent_m', 0.0))
            if initial_descent_m:
                transform = self.current_tcp_transform(
                    f'before {name} initial place descent')
                descent = PoseStamped()
                descent.header.frame_id = self.get_parameter('planning_frame').value
                descent.header.stamp = self.get_clock().now().to_msg()
                descent.pose.position.x = transform.transform.translation.x
                descent.pose.position.y = transform.transform.translation.y
                descent.pose.position.z = transform.transform.translation.z - initial_descent_m
                descent.pose.orientation = copy.deepcopy(transform.transform.rotation)
                self.set_state(
                    f'PLACING_{name.upper()}_INITIAL_DESCENDING_{initial_descent_m * 100.0:G}CM')
                if not self.move_cartesian(descent):
                    raise RuntimeError(
                        f'failed initial descent {initial_descent_m * 100.0:G} cm for {name} place')
            self.set_state(f'PLACING_{name.upper()}_MOVING_TO_PLACE')
            # First move to the recorded place pose.  Selected recipes then
            # issue one normal joint-space move with only J5 changed to zero.
            place_ok = self.move_joints(place_positions, f'restaurant_{name}_place')
            if not place_ok:
                raise RuntimeError(f'failed to move {name} to place pose')
            if place_config.get('joint5_zero_before_release', False):
                self.set_state(f'PLACING_{name.upper()}_SETTING_JOINT5_ZERO')
                joint5_zero_positions = list(place_positions)
                joint5_zero_positions[4] = 0.0
                if not self.move_joints(
                        joint5_zero_positions,
                        f'restaurant_{name}_place_joint5_zero'):
                    raise RuntimeError(f'failed to set {name} joint5 to zero at place pose')
            descent_m = float(place_config.get('place_descent_m', 0.0))
            if descent_m:
                transform = self.current_tcp_transform(
                    f'before {name} place descent')
                descent = PoseStamped()
                descent.header.frame_id = self.get_parameter('planning_frame').value
                descent.header.stamp = self.get_clock().now().to_msg()
                descent.pose.position.x = transform.transform.translation.x
                descent.pose.position.y = transform.transform.translation.y
                descent.pose.position.z = transform.transform.translation.z - descent_m
                descent.pose.orientation = copy.deepcopy(transform.transform.rotation)
                self.set_state(
                    f'PLACING_{name.upper()}_DESCENDING_{descent_m * 100.0:G}CM')
                if not self.move_cartesian(descent):
                    raise RuntimeError(f'failed to descend {descent_m * 100.0:G} cm for {name} place')
            self.set_state(f'PLACING_{name.upper()}_RELEASING')
            if not self.command_gripper(self.get_parameter('gripper_open_m').value):
                raise RuntimeError(f'failed to release {name} at place pose')
            self.set_state(f'PLACING_{name.upper()}_RETURNING_HOME')
            # MoveIt's arm named state ``home`` is J1...J6 = 0 rad, not watch_front.
            # Home is a new pose, so J5 may move with the normal home trajectory.
            home_ok = self.move_joints(MOVEIT_HOME_JOINT_POSITIONS,
                                       'restaurant_place_home')
            if not home_ok:
                raise RuntimeError(f'failed to return home after placing {name}')
            if place_config.get('close_gripper_after_place', True):
                self.set_state(f'PLACING_{name.upper()}_CLOSING_GRIPPER')
                if not self.command_gripper(self.get_parameter('gripper_closed_m').value):
                    raise RuntimeError(f'failed to close gripper at home after placing {name}')
            completion_stage = 'IDLE'
            completion_state = f'{name.upper()}_PLACED'
        except Exception as exc:
            completion_stage, completion_state = 'ERROR', f'ERROR: {exc}'
        finally:
            self.finish_motion(
                completion_stage, completion_state,
                observation='')


def main(args=None):
    """以多线程 executor 运行感知 callback、ActionServer 与后台动作结果。"""
    rclpy.init(args=args)
    node = RestaurantGrabCoordinator()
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
