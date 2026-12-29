#!/usr/bin/env python3
"""Step3 抓取协调节点：把选择、感知、策略与机械臂动作串成一个安全状态机。

此节点不做 YOLO 推理，也不把每种物品的抓法写死在自身逻辑中。它读取 recipe，锁定已选
物品及其稳定三维目标，再把 Pick 分派给对应 strategy；共享的 motion mixin 负责 MoveIt、
Cartesian、夹爪与 TF。Pick action 自行完成选物、观察、锁定与抓取。

手搓一个协调节点时，可把它拆成下面这条单向数据流：

    detector / joint_states / TF callbacks
                 |  (只缓存数据，绝不在 callback 中驱动机械臂)
                 v
    Pick action -> prepare observation -> fresh + stable target -> lock target
                 -> strategy (side_grasp / top_down / ...) -> HOLDING
    Place action -> recorded place pose -> recipe release sequence -> IDLE

关键分层：

* ``configuration.py`` 校验 YAML recipe；这里仅消费已校验的物品专属数值。
* ``ObservationMixin`` 移到观察位并等待新鲜、稳定的感知结果。
* strategy 只描述“如何抓这个物体”；``MotionMixin`` 是唯一直接调用 MoveIt、Cartesian、
  gripper 和 TF 的位置。
* 本类拥有 Action 生命周期、状态发布、选中/锁定对象，以及 Pick/Place 的串行执行权。

实现时要守住四个不变量：

1. 感知 callback 只能更新缓存；实际动作只能由 Pick/Place 后台线程发起。
2. 开始 Pick 后把 ``locked_object`` 和深拷贝的 ``locked_target`` 固定下来，之后即使
   detector 继续更新，也不能改变本次轨迹的目标。
3. ``motion_lock`` 保护状态机，任意时刻只能有一个 Pick 或 Place；每个运动原语都检查取消。
4. 每个阶段先 ``set_state()`` 再执行运动；任一步失败均抛异常，最终由 ``finish_motion()``
   收束成成功、取消或错误状态，避免留下“机械臂已停止但 action 仍在运行”的悬挂任务。

如果从零实现，先写 ``move_joints``、``move_cartesian``、``command_gripper`` 三个可失败且
可取消的原语，再按上述状态流组合它们；不要把关节角、物品偏移或放置顺序硬编码到 action
callback，而应放入 recipe。
"""
import copy
import math
import threading
import time

import rclpy
from piper_pick_place_interfaces.action import MoveToView, Pick, Place, PullRack, PushRack
from piper_pick_place_interfaces.srv import SelectObject
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener


from piper_pick_place.configuration import (basic_grasp_errors, config_path,
                                          finite_vector,
                                          load_mapping, load_recipes,
                                          observation_pose, rack_pull_errors, rack_push_errors,
                                          recipe_aliases)
from piper_pick_place.motion import MotionMixin
from piper_pick_place.observation import ObservationMixin
from piper_pick_place.strategies.side_grasp import SideGraspStrategy
from piper_pick_place.strategies.top_down import TopDownStrategy
from piper_pick_place.strategies.fruit_aim import FruitAimStrategy
from piper_pick_place.strategies.target_approach import TargetApproachStrategy
from piper_pick_place.strategies.center_approach import CenterApproachStrategy
from piper_pick_place.strategies.front_diagonal import FrontDiagonalGrasp
from piper_pick_place.strategies.rack_left_place import RackLeftPlaceStrategy
from piper_pick_place.strategies.rack_pull import RackPullStrategy
from piper_pick_place.strategies.rack_push import RackPushStrategy
from piper_pick_place.strategies.rack_push_place import RackPushPlaceStrategy


MOVEIT_HOME_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class PnPGrabCoordinator(ObservationMixin, SideGraspStrategy,
                                TopDownStrategy, FruitAimStrategy,
                                TargetApproachStrategy,
                                CenterApproachStrategy,
                                RackLeftPlaceStrategy,
                                RackPullStrategy,
                                RackPushPlaceStrategy,
                                RackPushStrategy,
                                MotionMixin, Node):
    """拥有选物、目标锁定、生命周期 Action 及失败恢复到 watch_front 的唯一控制权。"""

    def __init__(self):
        super().__init__('agx_pnp_grab_coordinator')
        # 此处是所有跨物品的通用参数；每种物品专属 pregrasp、夹爪与路径参数放在
        # pnp_grasp_recipes.yaml，观察关节姿势放在 pnp_observation.yaml。
        defaults = {
            'arm_group': 'arm', 'planning_frame': 'arm_base_link',
            'end_effector_link': 'tcp_link',
            'object_target_topic_prefix': '/agx_pnp/objects/',
            'object_stable_topic_suffix': '/stable',
            'object_target_topic_suffix': '/target_pose',
            'object_red_point_error_topic_suffix': '/red_point_error_px',
            'grasp_recipes_path': '', 'observation_config_path': '',
            'prepare_timeout_s': 15.0, 'observation_settle_s': 1.0,
            'joint_state_topic': '/feedback/joint_states',
            'view_color_topic': '/arm_camera/arm_camera/color/image_raw',
            'view_depth_topic': '/arm_camera/arm_camera/aligned_depth_to_color/image_raw',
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
        self.recipes_path = config_path('pnp_grasp_recipes.yaml',
                                       self.get_parameter('grasp_recipes_path').value)
        self.observation_path = config_path('pnp_observation.yaml',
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
            'front_diagonal': self.run_front_diagonal_grasp,
            'target_approach': self.run_target_approach,
            'center_approach': self.run_center_approach,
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
            String, '/agx_pnp/grab/state', state_qos)
        selection_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.selection_pub = self.create_publisher(
            String, '/agx_pnp/selected_object', selection_qos)
        self.catalog_pub = self.create_publisher(
            String, '/agx_pnp/object_catalog', selection_qos)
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
        # SelectObject 保留给 UI 集成；Pick/Place 是唯一推荐的公开动作入口。
        self.create_service(SelectObject, '/agx_pnp/select_object',
                            self.select_object, callback_group=self.callback_group)
        self.reset_observations_client = self.create_client(
            Trigger, '/agx_pnp/perception/reset_observations',
            callback_group=self.callback_group)
        self.pick_server = ActionServer(
            self, Pick, '/agx_pnp/watch/pick',
            execute_callback=self.execute_pick,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.place_server = ActionServer(
            self, Place, '/agx_pnp/watch/place',
            execute_callback=self.execute_place,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.pull_rack_server = ActionServer(
            self, PullRack, '/agx_pnp/watch/pull_rack',
            execute_callback=self.execute_pull_rack,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.action_cancel_callback,
            callback_group=self.callback_group)
        self.push_rack_server = ActionServer(
            self, PushRack, '/agx_pnp/watch/push_rack',
            execute_callback=self.execute_push_rack,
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
        self.arm_feedback_time = 0.0
        self.view_arm_feedback_time = 0.0
        self.arm_feedback_sequence = 0
        # The driver includes the physical gripper width in joint_states.  It
        # is kept separately so a completed position trajectory is not
        # mistaken for a confirmed object contact.
        self.gripper_feedback_width = None
        self.gripper_feedback_time = 0.0
        self.gripper_feedback_sequence = 0
        self.selected_object = ''
        self.locked_object = ''
        self.locked_target = None
        self.last_successful_pick = ''
        self.pick_action_object = ''
        self.stage = 'IDLE'
        self.running = False
        self.cancelled = False
        self.active_goal_handle = None
        self.active_action_goal_handle = None
        self.active_action_feedback_type = None
        self.action_last_step = 'IDLE'
        self.action_completion_event = threading.Event()
        self.action_terminal_state = 'IDLE'
        self.view_frame_times = {}
        self.view_cancel_requested = False
        for stream in ('color', 'depth'):
            self.create_subscription(
                Image, self.get_parameter(f'view_{stream}_topic').value,
                lambda msg, key=stream: self.on_view_image(key, msg),
                qos_profile_sensor_data, callback_group=self.callback_group,
            )
        self.view_server = ActionServer(
            self, MoveToView, '/agx_pnp/move_to_view',
            execute_callback=self.execute_move_to_view,
            goal_callback=self.action_goal_callback,
            cancel_callback=self.cancel_view,
            callback_group=self.callback_group,
        )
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
            positions = dict(zip(message.name, message.position))
            self.joints.update(positions)
            if all(math.isfinite(positions.get(f'joint{i}', math.nan)) for i in range(1, 7)):
                self.view_arm_feedback_time = time.monotonic()
            self.arm_feedback_time = time.monotonic()
            self.arm_feedback_sequence += 1
            try:
                index = message.name.index('gripper')
                width = float(message.position[index])
            except (ValueError, IndexError, TypeError):
                return
            if math.isfinite(width):
                self.gripper_feedback_width = width
                self.gripper_feedback_time = time.monotonic()
                self.gripper_feedback_sequence += 1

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
            name: {
                'aliases': recipe.get('aliases', []),
                'enabled': recipe['enabled'],
                'selection_enabled': recipe.get('selection_enabled', recipe['enabled']),
                'commissioning_mode': recipe.get('commissioning', {}).get('mode', ''),
            }
            for name, recipe in self.recipes.items()}, ensure_ascii=False)

    def pregrasp_only_positions(self, name):
        """Return the measured commissioning pregrasp pose, when configured."""
        recipe = self.recipes[name]
        mode = str(recipe.get('commissioning', {}).get('mode', '')).strip()
        if mode not in ('pregrasp_only', 'approach_only'):
            return None
        positions = finite_vector(
            recipe.get('poses', {}).get('pregrasp_joint_positions'), 6,
            f'{name}.pregrasp_joint_positions')
        pose_name = str(recipe.get('poses', {}).get(
            'pregrasp_name', f'{name}grab')).strip()
        if not pose_name:
            raise ValueError(f'{name}.pregrasp_name cannot be empty')
        return pose_name, positions

    def move_to_pregrasp_only(self, name, pose_name, positions):
        """Move to a measured pose only; never command the gripper or Pick."""
        try:
            self.set_state(f'{name.upper()}_MOVING_TO_{pose_name.upper()}')
            if not self.move_joints(positions, f'pnp_{name}_{pose_name}'):
                raise RuntimeError(f'failed to move to {pose_name}')
            completion_state = f'{name.upper()}_AT_{pose_name.upper()}'
        except Exception as exc:
            completion_state = (
                'CANCELLED' if self.cancelled else
                f'PREGRASP_ONLY_ERROR: {exc}')
        self.finish_motion('IDLE', completion_state, reset=True)

    def prepare_target_approach(self, name, pose_name, positions):
        """Reach rackgrab, then freeze a fresh stable target without gripper IO."""
        try:
            self.set_state(f'{name.upper()}_MOVING_TO_{pose_name.upper()}')
            if not self.move_joints(positions, f'pnp_{name}_{pose_name}'):
                raise RuntimeError(f'failed to move to {pose_name}')
            time.sleep(float(self.get_parameter('observation_settle_s').value))
            with self.data_lock:
                self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
                for obj in self.objects:
                    self.targets[obj] = None
                    self.target_times[obj] = 0.0
                    self.stable[obj] = False
            reset_result = self.wait_future(
                self.reset_observations_client.call_async(Trigger.Request()), 5.0)
            if reset_result is None or not reset_result.success:
                raise RuntimeError('failed to reset perception after rackgrab motion')
            self.set_state(f'{name.upper()}_WAITING_FOR_FRESH_TARGET')
            deadline = time.monotonic() + float(self.get_parameter('prepare_timeout_s').value)
            while rclpy.ok() and time.monotonic() < deadline:
                self.ensure_not_cancelled()
                target = self.fresh_stable_target(name)
                if target is not None and self.valid_target(target):
                    with self.motion_lock:
                        if self.selected_object != name:
                            raise RuntimeError('selection changed while acquiring target')
                        self.locked_object = name
                        self.locked_target = target
                    self.finish_motion('IDLE', f'{name.upper()}_TARGET_LOCKED_AT_{pose_name.upper()}',
                                       observation=pose_name)
                    return
            raise RuntimeError(f'no fresh stable {name} at {pose_name}; check visibility')
        except Exception as exc:
            self.finish_motion(
                'IDLE', 'CANCELLED' if self.cancelled else
                f'PREPARE_ERROR: {exc}; select again or retry')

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
            try:
                pregrasp_only = self.pregrasp_only_positions(name)
            except (TypeError, ValueError) as exc:
                response.success = False
                response.message = str(exc)
                return response
            selection_enabled = self.recipes[name].get(
                'selection_enabled', self.recipes[name]['enabled'])
            if (not self.recipes[name]['enabled'] and not selection_enabled and
                    pregrasp_only is None):
                response.success = False
                response.message = (
                    f'{name} is detector-only and has no calibrated grasp/place '
                    'trajectory; selection is disabled')
                return response
            self.selected_object = name
            # A new terminal selection invalidates the previous selection's lock.
            self.locked_object = ''
            self.locked_target = None
            self.selection_pub.publish(String(data=name))
            self.set_state(f'{name.upper()}_SELECTED')
            if pregrasp_only is not None:
                pose_name, positions = pregrasp_only
                errors = self.system_errors()
                approach_only = (str(self.recipes[name].get('commissioning', {}).get(
                    'mode', '')).strip() == 'approach_only')
                if approach_only and not self.reset_observations_client.service_is_ready():
                    errors.append('perception reset service unavailable; start Step 2')
                if errors:
                    response.success = False
                    response.message = '; '.join(errors)
                    return response
                self.running = True
                self.cancelled = False
                self.stage = 'PREPARING_TARGET_APPROACH' if approach_only else 'PREGRASP_ONLY'
                worker = (self.prepare_target_approach if approach_only else
                          self.move_to_pregrasp_only)
                threading.Thread(target=worker, args=(name, pose_name, positions), daemon=True).start()
                response.success = True
                response.message = (
                    f'{name.upper()}_SELECTED; moving to {pose_name} and locking a fresh target; '
                    'Pick will only make the configured gripper-free approach'
                    if approach_only else
                    f'{name.upper()}_SELECTED; moving to {pose_name} only; '
                    'Pick and Place remain disabled')
                return response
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
        response.message = (
            f'{name.upper()}_SELECTED; moving to {profile} and locking stable target'
            if self.recipes[name]['enabled'] else
            f'{name.upper()}_SELECTED_FOR_DETECTION; moving to {profile}, '
            'locking its stable target, and continuing rack detection; '
            'Pick and Place remain disabled')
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
        PnPGrabCoordinator.cancel_active_motion(self)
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
        if not PnPGrabCoordinator.cancel_active_motion(self):
            recovery_reason = 'could not confirm the failed motion stopped; recovery was not started'
        else:
            try:
                if self.move_joints(self.watch_positions, 'pnp_failure_recovery_watch'):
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

    def begin_pick_for_object(self, object_name, goal_handle):
        """Run Pick's selection/observation phase, then start the locked grasp."""
        typed = str(object_name).strip()
        if not typed:
            return False, 'object_name is required'
        name = self.aliases.get(typed.lower(), typed.lower())
        if name in self.recipes and not self.recipes[name]['enabled']:
            return False, f'{name} Pick is disabled; no calibrated grasp recipe is available'

        request = SelectObject.Request()
        request.object_name = typed
        response = SelectObject.Response()
        response = self.select_object(request, response)
        if not response.success:
            return False, response.message

        # select_object starts the observation worker.  Its completion event is
        # also used by the action runner, so consume this phase before starting
        # the actual grasp phase with a fresh event.
        while rclpy.ok() and not self.action_completion_event.wait(timeout=0.05):
            if goal_handle.is_cancel_requested:
                self.action_cancel_callback(goal_handle)
                return False, 'pick cancelled while acquiring target'
        if goal_handle.is_cancel_requested or self.cancelled:
            return False, 'pick cancelled while acquiring target'
        with self.motion_lock:
            locked = self.locked_object
            target = self.locked_target
            state = self.action_terminal_state
        if locked != response.object_name or target is None:
            return False, self.failure_reason(state, 'target acquisition')
        self.action_completion_event.clear()
        accepted, reason = self.begin_pick()
        if accepted:
            self.pick_action_object = locked
        return accepted, reason

    def begin_pull_rack(self):
        """Start the dedicated Rack Pull action and its own fresh-target phase."""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            if 'rack' not in self.recipes:
                return False, 'rack recipe is unavailable'
            errors = self.system_errors()
            errors.extend(rack_pull_errors(self.recipes['rack']))
            if not self.reset_observations_client.service_is_ready():
                errors.append('perception reset service unavailable; start Step 2')
            for key in ('camera_extrinsics_configured', 'tcp_configured'):
                if not self.get_parameter(key).value:
                    errors.append(f'{key} is false')
            if errors:
                return False, '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.stage = 'PREPARING_RACK_PULL'
            self.current_observation = ''
            self.selected_object = 'rack'
            self.locked_object = ''
            self.locked_target = None
            self.selection_pub.publish(String(data='rack'))
            self.set_state('RACK_PULL_SELECTED')
        threading.Thread(target=self.prepare_and_pull_rack, daemon=True).start()
        return True, 'RACK_PULL_STARTED'

    def begin_push_rack(self):
        """Start the direct recorded-pose Rack Push action; no detection is used."""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            if 'rack' not in self.recipes:
                return False, 'rack recipe is unavailable'
            errors = self.rack_push_system_errors()
            errors.extend(rack_push_errors(self.recipes['rack']))
            if errors:
                return False, '; '.join(errors)
            self.running = True
            self.cancelled = False
            self.stage = 'PREPARING_RACK_PUSH'
            self.current_observation = ''
            self.selected_object = 'rack'
            self.locked_object = ''
            self.locked_target = None
            self.selection_pub.publish(String(data='rack'))
            self.set_state('RACK_PUSH_SELECTED')
        threading.Thread(target=self.run_rack_push, daemon=True).start()
        return True, 'RACK_PUSH_STARTED'

    def prepare_and_pull_rack(self):
        """Move overhead, acquire a fresh rack centre, then run the pull strategy."""
        try:
            pull = self.recipes['rack']['rack_pull']
            overhead = finite_vector(
                pull['overhead_joint_positions'], 6,
                'rack_pull.overhead_joint_positions')
            self.set_state('RACK_PULL_MOVING_TO_OVERHEAD')
            if not self.move_joints(overhead, 'pnp_rack_pull_overhead'):
                raise RuntimeError('failed to reach rack-pull overhead pose')
            # This action uses the open jaws to pull the rack; it deliberately
            # never issues a close command later in the sequence.
            self.set_state('RACK_PULL_OPENING_GRIPPER')
            if not self.command_gripper(float(pull['open_m'])):
                raise RuntimeError('failed to open gripper before rack pull')
            time.sleep(float(self.get_parameter('observation_settle_s').value))
            with self.data_lock:
                self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
                for name in self.objects:
                    self.targets[name] = None
                    self.target_times[name] = 0.0
                    self.stable[name] = False
            reset_result = self.wait_future(
                self.reset_observations_client.call_async(Trigger.Request()), 5.0)
            if reset_result is None or not reset_result.success:
                raise RuntimeError('failed to reset perception after rack-pull overhead motion')
            self.set_state('RACK_PULL_WAITING_FOR_FRESH_TARGET')
            deadline = time.monotonic() + float(self.get_parameter('prepare_timeout_s').value)
            while rclpy.ok() and time.monotonic() < deadline:
                self.ensure_not_cancelled()
                target = self.fresh_stable_target('rack')
                if target is not None and self.valid_target(target):
                    with self.motion_lock:
                        if self.selected_object != 'rack':
                            raise RuntimeError('rack pull selection changed while acquiring target')
                        self.locked_object = 'rack'
                        self.locked_target = target
                    self.set_state('RACK_PULL_TARGET_LOCKED')
                    self.run_rack_pull()
                    return
                time.sleep(0.05)
            raise RuntimeError('no fresh stable rack target at overhead pose; check visibility')
        except Exception as exc:
            self.finish_motion(
                'ERROR', 'CANCELLED' if self.cancelled else
                f'RACK_PULL_ERROR: {exc}', observation='')

    def execute_pick(self, goal_handle):
        """Action callback: run selection, observation, lock, and grasp for one object."""
        return self.execute_action(
            goal_handle, Pick, 'pick',
            lambda: self.begin_pick_for_object(goal_handle.request.object_name, goal_handle),
                                   lambda state, stage: stage in ('HOLDING', 'ALIGNED'))

    def execute_place(self, goal_handle):
        """Action callback: place the last successfully picked object."""
        return self.execute_action(
            goal_handle, Place, 'place', self.begin_place,
            lambda state, stage: state.endswith('_PLACED') and stage == 'IDLE')

    def execute_pull_rack(self, goal_handle):
        """Action callback: observe the rack and execute the calibrated pull sequence."""
        return self.execute_action(
            goal_handle, PullRack, 'pull_rack', self.begin_pull_rack,
            lambda state, stage: state == 'RACK_PULLED_HOME' and stage == 'IDLE')

    def execute_push_rack(self, goal_handle):
        """Action callback: execute the configured rack push sequence."""
        return self.execute_action(
            goal_handle, PushRack, 'push_rack', self.begin_push_rack,
            lambda state, stage: state == 'RACK_PUSHED' and stage == 'IDLE')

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
                if operation_name == 'pick':
                    with self.motion_lock:
                        self.last_successful_pick = self.pick_action_object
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

    def rack_push_system_errors(self):
        """Readiness checks for the selected recorded or detected Rack Push path."""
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
        push = self.recipes.get('rack', {}).get('rack_push', {})
        if str(push.get('mode', 'recorded')).strip() == 'detection_guided':
            if not self.cartesian_client.service_is_ready():
                errors.append('Cartesian path service unavailable')
            if not self.reset_observations_client.service_is_ready():
                errors.append('perception reset service unavailable; start Step 2')
        return errors


    def start_recipe_errors(self, name):
        """检查该物品的 recipe/标定/strategy；这些专属检查不放在通用 ready()。"""
        recipe = self.recipes[name]
        if not recipe['enabled']:
            return [f'{name} grasp recipe is disabled; start is disabled']
        commissioning_mode = str(
            recipe.get('commissioning', {}).get('mode', '')).strip()
        alignment_only = commissioning_mode == 'top_alignment_only'
        approach_only = commissioning_mode == 'approach_only'
        top_mode = commissioning_mode in ('top_alignment_only', 'top_grasp')
        if not recipe['calibrated'] and not (alignment_only or approach_only):
            return [f'{name} grasp recipe is not calibrated; start is disabled']
        handler = str(recipe['start_handler']).strip()
        if approach_only:
            if handler != 'target_approach':
                return ['approach_only commissioning requires target_approach']
            try:
                finite_vector(recipe.get('poses', {}).get('pregrasp_joint_positions'),
                              6, 'pregrasp_joint_positions')
                distance = float(recipe.get('path', {}).get('advance_distance_m'))
                if not math.isfinite(distance) or not 0.005 <= distance <= 0.20:
                    raise ValueError('advance_distance_m must be within [0.005, 0.20]')
                lift = float(recipe.get('path', {}).get('post_approach_lift_m'))
                if not math.isfinite(lift) or not 0.0 <= lift <= 0.20:
                    raise ValueError('post_approach_lift_m must be within [0.0, 0.20]')
                joint6_delta = float(recipe.get('path', {}).get('joint6_delta_rad'))
                if not math.isfinite(joint6_delta) or abs(joint6_delta) > math.pi:
                    raise ValueError('joint6_delta_rad must be within [-pi, pi]')
            except (TypeError, ValueError) as exc:
                return [f'invalid target approach recipe: {exc}']
            for key in ('camera_extrinsics_configured', 'tcp_configured'):
                if not self.get_parameter(key).value:
                    return [f'{key} is false']
            return []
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
                return False, 'no locked target; Pick must acquire a stable target first'
            mode = str(self.recipes[self.locked_object].get(
                'commissioning', {}).get('mode', '')).strip()
            if mode == 'approach_only' and self.stage == 'ALIGNED':
                return False, 'rack approach already completed; select rack again to acquire a new target'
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
        """开始 Place；只使用最后一次成功 Pick 的物品。"""
        with self.motion_lock:
            if self.running:
                return False, 'motion busy'
            # A target pose is irrelevant to a configured joint-space place
            # sequence; retain the object that the most recent Pick succeeded on.
            name = self.last_successful_pick
            if not name:
                return False, 'no successful Pick; call Pick with object_name before Place'
            try:
                self.object_place_positions(name)
            except Exception as exc:
                return False, f'place is not ready: {exc}'
            if (self.recipes[name].get('place_handler') == 'rack_left' and
                    not self.reset_observations_client.service_is_ready()):
                return False, 'perception reset service unavailable; cannot reacquire rack for Place'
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

    def run_front_diagonal_grasp(self):
        """Run the optional calibrated forward-down tabletop strategy."""
        try:
            name = self.locked_object
            recipe = self.recipes[name]
            completion_state = FrontDiagonalGrasp(
                self, self.set_state, self.get_logger().info).execute(
                    name, recipe, self.locked_target, self.watch_positions)
            self.stage = 'HOLDING'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(self.stage, completion_state)

    def object_place_positions(self, name):
        """读取并严格校验物品专用的六关节放置配置。"""
        recipe = self.recipes.get(name, {})
        poses = recipe.get('poses', {}) if isinstance(recipe, dict) else {}
        place_handler = str(recipe.get('place_handler', '')).strip()
        if place_handler == 'rack_left':
            positions = poses.get('rack_place_observe_joint_positions', [])
        elif poses.get('place_at_pregrasp', False):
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
            recipe = self.recipes[name]
            place_config = recipe.get('poses', {})
            place_handler = str(recipe.get('place_handler', '')).strip()
            if place_handler not in ('', 'rack_left', 'fixed_release'):
                raise RuntimeError(f'unsupported {name} place handler {place_handler!r}')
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
            # 放置动作按 recipe 严格串行，而不是把多个关节变化塞进同一条轨迹：
            # 1) 先到经过标定的 place pose；2) 可选地旋转 J1；3) 可选地将 J5 归零；
            # 4) 以当前 TCP 朝世界坐标 -Z 垂直下移；5) 最后才松开夹爪。
            # 这样每一步都能独立失败、上报状态并停止后续高风险动作。
            place_ok = self.move_joints(place_positions, f'pnp_{name}_place')
            if not place_ok:
                raise RuntimeError(f'failed to move {name} to place pose')
            if place_handler == 'rack_left':
                self.move_to_detected_rack_left_place(name)
            place_gripper_m = place_config.get('place_gripper_m')
            if place_gripper_m is not None:
                place_gripper_m = float(place_gripper_m)
                if not math.isfinite(place_gripper_m) or not 0.0 <= place_gripper_m <= 0.12:
                    raise RuntimeError(
                        f'{name} place gripper width must be within [0, 0.12]')
                self.set_state(f'PLACING_{name.upper()}_SETTING_GRIPPER')
                if not self.command_gripper(place_gripper_m):
                    raise RuntimeError(
                        f'failed to set {name} gripper width at place pose')
            release_positions = list(place_positions)
            joint1_position = place_config.get('joint1_position_before_release_rad')
            if joint1_position is not None:
                joint1_position = float(joint1_position)
                if not math.isfinite(joint1_position):
                    raise RuntimeError(
                        f'{name} joint1 position before release must be finite')
                self.set_state(f'PLACING_{name.upper()}_SETTING_JOINT1')
                # 从 place pose 派生目标：J1 是唯一不同的目标值，J2--J6 的目标值保持
                # 记录的 place 值。（若硬件要求路径中也锁死其余关节，应改用受约束的
                # move_selected_joints 原语，而不是普通的 MoveIt joint-space 规划。）
                release_positions[0] = joint1_position
                if not self.move_joints(
                        release_positions,
                        f'pnp_{name}_place_joint1_before_release'):
                    raise RuntimeError(
                        f'failed to set {name} joint1 before release at place pose')
            if place_config.get('joint5_zero_before_release', False):
                self.set_state(f'PLACING_{name.upper()}_SETTING_JOINT5_ZERO')
                # 以 J1 已完成后的姿势为基准，不能重新从 place_positions 构造，
                # 否则会在 J5 归零时意外把 J1 恢复回记录的 place 角度。
                joint5_zero_positions = list(release_positions)
                joint5_zero_positions[4] = 0.0
                if not self.move_joints(
                        joint5_zero_positions,
                        f'pnp_{name}_place_joint5_zero'):
                    raise RuntimeError(f'failed to set {name} joint5 to zero at place pose')
                release_positions = joint5_zero_positions
            descent_m = float(place_config.get('place_descent_m', 0.0))
            if descent_m:
                # 这里的“向下”固定是 planning frame 的 -Z，不是 TCP 自身的 -Z；
                # 因而即使工具在 J1/J5 调整后带有姿态，也仍然是桌面法线方向的垂直下放。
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
                                       'pnp_place_home')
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
    node = PnPGrabCoordinator()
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
