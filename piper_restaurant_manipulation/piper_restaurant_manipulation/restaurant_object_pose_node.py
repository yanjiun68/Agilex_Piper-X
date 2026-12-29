#!/usr/bin/env python3
"""Step2 感知节点：把 YOLO 检测、深度与 TF 转成稳定的 base-frame 物体目标。

输入为眼在手 RealSense 的 RGB、对齐深度、CameraInfo 和 ``arm_base_link`` TF；输出为
每类物品的三维 ``target_pose``、稳定标志、红点像素误差及调试图。它只负责“看见并定位”，
不控制机械臂；Step3 Coordinator 决定何时使用这些目标执行抓取。
"""
from collections import deque

from piper_restaurant_manipulation.configuration import config_path, load_recipes, perception_classes

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from ultralytics import YOLO


class RestaurantObjectPoseNode(Node):
    """检测 recipe 开启感知的类别，并只将稳定后的中心点发布给抓取层。"""

    def __init__(self):
        super().__init__('agx_restaurant_object_pose_node')
        defaults = {
            # 两个模型的类别并集必须覆盖所有 perception_enabled recipe。
            'model_path': '',
            'food_model_path': '',
            'grasp_recipes_path': '', 'rgb_depth_max_skew_s': 0.10,
            'confidence': 0.20, 'min_bbox_area_ratio': 0.001,
            'max_bbox_area_ratio': 0.50, 'detection_rate_hz': 10.0,
            'inference_size': 640,
            'color_topic': '/arm_camera/arm_camera/color/image_raw',
            'depth_topic': '/arm_camera/arm_camera/aligned_depth_to_color/image_raw',
            'camera_info_topic': '/arm_camera/arm_camera/color/camera_info',
            'base_frame': 'arm_base_link',
            'target_frame_prefix': 'agx_restaurant_object_',
            'depth_window_px': 10,
            'depth_min_valid_pixels': 20,
            'bbox_depth_inner_ratio': 0.50,
            'bbox_depth_min_valid_pixels': 30,
            'box_thickness': 4,
            'label_font_scale': 0.75, 'label_thickness': 2,
            'min_depth_m': 0.10, 'max_depth_m': 1.20,
            'stable_samples': 8, 'stable_position_tolerance_m': 0.04,
            'detection_timeout_frames': 10, 'publish_debug_image': True,
            'workspace_min': [-1.20, -1.20, -0.50],
            'workspace_max': [1.20, 1.20, 1.50],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        # 载入一个或两个 YOLO checkpoint；dict.fromkeys 用来避免同一路径重复推理。
        model_path = self.get_parameter('model_path').value
        if not model_path:
            raise RuntimeError('model_path is empty; use the workspace-local object model')
        model_paths = list(dict.fromkeys(path for path in (
            model_path, self.get_parameter('food_model_path').value) if path))
        self.models = [YOLO(path) for path in model_paths]
        for path, model in zip(model_paths, self.models):
            self.get_logger().info(f'Loaded model {path}: {list(model.names.values())}')
        # 感知类别来自 recipe，而不是硬编码模型类别。
        recipes = load_recipes(config_path('restaurant_grasp_recipes.yaml',
                                           self.get_parameter('grasp_recipes_path').value))
        self.targets = perception_classes(recipes)
        self.perception_sources = {name: recipe.get('perception_object', name)
                                   for name, recipe in recipes.items()}
        # PREPARE reset 后只接受 reset 时刻之后采集的 RGB/depth，防止机械臂移动前的
        # 旧检测结果被误当作新观察结果。
        self.minimum_frame_stamp_ns = 0
        self.reset_observations_service = self.create_service(
            Trigger, '/agx_restaurant/perception/reset_observations',
            self.reset_observations)
        model_names = {str(name).strip().lower()
                       for model in self.models for name in model.names.values()}
        missing = sorted(set(self.targets) - model_names)
        if missing:
            raise RuntimeError(f'models do not contain configured classes: {missing}; '
                               f'available={sorted(model_names)}')
        self.get_logger().info(f'Perception targets: {self.targets}')

        # 保存最近的相机数据；定时器限制推理频率，避免每一帧 callback 都执行 YOLO。
        self.bridge = CvBridge()
        self.info = None
        self.depth = None
        self.latest_color = None
        self.last_color_stamp = None
        sample_count = int(self.get_parameter('stable_samples').value)
        self.histories = {name: deque(maxlen=sample_count) for name in self.targets}
        self.misses = {name: 0 for name in self.targets}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        # selected_object 使用 durable QoS，因此感知节点稍后启动也能立即知道当前选择。
        selection_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.selected_object = ''
        self.status_pub = self.create_publisher(
            String, '/agx_restaurant/perception_status', 10)
        self.debug_pub = self.create_publisher(
            Image, '/agx_restaurant/debug_image', 2)
        # 每个类别都以 YOLO 框中心作为深度采样点，并发布它相对图像中心的偏移，
        # 供保留的 fruit 视觉对齐策略使用。
        self.red_point_error_pubs = {
            name: self.create_publisher(
                Vector3Stamped, f'/agx_restaurant/objects/{name}/red_point_error_px', 10)
            for name in self.targets}
        self.pose_pubs = {
            name: self.create_publisher(
                PoseStamped, f'/agx_restaurant/objects/{name}/target_pose', 10)
            for name in self.targets}
        self.stable_pubs = {
            name: self.create_publisher(
                Bool, f'/agx_restaurant/objects/{name}/stable', 10)
            for name in self.targets}
        self.create_subscription(CameraInfo,
                                 self.get_parameter('camera_info_topic').value,
                                 self.on_info, 10)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 self.on_depth, 10)
        self.create_subscription(Image, self.get_parameter('color_topic').value,
                                 self.on_color_input, 1)
        self.create_subscription(String, '/agx_restaurant/selected_object',
                                 self.on_selected_object, selection_qos)
        rate = max(float(self.get_parameter('detection_rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self.process_latest_color)

    def on_info(self, message):
        """缓存相机内参，供像素加深度反投影到相机坐标使用。"""
        self.info = message

    def on_depth(self, message):
        """缓存最新对齐深度图；RGB 定时处理时与它进行时间一致性检查。"""
        self.depth = message

    def on_color_input(self, message):
        """缓存最新 RGB；实际推理由 process_latest_color 按配置频率触发。"""
        self.latest_color = message

    def on_selected_object(self, message):
        """根据选中的 recipe 映射 detector 类，抓取期间可少跑无关模型。"""
        selected = self.perception_sources.get(message.data.strip().lower(), '')
        self.selected_object = selected if selected in self.targets else ''

    @staticmethod
    def stamp_ns(header):
        """将 ROS Header 时间戳转换为纳秒，便于 RGB/depth 与 reset 时间比较。"""
        return header.stamp.sec * 1000000000 + header.stamp.nanosec

    def reset_observations(self, _request, response):
        """清稳定历史并拒绝 reset 前的相机帧；这是内部 service，不是 action。"""
        self.minimum_frame_stamp_ns = self.get_clock().now().nanoseconds
        self.clear_histories()
        self.latest_color = None
        self.depth = None
        for publisher in self.stable_pubs.values():
            publisher.publish(Bool(data=False))
        response.success = True
        response.message = 'Stability history reset; waiting for new RGB/depth frames'
        return response

    def process_latest_color(self):
        """只处理每一张新 RGB 一次；由定时器提供固定最大推理频率。"""
        message = self.latest_color
        if message is None:
            return
        stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
        if stamp == self.last_color_stamp:
            return
        self.last_color_stamp = stamp
        self.on_color(message)

    def on_color(self, color_message):
        """执行完整一帧流程：时间检查、YOLO、深度、TF、稳定性与 topic 发布。"""
        if self.info is None or self.depth is None:
            return
        color_ns, depth_ns = self.stamp_ns(color_message.header), self.stamp_ns(self.depth.header)
        if (min(color_ns, depth_ns) <= self.minimum_frame_stamp_ns or
                abs(color_ns - depth_ns) / 1e9 > float(
                    self.get_parameter('rgb_depth_max_skew_s').value)):
            self.clear_histories()
            for publisher in self.stable_pubs.values():
                publisher.publish(Bool(data=False))
            return
        try:
            image = self.bridge.imgmsg_to_cv2(color_message, 'bgr8')
            depth = self.bridge.imgmsg_to_cv2(self.depth, 'passthrough')
        except Exception as exc:
            self.get_logger().warn(f'camera conversion failed: {exc}')
            return
        if depth.shape[:2] != image.shape[:2]:
            self.clear_histories()
            self.publish_frame(image, color_message.header,
                               'WAITING_FOR_ALIGNED_DEPTH')
            return
        depth_scale = 0.001 if self.depth.encoding == '16UC1' else 1.0
        detections = self.detect_objects(image)
        aim_points = self.detection_aim_points(detections)
        self.publish_red_point_errors(
            color_message.header, image.shape[:2], aim_points)
        try:
            transform = self.tf_buffer.lookup_transform(
                self.get_parameter('base_frame').value,
                color_message.header.frame_id, rclpy.time.Time())
        except TransformException as exc:
            self.draw_raw_detections(image, detections, {}, aim_points)
            self.publish_frame(image, color_message.header,
                               'WAITING_FOR_CAMERA_TO_BASE_TF')
            self.get_logger().warn(str(exc), throttle_duration_sec=2.0)
            return

        stable_by_class = {}
        for name in self.targets:
            detection = detections.get(name)
            if detection is None:
                stable_by_class[name] = self.on_miss(name)
                continue
            stable, _base, _range_m = self.process_detection(
                name, detection, aim_points[name], depth, depth_scale, transform,
                color_message.header)
            stable_by_class[name] = stable
        self.draw_raw_detections(image, detections, stable_by_class, aim_points)
        stable_names = [name for name, stable in stable_by_class.items() if stable]
        status = ('OBJECTS_STABLE: ' + ','.join(stable_names)
                  if stable_names else 'STABILIZING_OBJECTS')
        self.publish_frame(image, color_message.header, status, stable_by_class)

    def detect_objects(self, image):
        """对当前 RGB 运行适用模型，每个类别仅保留置信度最高的一个框。"""
        detections = {}
        # 已选中物品只需运行包含该类别的 checkpoint；抓取过程中可少跑无关模型，
        # 未选物时则保留完整多物体检测。
        models = self.models
        if self.selected_object:
            selected_models = [model for model in self.models if self.selected_object in {
                str(name).strip().lower() for name in model.names.values()}]
            if selected_models:
                models = selected_models
        for model in models:
            result = model.predict(
                image, conf=float(self.get_parameter('confidence').value),
                imgsz=int(self.get_parameter('inference_size').value), verbose=False)[0]
            candidates = self.best_detections(result.boxes, image.shape[:2], model.names)
            for name, detection in candidates.items():
                if name not in detections or detection[0] > detections[name][0]:
                    detections[name] = detection
        return detections

    def best_detections(self, boxes, image_shape, names):
        """过滤框面积异常的结果，并为本 checkpoint 的每类保留最高置信度框。"""
        height, width = image_shape
        detections = {}
        for box in boxes:
            class_id = int(box.cls[0])
            # class ID 只在各 checkpoint 内部有效，不能假设等同 workspace data.yaml。
            name = str(names[class_id]).strip().lower()
            if name not in self.targets:
                continue
            coords = box.xyxy[0].cpu().numpy().astype(float)
            box_width = max(0.0, coords[2] - coords[0])
            box_height = max(0.0, coords[3] - coords[1])
            area_ratio = box_width * box_height / float(width * height)
            if not (float(self.get_parameter('min_bbox_area_ratio').value) <= area_ratio <=
                    float(self.get_parameter('max_bbox_area_ratio').value)):
                continue
            score = float(box.conf[0])
            if name not in detections or score > detections[name][0]:
                detections[name] = (score, coords)
        return detections

    def detection_aim_points(self, detections):
        """返回每个 YOLO 框中心像素，作为深度采样和红点对齐的目标点。"""
        return {
            name: (int((coords[0] + coords[2]) / 2.0),
                   int((coords[1] + coords[3]) / 2.0))
            for name, (_score, coords) in detections.items()
        }

    def publish_red_point_errors(self, header, image_shape, aim_points):
        """发布每个框中心相对图像中心的像素偏差。"""
        height, width = image_shape
        for name, publisher in self.red_point_error_pubs.items():
            point = aim_points.get(name)
            if point is None:
                continue
            error = Vector3Stamped()
            error.header = header
            error.vector.x = float(point[0] - (width - 1) / 2.0)
            error.vector.y = float(point[1] - (height - 1) / 2.0)
            error.vector.z = 0.0
            publisher.publish(error)

    def detection_depth_m(self, name, detection, aim_point, depth, depth_scale):
        """取得目标像素的稳健深度；中心有深度洞时退回到物体框内部中位数。"""
        _score, coords = detection
        u, v = aim_point
        u = max(0, min(u, depth.shape[1] - 1))
        v = max(0, min(v, depth.shape[0] - 1))
        min_depth = float(self.get_parameter('min_depth_m').value)
        max_depth = float(self.get_parameter('max_depth_m').value)

        def valid_depths(patch):
            """筛选有限、非零且落在配置深度范围内的像素。"""
            values = patch[np.isfinite(patch) & (patch > 0)].astype(float) * depth_scale
            return values[(values >= min_depth) & (values <= max_depth)]

        radius = int(self.get_parameter('depth_window_px').value)
        patch = depth[max(0, v - radius):v + radius + 1,
                      max(0, u - radius):u + radius + 1]
        valid = valid_depths(patch)
        if valid.size >= int(self.get_parameter('depth_min_valid_pixels').value):
            return float(np.median(valid))

        # 若中心有深度洞，只采样框内部，避免把周围桌面混入物体深度估计。
        ratio = float(self.get_parameter('bbox_depth_inner_ratio').value)
        ratio = max(0.05, min(ratio, 1.0))
        x1, y1, x2, y2 = map(float, coords)
        centre_x, centre_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_width = max(0.5, (x2 - x1) * ratio / 2.0)
        half_height = max(0.5, (y2 - y1) * ratio / 2.0)
        left = max(0, int(np.ceil(centre_x - half_width)))
        right = min(depth.shape[1], int(np.floor(centre_x + half_width)) + 1)
        top = max(0, int(np.ceil(centre_y - half_height)))
        bottom = min(depth.shape[0], int(np.floor(centre_y + half_height)) + 1)
        inner = valid_depths(depth[top:bottom, left:right])
        if inner.size < int(self.get_parameter('bbox_depth_min_valid_pixels').value):
            return None
        return float(np.median(inner))

    def process_detection(self, name, detection, aim_point, depth, depth_scale, transform, header):
        """把单个检测框转换成 base pose，更新稳定窗口并在稳定后发布。"""
        u, v = aim_point
        u = max(0, min(u, depth.shape[1] - 1))
        v = max(0, min(v, depth.shape[0] - 1))
        z = self.detection_depth_m(name, detection, (u, v), depth, depth_scale)
        if z is None:
            return self.on_miss(name), None, None
        k = self.info.k
        camera = PoseStamped()
        camera.header = header
        camera.pose.position.x = (u - k[2]) * z / k[0]
        camera.pose.position.y = (v - k[5]) * z / k[4]
        camera.pose.position.z = z
        camera.pose.orientation.w = 1.0
        base = do_transform_pose_stamped(camera, transform)
        if not self.in_workspace(base):
            return self.on_miss(name), None, None
        self.misses[name] = 0
        history = self.histories[name]
        history.append(np.array([base.pose.position.x, base.pose.position.y,
                                 base.pose.position.z]))
        stable = len(history) == history.maxlen
        if stable:
            points = np.stack(history)
            stable = float(np.max(np.linalg.norm(
                points - points.mean(0), axis=1))) <= float(
                    self.get_parameter('stable_position_tolerance_m').value)
        if stable:
            mean = np.stack(history).mean(0)
            base.pose.position.x, base.pose.position.y, base.pose.position.z = map(float, mean)
            # 保留图像采集时间；PREPARE 会拒绝移动前取得的旧观察结果。
            self.pose_pubs[name].publish(base)
            tracked = TransformStamped()
            tracked.header = base.header
            tracked.child_frame_id = self.get_parameter('target_frame_prefix').value + name
            tracked.transform.translation.x = base.pose.position.x
            tracked.transform.translation.y = base.pose.position.y
            tracked.transform.translation.z = base.pose.position.z
            tracked.transform.rotation = base.pose.orientation
            self.tf_pub.sendTransform(tracked)
        return stable, base, float(np.linalg.norm(
            [camera.pose.position.x, camera.pose.position.y,
             camera.pose.position.z]))

    def on_miss(self, name):
        """短暂 YOLO/深度丢失时暂保已有稳定目标，超时后才清除。"""
        self.misses[name] += 1
        timeout = int(self.get_parameter('detection_timeout_frames').value)
        if self.misses[name] >= timeout:
            self.histories[name].clear()
            return False
        history = self.histories[name]
        return len(history) == history.maxlen

    def clear_histories(self):
        """清除所有类别的稳定窗口和丢失帧计数。"""
        for name in self.targets:
            self.histories[name].clear()
            self.misses[name] = 0

    def draw_raw_detections(self, image, detections, stable_by_class, aim_points):
        """在调试图上绘制检测框、稳定进度与用于深度采样的红点。"""
        acquiring_colors = {
            'milk': (255, 255, 0),    # 青色
            'cereal': (0, 140, 255), # 橙色
            'cup': (255, 0, 0),      # 蓝色
            'tray': (0, 255, 255),   # 黄色
        }
        thickness = int(self.get_parameter('box_thickness').value)
        visible = detections
        if self.selected_object:
            visible = ({self.selected_object: detections[self.selected_object]}
                       if self.selected_object in detections else {})
        for name, (score, coords) in visible.items():
            stable = stable_by_class.get(name, False)
            color = (0, 255, 0) if stable else acquiring_colors.get(name, (0, 200, 255))
            progress = f'{len(self.histories[name])}/{self.histories[name].maxlen}'
            state = 'STABLE' if stable else f'ACQUIRING {progress}'
            cv2.rectangle(image, tuple(coords[:2].astype(int)),
                          tuple(coords[2:].astype(int)), color, thickness)
            cv2.putText(image, f'{name} {score:.2f} {state}',
                        (int(coords[0]), max(30, int(coords[1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        float(self.get_parameter('label_font_scale').value),
                        color, int(self.get_parameter('label_thickness').value))
            point = aim_points.get(name)
            if point is not None:
                cv2.circle(image, point, max(5, thickness + 2), (0, 0, 255), -1)

    def in_workspace(self, pose):
        """检查目标 base pose 是否落在 restaurant_pick.yaml 允许工作区内。"""
        low = self.get_parameter('workspace_min').value
        high = self.get_parameter('workspace_max').value
        xyz = [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z]
        return (len(low) == 3 and len(high) == 3 and
                all(float(low[i]) <= xyz[i] <= float(high[i]) for i in range(3)))

    def publish_frame(self, image, header, status, stable_by_class=None):
        """发布全部 stable 标志、整体感知状态及可选 OpenCV 调试图。"""
        stable_by_class = stable_by_class or {}
        for name, publisher in self.stable_pubs.items():
            publisher.publish(Bool(data=stable_by_class.get(name, False)))
        self.status_pub.publish(String(data=status))
        if self.get_parameter('publish_debug_image').value:
            debug = self.bridge.cv2_to_imgmsg(image, 'bgr8')
            debug.header = header
            self.debug_pub.publish(debug)


def main(args=None):
    """初始化感知 node 并持续处理相机 subscription 与推理定时器。"""
    rclpy.init(args=args)
    node = RestaurantObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
