#!/usr/bin/env python3
"""YOLO-based towel detector that projects aligned depth into base_link and gates stability."""
from collections import deque
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from ultralytics import YOLO


class ObjectPoseNode(Node):
    """Detect one target, recover its aligned depth, transform it, and require stability."""
    def __init__(self):
        super().__init__('towel_pose_node')
        defaults = {
            'model_path': '', 'target_classes': ['towel'], 'confidence': 0.25,
            'border_margin_ratio': -0.01, 'min_bbox_area_ratio': 0.01,
            'detection_rate_hz': 10.0,
            'inference_size': 320,
            'color_topic': '/camera/camera/color/image_raw',
            'depth_topic': '/camera/camera/aligned_depth_to_color/image_raw',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'base_frame': 'base_link', 'target_frame': 'agx_wipe_table_tracked_towel',
            'depth_window_px': 10, 'grasp_point_y_ratio': 0.0, 'box_thickness': 4,
            'label_font_scale': 0.9, 'label_thickness': 2, 'lock_duration_s': 3.0,
            'min_depth_m': 0.10, 'max_depth_m': 1.20,
            'stable_samples': 8, 'stable_position_tolerance_m': 0.04,
            'detection_timeout_s': 0.7, 'publish_debug_image': True,
            'workspace_min': [-1.20, -1.20, -0.50],
            'workspace_max': [1.20, 1.20, 1.50],
        }
        for key, value in defaults.items(): self.declare_parameter(key, value)
        model_path = self.get_parameter('model_path').value
        if not model_path:
            raise RuntimeError('model_path is empty; pass the towel.pt path')
        self.model = YOLO(model_path)
        self.targets = {x.lower() for x in self.get_parameter('target_classes').value}
        available = {str(v).lower() for v in self.model.names.values()}
        if not self.targets.intersection(available):
            raise RuntimeError(f'target_classes={self.targets} not in model classes={available}')

        self.bridge, self.info, self.depth = CvBridge(), None, None
        self.latest_color, self.last_color_stamp = None, None
        self.last_valid_detection = None
        self.camera_history = deque()
        self.target_locked = False
        self.locked_camera_point = None
        self.history = deque(maxlen=int(self.get_parameter('stable_samples').value))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, '/agx_wipe_table/towel_pose', 10)
        self.stable_pub = self.create_publisher(Bool, '/agx_wipe_table/towel_stable', 10)
        self.locked_pub = self.create_publisher(Bool, '/agx_wipe_table/towel_locked', 10)
        self.status_pub = self.create_publisher(String, '/agx_wipe_table/perception_status', 10)
        self.debug_pub = self.create_publisher(Image, '/agx_wipe_table/debug_image', 2)
        self.create_subscription(CameraInfo, self.get_parameter('camera_info_topic').value,
                                 self.on_info, 10)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 self.on_depth, 10)
        self.create_subscription(Image, self.get_parameter('color_topic').value,
                                 self.on_color_input, 1)
        rate = max(float(self.get_parameter('detection_rate_hz').value), 0.1)
        self.create_timer(1.0 / rate, self.process_latest_color)

    def on_info(self, msg): self.info = msg
    def on_depth(self, msg): self.depth = msg
    def on_color_input(self, msg): self.latest_color = msg

    def process_latest_color(self):
        """Throttle inference to the latest unseen color frame on the detection timer."""
        msg = self.latest_color
        if msg is None:
            return
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self.last_color_stamp:
            return
        self.last_color_stamp = stamp
        self.on_color(msg)

    def publish_state(self, stable, text):
        """Publish stability flag and human-readable perception status."""
        self.stable_pub.publish(Bool(data=stable)); self.status_pub.publish(String(data=text))

    def reset_camera_lock(self):
        """Clear camera-frame lock history and broadcast unlocked state."""
        self.camera_history.clear()
        self.target_locked = False
        self.locked_camera_point = None
        self.locked_pub.publish(Bool(data=False))

    def publish_debug(self, image, header):
        """Publish the annotated BGR debug image when enabled."""
        if self.get_parameter('publish_debug_image').value:
            debug = self.bridge.cv2_to_imgmsg(image, 'bgr8')
            debug.header = header
            self.debug_pub.publish(debug)

    def on_color(self, msg):
        """Run detection, aligned-depth back-projection, lock gating, TF lookup, and publication."""
        if self.info is None or self.depth is None:
            self.publish_state(False, 'WAIT_CAMERA_INFO_OR_DEPTH'); return
        # Reject color/depth pairs skewed by more than 150 ms.
        age = abs((rclpy.time.Time.from_msg(msg.header.stamp) -
                   rclpy.time.Time.from_msg(self.depth.header.stamp)).nanoseconds) / 1e9
        if age > 0.15:
            self.publish_state(False, 'COLOR_DEPTH_NOT_SYNCHRONIZED'); return
        image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        depth = self.bridge.imgmsg_to_cv2(self.depth, 'passthrough')
        result = self.model.predict(
            image,
            conf=float(self.get_parameter('confidence').value),
            imgsz=int(self.get_parameter('inference_size').value),
            verbose=False,
        )[0]
        candidates = []
        raw_predictions = []
        for box in result.boxes:
            name = str(self.model.names[int(box.cls[0])]).lower()
            score = float(box.conf[0])
            coords = box.xyxy[0].cpu().numpy()
            raw_predictions.append((score, coords, name))
            if name in self.targets:
                height, width = image.shape[:2]
                margin = float(self.get_parameter('border_margin_ratio').value)
                area_ratio = ((coords[2] - coords[0]) * (coords[3] - coords[1])) / (width * height)
                touches_border = (
                    coords[0] <= margin * width or coords[1] <= margin * height or
                    coords[2] >= (1.0 - margin) * width or
                    coords[3] >= (1.0 - margin) * height
                )
                if not touches_border and area_ratio >= float(
                        self.get_parameter('min_bbox_area_ratio').value):
                    candidates.append((score, coords, name))
        # Hold the last valid detection briefly to survive transient dropouts.
        if not candidates and self.last_valid_detection is not None:
            held_score, held_box, held_name, held_time = self.last_valid_detection
            if (self.get_clock().now().nanoseconds - held_time) / 1e9 <= float(
                    self.get_parameter('detection_timeout_s').value):
                candidates.append((held_score, held_box, held_name))
        if not candidates:
            self.history.clear()
            self.reset_camera_lock()
            for raw_score, raw_box, raw_name in raw_predictions:
                cv2.rectangle(image, tuple(raw_box[:2].astype(int)),
                              tuple(raw_box[2:].astype(int)), (0, 165, 255), 2)
                cv2.putText(image, f'RAW {raw_name} {raw_score:.3f}',
                            (int(raw_box[0]), max(30, int(raw_box[1]) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
            diagnostic = ('WAIT_TOWEL: NO_RAW_DETECTIONS' if not raw_predictions else
                          'WAIT_TOWEL: RAW=' + ','.join(
                              f'{name}:{score:.3f}' for score, _, name in raw_predictions[:5]))
            cv2.putText(image, diagnostic, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 200, 255), 2)
            self.publish_debug(image, msg.header)
            self.publish_state(False, diagnostic)
            return
        # uint16 RealSense aligned depth is in millimetres; float encodings are assumed metres.
        radius = int(self.get_parameter('depth_window_px').value)
        scale = 0.001 if depth.dtype == np.uint16 else 1.0
        min_depth = float(self.get_parameter('min_depth_m').value)
        max_depth = float(self.get_parameter('max_depth_m').value)
        depth_candidates = []
        for candidate_score, candidate_box, candidate_name in candidates:
            candidate_u = int((candidate_box[0] + candidate_box[2]) / 2)
            box_height = float(candidate_box[3] - candidate_box[1])
            candidate_v = int(
                (candidate_box[1] + candidate_box[3]) / 2 -
                float(self.get_parameter('grasp_point_y_ratio').value) * box_height
            )
            candidate_u = max(0, min(candidate_u, depth.shape[1] - 1))
            candidate_v = max(0, min(candidate_v, depth.shape[0] - 1))
            patch = depth[
                max(0, candidate_v-radius):candidate_v+radius+1,
                max(0, candidate_u-radius):candidate_u+radius+1
            ]
            valid = patch[np.isfinite(patch) & (patch > 0)].astype(float) * scale
            if valid.size:
                candidate_z = float(np.median(valid))
                if min_depth <= candidate_z <= max_depth:
                    depth_candidates.append((
                        candidate_score, candidate_box, candidate_name,
                        candidate_u, candidate_v, candidate_z
                    ))
        if not depth_candidates:
            self.history.clear()
            self.reset_camera_lock()
            score, xyxy, name = max(candidates, key=lambda x: x[0])
            cv2.rectangle(image, tuple(xyxy[:2].astype(int)),
                          tuple(xyxy[2:].astype(int)), (0, 0, 255),
                          int(self.get_parameter('box_thickness').value))
            cv2.putText(image, f'{name} {score:.2f} NO_VALID_DEPTH',
                        (int(xyxy[0]), max(30, int(xyxy[1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        float(self.get_parameter('label_font_scale').value),
                        (0, 0, 255),
                        int(self.get_parameter('label_thickness').value))
            self.publish_debug(image, msg.header)
            self.publish_state(False, 'NO_VALID_DEPTH_CANDIDATE')
            return
        max_candidate = max(depth_candidates, key=lambda x: x[0])
        score, xyxy, name, u, v, z = max_candidate
        self.last_valid_detection = (
            score, xyxy.copy(), name, self.get_clock().now().nanoseconds)
        thickness = int(self.get_parameter('box_thickness').value)
        # Back-project the median patch depth using pinhole intrinsics (fx=k[0], cx=k[2], fy=k[4], cy=k[5]).
        k = self.info.k
        cam = PoseStamped(); cam.header = msg.header
        cam.pose.position.x = (u - k[2]) * z / k[0]
        cam.pose.position.y = (v - k[5]) * z / k[4]
        cam.pose.position.z = z; cam.pose.orientation.w = 1.0
        # Accumulate camera-frame samples until lock_duration_s passes within position tolerance.
        now_s = self.get_clock().now().nanoseconds / 1e9
        lock_duration = float(self.get_parameter('lock_duration_s').value)
        camera_point = np.array([
            cam.pose.position.x, cam.pose.position.y, cam.pose.position.z])
        self.camera_history.append((now_s, camera_point))
        while (self.camera_history and
               self.camera_history[0][0] < now_s - lock_duration - 0.5):
            self.camera_history.popleft()
        elapsed = (self.camera_history[-1][0] - self.camera_history[0][0]
                   if len(self.camera_history) > 1 else 0.0)
        points = np.stack([entry[1] for entry in self.camera_history])
        spread = float(np.max(np.linalg.norm(points - points.mean(0), axis=1)))
        lock_now = (
            elapsed >= lock_duration and
            spread <= float(self.get_parameter('stable_position_tolerance_m').value)
        )
        if lock_now and not self.target_locked:
            self.target_locked = True
            self.locked_camera_point = points.mean(0)
        selection_complete = elapsed >= lock_duration
        self.locked_pub.publish(Bool(data=self.target_locked))
        if self.target_locked:
            locked_point = self.locked_camera_point
            cam.pose.position.x, cam.pose.position.y, cam.pose.position.z = map(
                float, locked_point)
        lock_text = (f'LOCKED {lock_duration:.1f}s' if self.target_locked
                     else f'STAB {min(elapsed, lock_duration):.1f}/{lock_duration:.1f}s')
        try:
            tf = self.tf_buffer.lookup_transform(self.get_parameter('base_frame').value,
                                                 cam.header.frame_id, rclpy.time.Time())
            base = do_transform_pose_stamped(cam, tf)
        except TransformException as exc:
            self.history.clear()
            self.publish_debug(image, msg.header)
            self.publish_state(
                False,
                'TARGET_LOCKED_WAIT_CAMERA_TO_BASE_TF'
                if self.target_locked else 'STABILIZE_OBJECT')
            self.get_logger().warn(str(exc), throttle_duration_sec=2.0); return
        p = base.pose.position
        low = [float(value) for value in self.get_parameter('workspace_min').value]
        high = [float(value) for value in self.get_parameter('workspace_max').value]
        reachable = (
            len(low) == 3 and len(high) == 3 and
            low[0] <= p.x <= high[0] and
            low[1] <= p.y <= high[1] and
            low[2] <= p.z <= high[2]
        )
        if not reachable:
            self.history.clear()
            self.reset_camera_lock()
            cv2.rectangle(image, tuple(xyxy[:2].astype(int)),
                          tuple(xyxy[2:].astype(int)), (0, 0, 255), thickness)
            cv2.putText(
                image,
                f'{name} {score:.2f} OUT OF REACH '
                f'base=({p.x:.3f},{p.y:.3f},{p.z:.3f})',
                (int(xyxy[0]), max(35, int(xyxy[1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                float(self.get_parameter('label_font_scale').value),
                (0, 0, 255),
                int(self.get_parameter('label_thickness').value))
            self.publish_state(False, 'TARGET_OUT_OF_REACH')
            self.publish_debug(image, msg.header)
            return

        # Display every valid towel candidate. During the three-second selection
        # period all boxes are yellow. Once locked, only the highest-confidence
        # candidate is green and every lower-confidence candidate is red.
        for candidate in depth_candidates:
            candidate_score, candidate_box, candidate_name, candidate_u, candidate_v, candidate_z = candidate
            selected = candidate is max_candidate
            if not selection_complete:
                color = (0, 200, 255)  # yellow
                role = lock_text
            elif selected:
                color = (0, 255, 0)  # green
                role = 'SELECTED' if self.target_locked else 'SELECTED_WAIT_TF'
            else:
                color = (0, 0, 255)  # red
                role = 'LOWER_CONF'
            cv2.rectangle(image, tuple(candidate_box[:2].astype(int)),
                          tuple(candidate_box[2:].astype(int)), color, thickness)
            cv2.putText(
                image,
                f'{candidate_name} {candidate_score:.2f} '
                f'z={candidate_z:.3f}m {role}',
                (int(candidate_box[0]), max(35, int(candidate_box[1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                float(self.get_parameter('label_font_scale').value), color,
                int(self.get_parameter('label_thickness').value))
            if selected:
                cv2.circle(image, (candidate_u, candidate_v),
                           max(4, thickness + 1), (255, 0, 255), -1)
        # Require a full rolling window in base_frame within stable_position_tolerance_m.
        self.history.append(np.array([p.x, p.y, p.z]))
        stable = len(self.history) == self.history.maxlen
        if stable:
            points = np.stack(self.history)
            stable = float(np.max(np.linalg.norm(points - points.mean(0), axis=1))) <= \
                     float(self.get_parameter('stable_position_tolerance_m').value)
        if stable:
            mean = np.stack(self.history).mean(0)
            base.pose.position.x, base.pose.position.y, base.pose.position.z = map(float, mean)
            base.header.stamp = self.get_clock().now().to_msg()
            self.pose_pub.publish(base)
            out = TransformStamped(); out.header = base.header
            out.child_frame_id = self.get_parameter('target_frame').value
            out.transform.translation.x = base.pose.position.x
            out.transform.translation.y = base.pose.position.y
            out.transform.translation.z = base.pose.position.z
            out.transform.rotation = base.pose.orientation
            self.tf_pub.sendTransform(out)
        self.publish_state(stable, 'TARGET_STABLE' if stable else 'STABILIZE_OBJECT')
        self.publish_debug(image, msg.header)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
