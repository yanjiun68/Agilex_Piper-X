#!/usr/bin/env python3
"""Detect rack rim corners and publish their 3D positions and TF frames."""
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
from piper_pick_place_interfaces.msg import RackCorners
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from std_srvs.srv import SetBool
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from ultralytics import YOLO


CORNER_NAMES = ('left_top', 'right_top', 'left_down', 'right_down')


def stamp_ns(header):
    """Convert a ROS Header stamp to integer nanoseconds."""
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def valid_median(patch, scale, low, high, minimum):
    """Return the median of finite depth values in [low, high] m if at least minimum exist."""
    values = np.asarray(patch, dtype=np.float64) * scale
    valid = values[np.isfinite(values) & (values >= low) & (values <= high)]
    return float(np.median(valid)) if valid.size >= minimum else None


def project_bbox_corners(bbox, depth, k, scale, *, radius, minimum_pixels,
                         centre_minimum_pixels, min_depth, max_depth,
                         depth_tolerance):
    """Project exact box-corner pixels using depth sampled just inside the box.

    A box corner can lie on the background. Reject the entire observation if
    any inward patch lacks depth consistent with the centre of the rack box.
    This is still an estimate of the *box* corner, not a physical rack corner.
    """
    if depth.ndim != 2 or not np.isfinite(bbox).all():
        return None
    height, width = depth.shape
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if (x1 < 0 or y1 < 0 or x2 >= width or y2 >= height or
            x2 <= x1 or y2 <= y1):
        return None
    fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
        return None
    left = max(0, min(width - 1, int(round(x1))))
    top = max(0, min(height - 1, int(round(y1))))
    right = max(0, min(width - 1, int(round(x2))))
    bottom = max(0, min(height - 1, int(round(y2))))
    if left >= right or top >= bottom:
        return None
    centre_left = int(math.ceil(x1 + 0.25 * (x2 - x1)))
    centre_right = int(math.floor(x2 - 0.25 * (x2 - x1))) + 1
    centre_top = int(math.ceil(y1 + 0.25 * (y2 - y1)))
    centre_bottom = int(math.floor(y2 - 0.25 * (y2 - y1))) + 1
    centre_depth = valid_median(
        depth[centre_top:centre_bottom, centre_left:centre_right], scale,
        min_depth, max_depth, centre_minimum_pixels)
    if centre_depth is None:
        return None
    corners = ((left, top, +1, +1), (right, top, -1, +1),
               (left, bottom, +1, -1), (right, bottom, -1, -1))
    result = []
    for u, v, x_direction, y_direction in corners:
        x_start = u if x_direction > 0 else max(left, u - radius)
        x_end = min(right, u + radius) + 1 if x_direction > 0 else u + 1
        y_start = v if y_direction > 0 else max(top, v - radius)
        y_end = min(bottom, v + radius) + 1 if y_direction > 0 else v + 1
        z = valid_median(depth[y_start:y_end, x_start:x_end], scale,
                         min_depth, max_depth, minimum_pixels)
        if z is None or abs(z - centre_depth) > depth_tolerance:
            return None
        result.append((u, v, ((u - cx) * z / fx, (v - cy) * z / fy, z)))
    return result


def project_blue_rim_corners(image, bbox, depth, k, scale, *, radius,
                             minimum_pixels, min_depth, max_depth):
    """Find the blue rack's top rim and project its four visible corners."""
    if image.shape[:2] != depth.shape or not np.isfinite(bbox).all():
        return None
    height, width = depth.shape
    x1, y1, x2, y2 = (int(round(value)) for value in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
        return None
    # Segment the blue rack inside the YOLO box and keep its largest contour.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (85, 55, 35), (135, 255, 255))
    mask[:y1] = 0
    mask[y2 + 1:] = 0
    mask[:, :x1] = 0
    mask[:, x2 + 1:] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.03 * (x2 - x1) * (y2 - y1):
        return None
    rim_x, rim_y, rim_width, rim_height = cv2.boundingRect(contour)
    points = contour.reshape(-1, 2)
    rim_points = points[points[:, 1] <= rim_y + int(0.65 * rim_height)]
    if len(rim_points) < 4:
        return None
    # Order extreme contour points as (left_top, right_top, left_down, right_down).
    x, y = rim_points[:, 0], rim_points[:, 1]
    pixels = (rim_points[np.argmin(x + y)],
              rim_points[np.argmax(x - y)],
              rim_points[np.argmin(x - y)],
              rim_points[np.argmax(x + y)])
    if (pixels[1][0] - pixels[0][0] < 0.25 * rim_width or
            pixels[3][0] - pixels[2][0] < 0.25 * rim_width or
            pixels[2][1] - pixels[0][1] < 0.15 * rim_height or
            pixels[3][1] - pixels[1][1] < 0.15 * rim_height):
        return None
    result = []
    for pixel in pixels:
        u, v = (int(value) for value in pixel)
        left, right = max(0, u - radius), min(width, u + radius + 1)
        top, bottom = max(0, v - radius), min(height, v + radius + 1)
        blue = mask[top:bottom, left:right] > 0
        z = valid_median(depth[top:bottom, left:right][blue], scale,
                         min_depth, max_depth, minimum_pixels)
        if z is None:
            return None
        result.append((u, v, ((u - cx) * z / fx, (v - cy) * z / fy, z)))
    return result


class RackCornersDetector(Node):
    """Detect the rack with YOLO and publish 3D corner points and TF frames."""

    def __init__(self):
        super().__init__('agx_pnp_rack_corners_detector')
        defaults = {
            'start_enabled': True, 'model_path': '', 'rack_class': 'rack', 'confidence': 0.20,
            'inference_size': 480, 'detection_rate_hz': 3.0,
            'color_topic': '/robot_camera/robot_camera/color/image_raw',
            'depth_topic': '/robot_camera/robot_camera/aligned_depth_to_color/image_raw',
            'camera_info_topic': '/robot_camera/robot_camera/color/camera_info',
            'output_frame': 'arm_base_link',
            'corner_frame_prefix': 'rack',
            'corner_source': 'blue_rim',
            'publish_debug_image': True,
            'rgb_depth_max_skew_s': 0.10,
            'corner_depth_window_px': 12,
            'corner_min_valid_pixels': 6,
            'centre_min_valid_pixels': 20,
            'min_depth_m': 0.10, 'max_depth_m': 2.50,
            'corner_depth_tolerance_m': 0.12,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.settings = {name: self.get_parameter(name).value for name in defaults}
        s = self.settings
        if (not s['rack_class'] or not s['output_frame'] or
                not str(s['corner_frame_prefix']).strip().strip('/') or
                s['corner_source'] not in ('blue_rim', 'bbox') or
                s['detection_rate_hz'] <= 0 or s['inference_size'] <= 0 or
                s['corner_depth_window_px'] < 1 or s['corner_min_valid_pixels'] < 1 or
                s['centre_min_valid_pixels'] < 1 or
                s['rgb_depth_max_skew_s'] < 0 or
                s['min_depth_m'] <= 0 or s['max_depth_m'] <= s['min_depth_m'] or
                s['corner_depth_tolerance_m'] <= 0 or
                not 0 < s['confidence'] <= 1):
            raise ValueError('invalid rack corners detector parameters')
        self.model = None
        self.enabled = False
        self.rack_class = str(s['rack_class']).strip().lower()
        if s['start_enabled']:
            self.load_model()
            self.enabled = True
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.color = None
        self.depth = None
        self.info = None
        self.last_stamp_ns = 0
        self.last_new_image_time_ns = 0
        self.publisher = self.create_publisher(
            RackCorners, '/agx_pnp/rack/corners', 10)
        self.debug_publisher = self.create_publisher(
            Image, '/agx_pnp/rack/debug_image', 2)
        self.create_subscription(Image, s['color_topic'], self.on_color,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, s['depth_topic'], self.on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, s['camera_info_topic'], self.on_info,
                                 qos_profile_sensor_data)
        self.create_timer(1.0 / s['detection_rate_hz'], self.process_latest)
        self.create_service(SetBool, '/agx_pnp/rack/set_detection_enabled', self.set_enabled)

    def load_model(self):
        """Lazily load the YOLO model and verify it contains the configured rack class."""
        if self.model is not None:
            return
        path = Path(str(self.settings['model_path'])).expanduser()
        if not self.settings['model_path'] or not path.is_file():
            raise ValueError(f'rack model does not exist: {path}')
        model = YOLO(str(path))
        if self.rack_class not in {str(label).strip().lower() for label in model.names.values()}:
            raise ValueError(f'model {path} has no {self.rack_class!r} class')
        self.model = model

    def set_enabled(self, request, response):
        """SetBool service callback toggling rack inference and resetting cached frames."""
        if request.data != self.enabled:
            if request.data:
                try:
                    self.load_model()
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    response.message = f'Cannot enable rack detection: {exc}'
                    return response
            self.color = None
            self.depth = None
            self.last_stamp_ns = 0
            self.enabled = request.data
        response.success = True
        response.message = 'Rack detection enabled' if self.enabled else 'Rack detection disabled'
        return response

    def on_color(self, message):
        self.color = message

    def on_depth(self, message):
        self.depth = message

    def on_info(self, message):
        self.info = message

    def best_rack_bbox(self, image):
        """Return (confidence, xyxy) for the highest-scoring rack detection, or None."""
        result = self.model.predict(image, conf=float(self.settings['confidence']),
                                    imgsz=int(self.settings['inference_size']),
                                    verbose=False)[0]
        best = None
        for box in result.boxes:
            name = str(self.model.names[int(box.cls[0])]).strip().lower()
            if name != self.rack_class:
                continue
            score = float(box.conf[0])
            if best is None or score > best[0]:
                best = (score, box.xyxy[0].cpu().numpy().astype(float))
        return best

    def publish_debug(self, image, header, detection=None, projected=None,
                      status='NO RACK'):
        """Publish an annotated BGR debug image when publish_debug_image is enabled."""
        if not self.settings['publish_debug_image']:
            return
        view = image.copy()
        if detection is not None:
            confidence, bbox = detection
            x1, y1, x2, y2 = (int(round(value)) for value in bbox)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(view, f'rack {confidence:.2f}', (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if projected is not None:
            for name, (u, v, _) in zip(CORNER_NAMES, projected):
                cv2.circle(view, (u, v), 7, (0, 255, 0), -1)
                cv2.putText(view, name, (u + 9, v - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(view, status, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0) if status == 'TF PUBLISHED' else (0, 0, 255), 2)
        debug = self.bridge.cv2_to_imgmsg(view, 'bgr8')
        debug.header = header
        self.debug_publisher.publish(debug)

    def process_latest(self):
        """Timer callback: validate sync/frames, project 4 corners, transform to output_frame, and publish."""
        if not self.enabled:
            return
        color, depth_message, info = self.color, self.depth, self.info
        now_ns = self.get_clock().now().nanoseconds
        if color is None:
            self.publish_camera_status('WAITING FOR CAMERA')
            return
        image_ns = stamp_ns(color.header)
        if image_ns <= self.last_stamp_ns:
            if now_ns - self.last_new_image_time_ns > 2_000_000_000:
                self.publish_camera_status('CAMERA STALLED / DISCONNECTED')
            return
        self.last_stamp_ns = image_ns
        self.last_new_image_time_ns = now_ns
        try:
            image = self.bridge.imgmsg_to_cv2(color, 'bgr8')
        except CvBridgeError as exc:
            self.get_logger().warn(f'rack color image skipped: {exc}',
                                   throttle_duration_sec=2.0)
            return
        if depth_message is None or info is None:
            self.publish_debug(image, color.header, status='WAITING FOR DEPTH/INFO')
            return
        if (not image_ns or not color.header.frame_id or
                color.header.frame_id != depth_message.header.frame_id or
                color.header.frame_id != info.header.frame_id or
                abs(image_ns - stamp_ns(depth_message.header)) >
                self.settings['rgb_depth_max_skew_s'] * 1e9 or
                info.width != color.width or info.height != color.height or
                depth_message.width != color.width or
                depth_message.height != color.height):
            self.get_logger().warn('rack frame skipped: camera frames, sizes or timestamps differ',
                                   throttle_duration_sec=2.0)
            self.publish_debug(image, color.header, status='CAMERA FRAME/SYNC MISMATCH')
            return
        if depth_message.encoding == '16UC1':
            scale = 0.001
        elif depth_message.encoding == '32FC1':
            scale = 1.0
        else:
            self.get_logger().warn(f'unsupported rack depth encoding: {depth_message.encoding}',
                                   throttle_duration_sec=2.0)
            self.publish_debug(image, color.header, status='UNSUPPORTED DEPTH')
            return
        detection = None
        projected = None
        try:
            depth = self.bridge.imgmsg_to_cv2(depth_message, 'passthrough')
            detection = self.best_rack_bbox(image)
            if detection is None:
                self.publish_debug(image, color.header)
                return
            confidence, bbox = detection
            if self.settings['corner_source'] == 'blue_rim':
                projected = project_blue_rim_corners(
                    image, bbox, depth, info.k, scale,
                    radius=int(self.settings['corner_depth_window_px']),
                    minimum_pixels=int(self.settings['corner_min_valid_pixels']),
                    min_depth=float(self.settings['min_depth_m']),
                    max_depth=float(self.settings['max_depth_m']))
            else:
                projected = project_bbox_corners(
                    bbox, depth, info.k, scale,
                    radius=int(self.settings['corner_depth_window_px']),
                    minimum_pixels=int(self.settings['corner_min_valid_pixels']),
                    centre_minimum_pixels=int(self.settings['centre_min_valid_pixels']),
                    min_depth=float(self.settings['min_depth_m']),
                    max_depth=float(self.settings['max_depth_m']),
                    depth_tolerance=float(self.settings['corner_depth_tolerance_m']))
            if projected is None:
                self.get_logger().warn(
                    'rack corners skipped: rim or corner depth is invalid',
                    throttle_duration_sec=2.0)
                self.publish_debug(image, color.header, detection,
                                   status='RIM/CORNER DEPTH REJECTED')
                return
            transform = self.tf_buffer.lookup_transform(
                self.settings['output_frame'], color.header.frame_id,
                Time.from_msg(color.header.stamp), timeout=Duration(seconds=0.2))
            corners = RackCorners()
            corners.header.stamp = color.header.stamp
            corners.header.frame_id = self.settings['output_frame']
            corners.confidence = confidence
            pixels = []
            corner_transforms = []
            for name, (u, v, xyz) in zip(CORNER_NAMES, projected):
                point = PointStamped()
                point.header = color.header
                point.point.x, point.point.y, point.point.z = xyz
                base_point = do_transform_point(point, transform)
                base_xyz = (base_point.point.x, base_point.point.y,
                            base_point.point.z)
                if not all(math.isfinite(value) for value in base_xyz):
                    return
                setattr(corners, name, base_point.point)
                pixels.extend((u, v))
                corner_tf = TransformStamped()
                corner_tf.header = corners.header
                corner_tf.child_frame_id = (
                    f"{str(self.settings['corner_frame_prefix']).strip().strip('/')}_{name}")
                corner_tf.transform.translation.x = base_xyz[0]
                corner_tf.transform.translation.y = base_xyz[1]
                corner_tf.transform.translation.z = base_xyz[2]
                corner_tf.transform.rotation.w = 1.0
                corner_transforms.append(corner_tf)
            corners.pixel_corners_uv = pixels
            self.publisher.publish(corners)
            self.tf_broadcaster.sendTransform(corner_transforms)
            self.publish_debug(image, color.header, detection, projected,
                               status='TF PUBLISHED')
        except (TransformException, CvBridgeError, RuntimeError, ValueError) as exc:
            self.get_logger().warn(f'rack corners skipped: {exc}',
                                   throttle_duration_sec=2.0)
            self.publish_debug(image, color.header, detection, projected,
                               status='TF/IMAGE ERROR')

    def publish_camera_status(self, status):
        """Publish a black placeholder debug image showing camera status text."""
        if not self.settings['publish_debug_image']:
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        self.publish_debug(np.zeros((480, 640, 3), dtype=np.uint8), header,
                           status=status)


def main(args=None):
    """Spin the rack corner detector node."""
    rclpy.init(args=args)
    node = RackCornersDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
