"""Capture fresh ChArUco frames without commanding the robot."""
import threading
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from charuco_common import detect, make_board, make_detector


class CameraCapture(Node):
    """Subscriber helper that returns fresh, sharp ChArUco detections from live ROS topics."""

    def __init__(self, params, image_topic, camera_info_topic):
        super().__init__('charuco_calibration_capture')
        self.params = params
        self.board = make_board(params)
        self.detector = make_detector(self.board, params)
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.image = None
        self.received_at = 0.0
        self.camera_info = None
        self.last_stamp = None
        self.last_capture_at = 0.0
        self.create_subscription(Image, image_topic, self._image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, camera_info_topic, self._info, qos_profile_sensor_data)

    def _image(self, msg):
        with self.lock:
            self.image = msg
            self.received_at = time.monotonic()

    def _info(self, msg):
        with self.lock:
            self.camera_info = msg

    def capture(self, timeout=10.0):
        """Wait for a new frame after the configured settling interval."""
        # Enforce both settling dwell since call start and minimum interval since last accepted frame.
        ready_at = max(time.monotonic() + float(self.params['settling_time_sec']),
                       self.last_capture_at + float(self.params['capture_interval_sec']))
        deadline = ready_at + timeout
        problem = 'no fresh frame received'
        while rclpy.ok() and time.monotonic() < deadline:
            with self.lock:
                msg, received, info = self.image, self.received_at, self.camera_info
            if msg is None or received < ready_at:
                time.sleep(0.05)
                continue
            # Skip unset timestamps or frames already processed by a prior capture call.
            stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            if stamp == (0, 0) or stamp == self.last_stamp:
                time.sleep(0.05)
                continue
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
                corners, ids, variance = detect(frame, self.detector, self.params)
            except Exception as exc:
                problem = str(exc)
                time.sleep(0.1)
                continue
            self.last_stamp = stamp
            self.last_capture_at = time.monotonic()
            count = len(ids)
            if count < int(self.params['recommended_detected_corners']):
                self.get_logger().warning(
                    f'{count} corners detected; {self.params["recommended_detected_corners"]} recommended')
            self.get_logger().info(f'Accepted {count} corners, image sharpness {variance:.1f}')
            return msg, info, corners, ids
        raise RuntimeError(f'No suitable frame before timeout: {problem}')
