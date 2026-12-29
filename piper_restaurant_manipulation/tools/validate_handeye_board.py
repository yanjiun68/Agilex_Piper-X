#!/usr/bin/env python3
"""Read-only physical validation for the restaurant eye-in-hand transform.

``record`` estimates the fixed ChArUco board origin in ``arm_base_link`` and
writes it to JSON.  After manually aligning ``tcp_link`` to that same printed
board corner, ``compare`` reports the translation error.  Neither mode creates
a MoveIt goal or commands the arm.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from charuco_common import DEFAULT_CONFIG, detect, load_settings, make_board, make_detector


BASE_FRAME = 'arm_base_link'
CAMERA_FRAME = 'arm_camera_color_optical_frame'
TCP_FRAME = 'tcp_link'


def transform_matrix(message: TransformStamped):
    """Convert a TransformStamped message into a 4x4 homogeneous transform matrix."""
    t = message.transform.translation
    q = message.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = [t.x, t.y, t.z]
    return result


def quaternion_from_matrix(matrix):
    """Convert the 3x3 rotation block of a transform matrix to [x, y, z, w] quaternion."""
    rotation = matrix[:3, :3]
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return [(rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
                0.25 * scale]
    index = int(np.argmax(np.diag(rotation)))
    if index == 0:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        return [0.25 * scale, (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[2, 1] - rotation[1, 2]) / scale]
    if index == 1:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        return [(rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale]
    scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
    return [(rotation[0, 2] + rotation[2, 0]) / scale,
            (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale,
            (rotation[1, 0] - rotation[0, 1]) / scale]


class BoardRecorder(Node):
    """Read-only node that detects a ChArUco board and transforms its origin into base frame."""

    def __init__(self, config=DEFAULT_CONFIG):
        super().__init__('agx_restaurant_handeye_board_validator')
        self.params = load_settings(config)
        self.board = make_board(self.params)
        self.detector = make_detector(self.board, self.params)
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.distortion = None
        self.image = None
        self.image_header = None
        self.last_image_stamp = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(CameraInfo,
                                 '/arm_camera/arm_camera/color/camera_info',
                                 self.on_info, 10)
        self.create_subscription(Image,
                                 '/arm_camera/arm_camera/color/image_raw',
                                 self.on_image, qos_profile_sensor_data)

    def on_info(self, message):
        self.camera_matrix = np.array(message.k, dtype=float).reshape(3, 3)
        self.distortion = np.array(message.d, dtype=float)

    def on_image(self, message):
        self.image = self.bridge.imgmsg_to_cv2(message, 'bgr8').copy()
        self.image_header = message.header

    def estimate_board(self):
        """Return (base_from_board, corner_count) for the latest unseen camera frame."""
        if self.image is None or self.camera_matrix is None or self.image_header is None:
            return None
        stamp = (self.image_header.stamp.sec, self.image_header.stamp.nanosec)
        if stamp == (0, 0) or stamp == self.last_image_stamp:
            return None
        try:
            corners, ids, _ = detect(self.image, self.detector, self.params)
        except ValueError:
            return None
        self.last_image_stamp = stamp
        object_points, image_points = self.board.matchImagePoints(corners, ids)
        ok, rvec, tvec = cv2.solvePnP(
            object_points, image_points, self.camera_matrix, self.distortion,
            flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        camera_from_board = np.eye(4)
        camera_from_board[:3, :3] = cv2.Rodrigues(rvec)[0]
        camera_from_board[:3, 3] = tvec.reshape(3)
        try:
            base_from_camera = transform_matrix(self.tf_buffer.lookup_transform(
                BASE_FRAME, CAMERA_FRAME, rclpy.time.Time.from_msg(self.image_header.stamp)))
        except TransformException:
            return None
        return base_from_camera @ camera_from_board, len(ids)


def record(path, config=DEFAULT_CONFIG):
    """Collect up to 12 board estimates and save the median-translation pose to JSON."""
    rclpy.init()
    node = BoardRecorder(config)
    samples = []
    deadline = time.monotonic() + 15.0
    try:
        while rclpy.ok() and time.monotonic() < deadline and len(samples) < 12:
            rclpy.spin_once(node, timeout_sec=0.10)
            estimate = node.estimate_board()
            if estimate is not None:
                samples.append(estimate)
                time.sleep(0.05)
        if len(samples) < 6:
            raise RuntimeError('could not obtain six ChArUco estimates; keep the whole board visible')
        translations = np.stack([sample[0][:3, 3] for sample in samples])
        median_index = int(np.argmin(np.linalg.norm(
            translations - np.median(translations, axis=0), axis=1)))
        matrix, ids = samples[median_index]
        payload = {
            'frame_id': BASE_FRAME,
            'reference': 'outer top-left corner of the printed chessboard grid',
            'xyz_m': [float(value) for value in matrix[:3, 3]],
            'quaternion_xyzw': [float(value) for value in quaternion_from_matrix(matrix)],
            'sample_count': len(samples),
            'charuco_ids_in_selected_frame': ids,
            'translation_spread_m': [float(value) for value in np.ptp(translations, axis=0)],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + '\n')
        print(json.dumps(payload, indent=2))
        print(f'RECORDED_BOARD_REFERENCE={path}')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def compare(path):
    """Compare the current tcp_link position against a previously recorded board corner JSON."""
    reference = json.loads(Path(path).read_text())
    rclpy.init()
    node = Node('agx_restaurant_handeye_tcp_compare')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    deadline = time.monotonic() + 10.0
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.10)
            try:
                transform = buffer.lookup_transform(BASE_FRAME, TCP_FRAME, rclpy.time.Time())
                tcp = np.array([transform.transform.translation.x,
                                transform.transform.translation.y,
                                transform.transform.translation.z])
                board = np.array(reference['xyz_m'])
                delta = tcp - board
                print(json.dumps({
                    'reference': reference['reference'],
                    'tcp_xyz_m': tcp.tolist(),
                    'board_corner_xyz_m': board.tolist(),
                    'delta_m_tcp_minus_board': delta.tolist(),
                    'translation_error_m': float(np.linalg.norm(delta)),
                    'translation_error_mm': float(np.linalg.norm(delta) * 1000.0),
                }, indent=2))
                return
            except TransformException:
                pass
        raise RuntimeError(f'could not resolve {BASE_FRAME} -> {TCP_FRAME}')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('record', 'compare'))
    parser.add_argument('--file', default='/tmp/agx_restaurant_handeye_board.json')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.mode == 'record':
        record(args.file, args.config)
    else:
        compare(args.file)


if __name__ == '__main__':
    main()
