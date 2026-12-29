#!/usr/bin/env python3
"""Capture a manual ChArUco dataset and write ROS camera intrinsics."""
import argparse
import math
from pathlib import Path
import threading

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
import yaml

from charuco_capture import CameraCapture
from charuco_common import DEFAULT_CONFIG, load_settings


def is_duplicate(corners, ids, previous):
    """Reject essentially identical board projections, not just repeated frames."""
    current = {int(i): p for i, p in zip(ids.ravel(), corners.reshape(-1, 2))}
    for sample in previous:
        shared = current.keys() & sample.keys()
        if len(shared) >= 12:
            rms = math.sqrt(sum(float(np.sum((current[i] - sample[i]) ** 2))
                                for i in shared) / len(shared))
            if rms < 2.0:
                return True
    return False


def main(default_image_topic='/arm_camera/arm_camera/color/image_raw',
         default_camera_info_topic='/arm_camera/arm_camera/color/camera_info'):
    """CLI entry point capturing varied board views and writing a ROS camera calibration YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--image-topic', default=default_image_topic)
    parser.add_argument('--camera-info-topic', default=default_camera_info_topic)
    parser.add_argument('--output', type=Path, required=True,
                        help='Path for the resulting ROS camera calibration YAML')
    args, ros_args = parser.parse_known_args()
    params = load_settings(args.config)
    rclpy.init(args=ros_args)
    node = CameraCapture(params, args.image_topic, args.camera_info_topic)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    object_points, image_points, previous = [], [], []
    try:
        total = int(params['intrinsic_samples'])
        print('Move the board through varied positions and tilts. Keep its distance '
              f'between {params["min_sampling_distance"]:.2f} and '
              f'{params["max_sampling_distance"]:.2f} m, near '
              f'{params["working_distance"]:.2f} m. Confirm distance manually.')
        while len(previous) < total:
            text = input(f'Pose {len(previous)+1}/{total}: press Enter to capture, or q to quit: ')
            if text.strip().lower() == 'q':
                raise RuntimeError('Calibration canceled; no file written')
            _, _, corners, ids = node.capture()
            if is_duplicate(corners, ids, previous):
                print('Board view is nearly identical to a previous capture; move or tilt it.')
                continue
            obj, image = node.board.matchImagePoints(corners, ids)
            object_points.append(np.asarray(obj, dtype=np.float32).reshape(-1, 1, 3))
            image_points.append(np.asarray(image, dtype=np.float32).reshape(-1, 1, 2))
            previous.append({int(i): p.copy() for i, p in zip(ids.ravel(), corners.reshape(-1, 2))})
        size = (int(params['image_width']), int(params['image_height']))
        rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
            object_points, image_points, size, None, None)
        if not np.isfinite(rms) or not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion)):
            raise RuntimeError('Camera calibration returned non-finite values')
        per_view = []
        for obj, img, rotation, translation in zip(object_points, image_points, rotations, translations):
            projected, _ = cv2.projectPoints(obj, rotation, translation, matrix, distortion)
            per_view.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))
        # Unrectified 3x4 projection matrix [K | 0] for ROS camera_calibration YAML format.
        projection = [float(matrix[0, 0]), 0.0, float(matrix[0, 2]), 0.0,
                      0.0, float(matrix[1, 1]), float(matrix[1, 2]), 0.0,
                      0.0, 0.0, 1.0, 0.0]
        values = distortion.ravel().tolist()
        payload = {
            'image_width': size[0], 'image_height': size[1], 'camera_name': 'charuco_camera',
            'camera_matrix': {'rows': 3, 'cols': 3, 'data': matrix.ravel().tolist()},
            'distortion_model': params['distortion_model'],
            'distortion_coefficients': {'rows': 1, 'cols': len(values), 'data': values},
            'rectification_matrix': {'rows': 3, 'cols': 3, 'data': np.eye(3).ravel().tolist()},
            'projection_matrix': {'rows': 3, 'cols': 4, 'data': projection},
            'calibration_metadata': {'board': {key: params[key] for key in
                ('squares_x', 'squares_y', 'square_length', 'marker_length', 'dictionary', 'legacy_pattern')},
                'samples': len(previous), 'reprojection_rms_px': float(rms),
                'per_view_rms_px': per_view,
                'target_reprojection_error_px': float(params['target_reprojection_error_px'])},
        }
        args.output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        print(f'Wrote {args.output}; reprojection RMS {rms:.3f} px '
              f'(target {params["target_reprojection_error_px"]:.3f} px).')
    finally:
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
