#!/usr/bin/env python3
"""Calibrate a fixed ChArUco board and an eye-in-hand camera on a Piper arm.

By default the operator moves the arm between samples. Supplying --poses-file
enables the existing MoveIt plan-and-execute workflow with explicit joint poses.
"""
import argparse
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from charuco_capture import CameraCapture
from charuco_common import DEFAULT_CONFIG, load_settings


def transform_matrix(transform):
    """Convert a geometry_msgs Transform into a 4x4 homogeneous matrix."""
    translation, q = transform.translation, transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    matrix[:3, 3] = [translation.x, translation.y, translation.z]
    return matrix


def rotation_angle(rotation):
    """Return the geodesic rotation angle (radians) of a 3x3 rotation matrix."""
    return math.acos(float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))


def rotation_quaternion(rotation):
    """Convert a 3x3 rotation matrix to a unit quaternion [x, y, z, w]."""
    vector, _ = cv2.Rodrigues(rotation)
    vector = vector.reshape(3)
    angle = float(np.linalg.norm(vector))
    xyz = np.zeros(3) if angle < 1e-12 else vector * (math.sin(angle / 2) / angle)
    return [float(v) for v in xyz] + [math.cos(angle / 2)]


def camera_parameters(info, image, params):
    """Validate CameraInfo against the image and return intrinsic matrix K and distortion D."""
    if info is None or info.width != image.width or info.height != image.height:
        raise ValueError('Matching CameraInfo is unavailable')
    if info.distortion_model != params['distortion_model']:
        raise ValueError('CameraInfo distortion model does not match the configuration')
    if not image.header.frame_id or (info.header.frame_id and info.header.frame_id != image.header.frame_id):
        raise ValueError('Image and CameraInfo optical frames do not match')
    matrix = np.array(info.k, dtype=float).reshape(3, 3)
    distortion = np.array(info.d, dtype=float)
    if (not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion))
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or len(distortion) < 4):
        raise ValueError('CameraInfo does not contain valid calibrated intrinsics')
    return matrix, distortion


def estimate_sample(node, buffer, params, base_frame, gripper_frame):
    """Capture one valid frame, solve planar board pose via IPPE, and pair it with TF."""
    image, info, corners, ids = node.capture()
    matrix, distortion = camera_parameters(info, image, params)
    objects, pixels = node.board.matchImagePoints(corners, ids)
    # SOLVEPNP_IPPE is well suited for planar targets such as ChArUco boards.
    ok, rotation, translation = cv2.solvePnP(objects, pixels, matrix, distortion,
                                               flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError('Could not estimate the board pose')
    rotation, _ = cv2.Rodrigues(rotation)
    translation = translation.reshape(3)
    board_center = np.mean(node.board.getChessboardCorners().reshape(-1, 3), axis=0)
    distance = float(np.linalg.norm(rotation @ board_center + translation))
    if not float(params['min_sampling_distance']) <= distance <= float(params['max_sampling_distance']):
        raise ValueError(f'Board centre distance {distance:.3f} m is outside the configured range')
    board_to_camera = np.eye(4)
    board_to_camera[:3, :3], board_to_camera[:3, 3] = rotation, translation
    transform = buffer.lookup_transform(base_frame, gripper_frame, Time.from_msg(image.header.stamp),
                                        timeout=Duration(seconds=1.0))
    gripper_to_base = transform_matrix(transform.transform)
    projected, _ = cv2.projectPoints(objects, cv2.Rodrigues(rotation)[0], translation, matrix, distortion)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - pixels.reshape(-1, 2)) ** 2, axis=1))))
    if not np.isfinite(distance) or not np.isfinite(rms) or not np.all(np.isfinite(board_to_camera)):
        raise ValueError('Board pose is not finite')
    return gripper_to_base, board_to_camera, image.header, distance, rms, len(ids)


def move_to_pose(node, positions):
    """Plan and execute a supplied joint pose through the existing MoveIt action."""
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, PlanningOptions
    from rclpy.action import ActionClient
    from rclpy.callback_groups import ReentrantCallbackGroup

    group = ReentrantCallbackGroup()
    client = ActionClient(node, MoveGroup, '/move_action', callback_group=group)
    if not client.wait_for_server(timeout_sec=20.0):
        raise RuntimeError('/move_action unavailable')

    def wait(future, seconds):
        deadline = time.monotonic() + seconds
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            return None
        return future.result()

    def request(plan_only):
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = 'arm'
        req.num_planning_attempts, req.allowed_planning_time = 8, 6.0
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = 0.05
        req.start_state.is_diff = True
        constraints = Constraints(name='handeye_sample')
        for i, value in enumerate(positions, 1):
            joint = JointConstraint(joint_name=f'joint{i}', position=float(value),
                                    tolerance_above=0.008, tolerance_below=0.008, weight=1.0)
            constraints.joint_constraints.append(joint)
        req.goal_constraints = [constraints]
        goal.planning_options = PlanningOptions(plan_only=plan_only)
        future = client.send_goal_async(goal)
        handle = wait(future, 5.0)
        if handle is None:
            # Cancel the goal if the server accepts it after our local wait timed out.
            def cancel_late(done):
                try:
                    late = done.result()
                    if late and late.accepted:
                        late.cancel_goal_async()
                except Exception:
                    pass
            future.add_done_callback(cancel_late)
            return False
        if not handle.accepted:
            return False
        result = wait(handle.get_result_async(), 45.0)
        if result is None:
            handle.cancel_goal_async()
            return False
        return result.result.error_code.val == MoveItErrorCodes.SUCCESS

    try:
        if not request(True) or not request(False):
            raise RuntimeError('MoveIt could not plan and execute the requested calibration pose')
    finally:
        client.destroy()


def main(default_image_topic='/arm_camera/arm_camera/color/image_raw',
         default_camera_info_topic='/arm_camera/arm_camera/color/camera_info',
         default_base_frame='arm_base_link', default_camera_link_frame=''):
    """CLI entry point to collect eye-in-hand samples, solve PARK calibration, and save YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--image-topic', default=default_image_topic)
    parser.add_argument('--camera-info-topic', default=default_camera_info_topic)
    parser.add_argument('--base-frame', default=default_base_frame)
    parser.add_argument('--gripper-frame', default='link6')
    parser.add_argument('--camera-link-frame', default=default_camera_link_frame,
                        help='Optional camera link frame; defaults to the image optical frame')
    parser.add_argument('--poses-file', type=Path,
                        help='YAML file with a poses list of six joint angles per sample; enables arm motion')
    parser.add_argument('--output', type=Path, required=True, help='Output YAML path')
    args, ros_args = parser.parse_known_args()
    params = load_settings(args.config)
    total = int(params['hand_eye_samples'])
    poses = None
    if args.poses_file:
        with args.poses_file.open(encoding='utf-8') as stream:
            poses = yaml.safe_load(stream)['poses']
        if (not isinstance(poses, list) or len(poses) < total or
                any(not isinstance(p, list) or len(p) != 6 or
                    not all(math.isfinite(float(v)) for v in p) for p in poses[:total])):
            raise ValueError(f'poses must contain at least {total} six-joint radian vectors')
    rclpy.init(args=ros_args)
    node = CameraCapture(params, args.image_topic, args.camera_info_topic)
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    samples = []
    try:
        print(f'Collect {total} distinct arm poses; keep the board fixed and near '
              f'{params["working_distance"]:.2f} m from the camera.')
        while len(samples) < total:
            if poses is None:
                text = input(f'Pose {len(samples)+1}/{total}: press Enter when stationary, or q to quit: ')
                if text.strip().lower() == 'q':
                    raise RuntimeError('Calibration canceled; no file written')
            else:
                node.get_logger().info(f'Moving to supplied calibration pose {len(samples)+1}/{total}')
                move_to_pose(node, poses[len(samples)])
            try:
                sample = estimate_sample(node, buffer, params, args.base_frame, args.gripper_frame)
            except (ValueError, RuntimeError, TransformException) as exc:
                print(f'Sample rejected: {exc}')
                if poses is not None:
                    raise RuntimeError('Automatic capture failed; no calibration written') from exc
                continue
            gripper = sample[0]
            if any(np.linalg.norm(gripper[:3, 3] - old[0][:3, 3]) < 0.001 and
                   rotation_angle(old[0][:3, :3].T @ gripper[:3, :3]) < math.radians(0.5)
                   for old in samples):
                print('Arm pose is nearly identical to a previous sample; move to a distinct pose.')
                if poses is not None:
                    raise RuntimeError('Duplicate automatic pose; no calibration written')
                continue
            if samples and sample[2].frame_id != samples[0][2].frame_id:
                raise RuntimeError('Camera optical frame changed during calibration')
            samples.append(sample)
            print(f'Accepted {len(samples)}/{total}: board distance {sample[3]:.3f} m, '
                  f'PnP reprojection RMS {sample[4]:.3f} px.')
        # Solve AX=XB (eye-in-hand) for optical-frame-to-gripper transform using Park's method.
        rotation, translation = cv2.calibrateHandEye(
            [s[0][:3, :3] for s in samples], [s[0][:3, 3] for s in samples],
            [s[1][:3, :3] for s in samples], [s[1][:3, 3] for s in samples],
            method=cv2.CALIB_HAND_EYE_PARK)
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
            raise RuntimeError('PARK calibration failed; collect more varied arm rotations')
        optical_to_gripper = np.eye(4)
        optical_to_gripper[:3, :3] = rotation
        optical_to_gripper[:3, 3] = translation.reshape(3)
        # Measure residual inconsistency of the fixed board pose projected into the base frame.
        fixed_boards = [s[0] @ optical_to_gripper @ s[1] for s in samples]
        center = np.median(np.stack([b[:3, 3] for b in fixed_boards]), axis=0)
        translation_rms = math.sqrt(float(np.mean([np.linalg.norm(b[:3, 3]-center)**2 for b in fixed_boards])))
        reference = fixed_boards[0][:3, :3]
        rotation_rms = math.sqrt(float(np.mean([rotation_angle(reference.T @ b[:3, :3])**2 for b in fixed_boards])))
        optical_frame = samples[0][2].frame_id
        child_frame = args.camera_link_frame or optical_frame
        result = optical_to_gripper
        # Convert from optical frame to camera_link when a distinct child frame is requested.
        if args.camera_link_frame and args.camera_link_frame != optical_frame:
            optical_from_link = buffer.lookup_transform(optical_frame, args.camera_link_frame,
                Time.from_msg(samples[-1][2].stamp), timeout=Duration(seconds=1.0))
            result = result @ transform_matrix(optical_from_link.transform)
        payload = {
            # Activate only after reviewing and validating the measured transform.
            'configured': False,
            'method': (f"charuco_{params['squares_x']}x{params['squares_y']}_"
                       f"{float(params['square_length']) * 1000:g}mm_park"),
            'parent_frame': args.gripper_frame, 'child_frame': child_frame,
            'xyz': [float(x) for x in result[:3, 3]],
            'quaternion': rotation_quaternion(result[:3, :3]),
            'translation_rms_m': translation_rms, 'rotation_rms_rad': rotation_rms,
            'sample_count': len(samples),
            'mean_pnp_reprojection_rms_px': float(np.mean([s[4] for s in samples])),
            'board': {key: params[key] for key in ('squares_x', 'squares_y',
                'square_length', 'marker_length', 'dictionary', 'legacy_pattern')},
        }
        args.output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        print(f'Wrote {args.output}; fixed-board translation RMS {translation_rms*1000:.2f} mm, '
              f'rotation RMS {math.degrees(rotation_rms):.2f} deg.')
    finally:
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
