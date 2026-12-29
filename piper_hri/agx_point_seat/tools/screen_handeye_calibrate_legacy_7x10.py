#!/usr/bin/env python3
"""Conservative eye-in-hand calibration using the fixed full-screen ChArUco board."""
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, PlanningOptions
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener


READY = [0.030211649352021846, 0.825226576927959, -0.3829601444725958,
         0.018430676901060122, -0.29740410453983374, -0.1085943860590872]

# Small, collision-planned wrist variations around the verified ready pose.
OFFSETS = [
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0.28], [0, 0, 0, 0, 0, -0.28],
    [0, 0, 0, 0, 0.12, 0], [0, 0, 0, 0, -0.12, 0],
    [0, 0, 0, 0.28, 0, 0], [0, 0, 0, -0.28, 0, 0],
    [0.06, 0, 0, 0.18, 0.08, -0.20], [-0.06, 0, 0, -0.18, -0.08, 0.20],
    [0, 0.06, -0.06, 0.18, 0.08, 0.22],
    [0, -0.06, 0.06, -0.18, -0.08, -0.22],
    [0.04, -0.04, 0.04, -0.20, 0.10, 0.22],
    [-0.04, 0.04, -0.04, 0.20, -0.10, -0.22],
]


def transform_matrix(translation, quaternion):
    """Build a 4x4 homogeneous transform matrix from XYZ translation and XYZW quaternion."""
    x, y, z, w = quaternion
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    out = np.eye(4); out[:3, :3] = rotation; out[:3, 3] = translation
    return out


def tf_matrix(msg: TransformStamped):
    """Convert a TransformStamped message into a 4x4 homogeneous matrix."""
    t, q = msg.transform.translation, msg.transform.rotation
    return transform_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def rotation_angle(rotation):
    """Return the geodesic rotation angle (rad) of a 3x3 rotation matrix."""
    return math.acos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))


def matrix_to_xyz_rpy(matrix):
    """Extract translation XYZ (m) and ZYX Euler roll/pitch/yaw (rad) from a 4x4 matrix."""
    rotation = matrix[:3, :3]
    pitch = math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0]))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1]); yaw = 0.0
    return list(matrix[:3, 3]), [roll, pitch, yaw]


class Calibrator(Node):
    """ROS 2 node that steps through OFFSETS via MoveIt and compares OpenCV hand-eye solvers."""
    def __init__(self):
        super().__init__('screen_handeye_calibrator')
        self.cb = ReentrantCallbackGroup(); self.bridge = CvBridge()
        self.move = ActionClient(self, MoveGroup, '/move_action', callback_group=self.cb)
        self.tf_buffer = Buffer(); self.tf_listener = TransformListener(self.tf_buffer, self)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        self.board = cv2.aruco.CharucoBoard((7, 10), 0.01809, 0.01303, dictionary)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.camera_matrix = None; self.distortion = None; self.latest_image = None
        self.image_lock = threading.Lock()
        self.create_subscription(CameraInfo, '/arm_camera/arm_camera/color/camera_info', self.info_cb, 10)
        self.create_subscription(Image, '/arm_camera/arm_camera/color/image_raw', self.image_cb,
                                 qos_profile_sensor_data)
        self.samples = []
        threading.Thread(target=self.run, daemon=True).start()

    def info_cb(self, msg):
        self.camera_matrix = np.array(msg.k, dtype=float).reshape(3, 3)
        self.distortion = np.array(msg.d, dtype=float)

    def image_cb(self, msg):
        with self.image_lock:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8').copy()

    def wait_future(self, future, timeout):
        end = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < end:
            time.sleep(0.02)
        return future.result() if future.done() else None

    def move_goal(self, positions, plan_only):
        goal = MoveGroup.Goal(); req = goal.request
        req.group_name = 'arm'; req.num_planning_attempts = 8; req.allowed_planning_time = 6.0
        req.max_velocity_scaling_factor = 0.05; req.max_acceleration_scaling_factor = 0.05
        req.start_state.is_diff = True; constraints = Constraints(name='handeye_sample')
        for index, value in enumerate(positions, 1):
            joint = JointConstraint(); joint.joint_name = f'joint{index}'; joint.position = value
            joint.tolerance_above = 0.008; joint.tolerance_below = 0.008; joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        req.goal_constraints = [constraints]
        goal.planning_options = PlanningOptions(); goal.planning_options.plan_only = plan_only
        handle = self.wait_future(self.move.send_goal_async(goal), 5.0)
        if not handle or not handle.accepted: return False
        result = self.wait_future(handle.get_result_async(), 60.0)
        return bool(result and result.result.error_code.val == MoveItErrorCodes.SUCCESS)

    def capture_pose(self):
        """Collect 8 valid IPPE PnP board estimates and return median board pose with link6 TF."""
        estimates = []
        deadline = time.monotonic() + 8.0
        while len(estimates) < 8 and time.monotonic() < deadline:
            with self.image_lock:
                image = None if self.latest_image is None else self.latest_image.copy()
            if image is None or self.camera_matrix is None:
                time.sleep(0.1); continue
            corners, ids, _, _ = self.detector.detectBoard(image)
            if ids is None or len(ids) < 30:
                time.sleep(0.1); continue
            object_points, image_points = self.board.matchImagePoints(corners, ids)
            ok, rvec, tvec = cv2.solvePnP(
                object_points, image_points, self.camera_matrix, self.distortion,
                flags=cv2.SOLVEPNP_IPPE)
            if ok:
                rotation, _ = cv2.Rodrigues(rvec)
                estimates.append((rotation, tvec.reshape(3)))
            time.sleep(0.08)
        if len(estimates) < 8:
            return None
        translations = np.stack([item[1] for item in estimates])
        median_index = np.argmin(np.linalg.norm(translations - np.median(translations, axis=0), axis=1))
        target_to_camera = np.eye(4)
        target_to_camera[:3, :3] = estimates[median_index][0]
        target_to_camera[:3, 3] = np.median(translations, axis=0)
        base_to_gripper = tf_matrix(self.tf_buffer.lookup_transform(
            'arm_base_link', 'link6', rclpy.time.Time()))
        return base_to_gripper, target_to_camera

    def solve(self):
        """Run all five OpenCV hand-eye methods and pick the lowest fixed-board RMS residual."""
        rotations_g2b = [sample[0][:3, :3] for sample in self.samples]
        translations_g2b = [sample[0][:3, 3] for sample in self.samples]
        rotations_t2c = [sample[1][:3, :3] for sample in self.samples]
        translations_t2c = [sample[1][:3, 3] for sample in self.samples]
        methods = {
            'TSAI': cv2.CALIB_HAND_EYE_TSAI, 'PARK': cv2.CALIB_HAND_EYE_PARK,
            'HORAUD': cv2.CALIB_HAND_EYE_HORAUD, 'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
            'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS}
        results = []
        for name, method in methods.items():
            try:
                rotation, translation = cv2.calibrateHandEye(
                    rotations_g2b, translations_g2b, rotations_t2c, translations_t2c,
                    method=method)
                x = np.eye(4); x[:3, :3] = rotation; x[:3, 3] = translation.reshape(3)
                base_targets = [g @ x @ c for g, c in self.samples]
                center = np.median(np.stack([m[:3, 3] for m in base_targets]), axis=0)
                trans_rms = math.sqrt(np.mean([
                    np.linalg.norm(m[:3, 3] - center) ** 2 for m in base_targets]))
                reference = base_targets[0][:3, :3]
                rot_rms = math.sqrt(np.mean([
                    rotation_angle(reference.T @ m[:3, :3]) ** 2 for m in base_targets]))
                # Weighted consistency score: translation RMS (m) + 0.1 * rotation RMS (rad).
                score = trans_rms + 0.1 * rot_rms
                results.append((score, name, x, trans_rms, rot_rms))
            except cv2.error as exc:
                self.get_logger().warn(f'{name} failed: {exc}')
        results.sort(key=lambda item: item[0])
        for _, name, _, tr, rr in results:
            self.get_logger().info(
                f'{name}: fixed-board translation_rms={tr*1000:.2f}mm rotation_rms={math.degrees(rr):.2f}deg')
        return results[0]

    def run(self):
        """Execute plan-only check and motion for every pose offset, solve, and return ready."""
        try:
            if not self.move.wait_for_server(timeout_sec=20.0):
                raise RuntimeError('/move_action unavailable')
            deadline = time.monotonic() + 15.0
            while (self.camera_matrix is None or self.latest_image is None) and time.monotonic() < deadline:
                time.sleep(0.1)
            if self.camera_matrix is None or self.latest_image is None:
                raise RuntimeError('camera data unavailable')
            for index, offset in enumerate(OFFSETS):
                pose = [READY[i] + offset[i] for i in range(6)]
                self.get_logger().info(f'Sample {index+1}/{len(OFFSETS)}: plan-only check')
                if not self.move_goal(pose, True):
                    raise RuntimeError(f'sample {index+1} plan-only failed')
                self.get_logger().info(f'Sample {index+1}: executing at 5% scale')
                if not self.move_goal(pose, False):
                    raise RuntimeError(f'sample {index+1} execution failed')
                time.sleep(0.8)
                sample = self.capture_pose()
                if sample is None:
                    raise RuntimeError(f'sample {index+1}: fewer than 30 markers visible')
                self.samples.append(sample)
                self.get_logger().info(f'Sample {index+1}: captured')
            _, method, link6_to_optical, trans_rms, rot_rms = self.solve()
            optical_to_arm_camera_link = tf_matrix(self.tf_buffer.lookup_transform(
                'arm_camera_color_optical_frame', 'arm_camera_link', rclpy.time.Time()))
            link6_to_arm_camera_link = link6_to_optical @ optical_to_arm_camera_link
            xyz, rpy = matrix_to_xyz_rpy(link6_to_arm_camera_link)
            self.get_logger().info('CALIBRATION_RESULT_BEGIN')
            self.get_logger().info(f'method: {method}')
            self.get_logger().info(f'xyz: [{xyz[0]:.9f}, {xyz[1]:.9f}, {xyz[2]:.9f}]')
            self.get_logger().info(f'rpy: [{rpy[0]:.9f}, {rpy[1]:.9f}, {rpy[2]:.9f}]')
            self.get_logger().info(f'translation_rms_m: {trans_rms:.9f}')
            self.get_logger().info(f'rotation_rms_rad: {rot_rms:.9f}')
            self.get_logger().info('CALIBRATION_RESULT_END')
        except Exception as exc:
            self.get_logger().error(str(exc))
        finally:
            if self.move.server_is_ready():
                self.get_logger().info('Returning to ready')
                self.move_goal(READY, False)
            if rclpy.ok():
                rclpy.shutdown()


def main():
    """Spin the legacy 7x10 screen-board hand-eye calibration node."""
    rclpy.init(); node = Calibrator(); executor = MultiThreadedExecutor(4); executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
