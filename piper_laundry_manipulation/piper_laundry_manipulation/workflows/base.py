"""Shared building blocks for robot workflows."""
import copy
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger


class Workflow:
    """Synchronous business workflow executed in a background thread."""

    operation_name = ''

    def __init__(self, node, motion, targets):
        self.node = node
        self.motion = motion
        self.targets = targets

    def state(self, step):
        """Publish a workflow step enum value or string through the coordinator state channel."""
        self.node.set_state(step.value if hasattr(step, 'value') else str(step))

    def trace(self, event, **details):
        """Emit a structured machine-readable workflow event for field debugging."""
        self.node.trace_workflow_event(event, **details)

    def system_errors(self, *, require_perception=False):
        """Collect shared hardware/MoveIt preconditions plus optional perception reset check."""
        errors = self.node.system_errors()
        if require_perception and not self.node.reset_observations_client.service_is_ready():
            errors.append('perception reset service unavailable; start Step 2')
        return errors

    def reset_and_wait_for_target(self, object_name, timeout_s, resetting_step, waiting_step):
        """Invalidate prior detections, reset the perception node, and await a fresh stable target."""
        self.targets.reset(object_name)
        self.state(resetting_step)
        result = self.motion_wait_future(
            self.node.reset_observations_client.call_async(Trigger.Request()), 5.0)
        if result is None or not result.success:
            raise RuntimeError('failed to reset perception after observation pose')
        self.state(waiting_step)
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < deadline:
            self.node.ensure_not_cancelled()
            target = self.targets.fresh_stable_target(
                object_name,
                float(self.node.get_parameter('target_max_age_s').value),
                self.node.get_parameter('planning_frame').value)
            if target is not None and self.motion.valid_target(target):
                self.trace(
                    'TARGET_LOCKED', object=object_name,
                    target_xyz=[target.pose.position.x, target.pose.position.y,
                                target.pose.position.z])
                return target
            time.sleep(0.05)
        raise RuntimeError(f'no fresh stable {object_name} target at observation pose')

    def motion_wait_future(self, future, timeout_s):
        """Use the existing cancellation-aware future wait during the migration."""
        return self.node.wait_future(future, timeout_s)

    def depth_standoff_pose(self, target, standoff_m, context):
        """Create a pose on the camera side of a depth target."""
        target_xyz = (target.pose.position.x, target.pose.position.y,
                      target.pose.position.z)
        orientation = target.pose.orientation
        quaternion = (orientation.x, orientation.y, orientation.z, orientation.w)
        norm = math.sqrt(sum(value * value for value in quaternion))
        if not math.isfinite(norm) or norm < 1e-9:
            raise RuntimeError('crumpled_shirt target has an invalid camera-depth orientation')
        from piper_laundry_manipulation.motion import rotate_vector_by_quaternion
        # Optical +Z points from the camera toward the object; subtracting backs off toward the camera.
        camera_depth_in_base = rotate_vector_by_quaternion(
            (0.0, 0.0, 1.0), tuple(value / norm for value in quaternion))
        pose = PoseStamped()
        pose.header.frame_id = self.node.get_parameter('planning_frame').value
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = target_xyz[0] - camera_depth_in_base[0] * standoff_m
        pose.pose.position.y = target_xyz[1] - camera_depth_in_base[1] * standoff_m
        pose.pose.position.z = target_xyz[2] - camera_depth_in_base[2] * standoff_m
        transform = self.motion.current_tcp_transform(context)
        pose.pose.orientation = copy.deepcopy(transform.transform.rotation)
        if not self.motion.valid_tcp_pose(pose):
            raise RuntimeError(self.motion.bounds_message(
                f'crumpled_shirt {context}', pose,
                'tcp_workspace_min', 'tcp_workspace_max'))
        return pose
