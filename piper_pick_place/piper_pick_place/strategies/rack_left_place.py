"""Rack-referenced bowl placement at a safe height."""
import copy
import math
import time

from geometry_msgs.msg import PoseStamped

from piper_pick_place.motion import rotate_vector_by_quaternion
from std_srvs.srv import Trigger


class RackLeftPlaceStrategy:
    """Place an object to image-left of a freshly detected rack centre."""

    def move_to_detected_rack_left_place(self, name):
        """At the rack observation pose, reacquire rack then centre and translate left."""
        recipe = self.recipes[name]
        path = recipe['path']
        left_offset_m = float(path['rack_left_offset_m'])
        clearance_m = float(path['rack_place_clearance_m'])
        if not 0.0 < left_offset_m <= 0.30:
            raise RuntimeError('rack_left_offset_m must be within (0, 0.30]')
        if not 0.10 <= clearance_m <= 0.30:
            raise RuntimeError('rack_place_clearance_m must be within [0.10, 0.30]')
        if not self.reset_observations_client.service_is_ready():
            raise RuntimeError('perception reset service unavailable; cannot reacquire rack')

        # The recorded joint pose has a reliable view of the rack.  Reject all
        # detections acquired before reaching it, then wait for a new stable centre.
        time.sleep(float(self.get_parameter('observation_settle_s').value))
        with self.data_lock:
            self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
            self.targets['rack'] = None
            self.target_times['rack'] = 0.0
            self.stable['rack'] = False
        reset_result = self.wait_future(
            self.reset_observations_client.call_async(Trigger.Request()), 5.0)
        if reset_result is None or not reset_result.success:
            raise RuntimeError('failed to reset perception before rack placement')
        self.set_state(f'PLACING_{name.upper()}_WAITING_FOR_FRESH_RACK_TARGET')
        deadline = time.monotonic() + float(self.get_parameter('prepare_timeout_s').value)
        rack = None
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            rack = self.fresh_stable_target('rack')
            if rack is not None and self.valid_target(rack):
                break
            rack = None
            time.sleep(0.05)
        if rack is None:
            raise RuntimeError('no fresh stable rack target at rack placement observation pose')

        current = self.current_tcp_transform('before rack-centre placement alignment')
        q = rack.pose.orientation
        quaternion = [float(q.x), float(q.y), float(q.z), float(q.w)]
        norm = math.sqrt(sum(value * value for value in quaternion))
        if not math.isfinite(norm) or norm < 1e-9:
            raise RuntimeError('rack target has an invalid camera orientation')
        # Camera optical -X is image-left.  Keep its projection horizontal so
        # a slightly tilted camera cannot reduce the configured clearance.
        left = rotate_vector_by_quaternion(
            [-1.0, 0.0, 0.0], [value / norm for value in quaternion])
        horizontal_norm = math.hypot(left[0], left[1])
        if horizontal_norm < 1e-6:
            raise RuntimeError('rack image-left direction has no horizontal component')
        left_xy = [left[0] / horizontal_norm, left[1] / horizontal_norm]

        above_centre = PoseStamped()
        above_centre.header.frame_id = self.get_parameter('planning_frame').value
        above_centre.header.stamp = self.get_clock().now().to_msg()
        above_centre.pose.position.x = rack.pose.position.x
        above_centre.pose.position.y = rack.pose.position.y
        above_centre.pose.position.z = rack.pose.position.z + clearance_m
        above_centre.pose.orientation = copy.deepcopy(current.transform.rotation)
        left_place = copy.deepcopy(above_centre)
        left_place.pose.position.x += left_xy[0] * left_offset_m
        left_place.pose.position.y += left_xy[1] * left_offset_m
        if not all(self.valid_tcp_pose(pose) for pose in (above_centre, left_place)):
            raise RuntimeError('rack-centre or rack-left place pose exceeds TCP workspace')

        self.set_state(f'PLACING_{name.upper()}_ALIGNING_ABOVE_RACK_CENTRE')
        if not self.move_pose(above_centre, 0.10, 0.10):
            raise RuntimeError('failed to align TCP above detected rack centre')
        self.set_state(f'PLACING_{name.upper()}_MOVING_LEFT_OF_RACK')
        if not self.move_cartesian(left_place):
            raise RuntimeError('failed to move TCP left of detected rack')
