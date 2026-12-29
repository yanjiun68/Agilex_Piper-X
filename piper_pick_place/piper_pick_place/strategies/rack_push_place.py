"""Place rack by aligning the TCP with a fresh rack centre and pushing forward."""
import copy
import math
import time

from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger

from piper_pick_place.motion import rotate_vector_by_quaternion


class RackPushPlaceStrategy:
    """Detection-guided rack push mixin that aligns TCP to a fresh rack centre."""

    def push_detected_rack(self):
        """Reacquire rack centre at preplace, align, close gripper, and push forward."""
        push = self.recipes['rack']['rack_push']
        if not self.reset_observations_client.service_is_ready():
            raise RuntimeError('perception reset service unavailable for rack push')

        # The preplace motion changes the camera view. Only use detections made
        # after the arm has stopped there and the detector has reset.
        time.sleep(float(self.get_parameter('observation_settle_s').value))
        with self.data_lock:
            self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
            self.targets['rack'] = None
            self.target_times['rack'] = 0.0
            self.stable['rack'] = False
        reset = self.wait_future(
            self.reset_observations_client.call_async(Trigger.Request()), 5.0)
        if reset is None or not reset.success:
            raise RuntimeError('failed to reset perception before rack push')
        self.set_state('RACK_PUSH_WAITING_FOR_FRESH_TARGET')
        deadline = time.monotonic() + float(self.get_parameter('prepare_timeout_s').value)
        target = None
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            target = self.fresh_stable_target('rack')
            if target is not None and self.valid_target(target):
                break
            target = None
            time.sleep(0.05)
        if target is None:
            raise RuntimeError('no fresh stable rack centre at preplace')

        current = self.current_tcp_transform('before rack push alignment')
        rotation = current.transform.rotation
        quaternion = [float(rotation.x), float(rotation.y),
                      float(rotation.z), float(rotation.w)]
        norm = math.sqrt(sum(component * component for component in quaternion))
        if not math.isfinite(norm) or norm < 1e-9:
            raise RuntimeError('invalid TCP orientation for rack push')
        axis = [float(value) for value in push['tool_axis_tcp']]
        heading = rotate_vector_by_quaternion(
            axis, [component / norm for component in quaternion])
        heading_norm = math.sqrt(sum(component * component for component in heading))
        if not math.isfinite(heading_norm) or heading_norm < 1e-9:
            raise RuntimeError('invalid TCP forward axis for rack push')
        heading = [component / heading_norm for component in heading]
        if math.hypot(heading[0], heading[1]) < 0.9:
            raise RuntimeError('TCP forward axis is too steep for a horizontal rack push')

        origin = [float(getattr(current.transform.translation, coordinate))
                  for coordinate in 'xyz']
        centre = [float(getattr(target.pose.position, coordinate))
                  for coordinate in 'xyz']
        if not all(math.isfinite(value) for value in origin + centre):
            raise RuntimeError('non-finite TCP or rack centre for rack push')
        delta = [centre[i] - origin[i] for i in range(3)]
        distance_ahead = sum(delta[i] * heading[i] for i in range(3))
        if distance_ahead <= 0.0:
            raise RuntimeError('detected rack centre is behind the TCP forward axis')
        distance = float(push['push_distance_m'])
        # The detected centre is the push starting point. The endpoint is
        # computed from this locked detection, never from a recorded joint pose.
        finish_xyz = [centre[i] + heading[i] * distance for i in range(3)]
        align = PoseStamped()
        align.header.frame_id = self.get_parameter('planning_frame').value
        align.header.stamp = self.get_clock().now().to_msg()
        align.pose.position.x, align.pose.position.y, align.pose.position.z = centre
        align.pose.orientation = copy.deepcopy(rotation)
        finish = copy.deepcopy(align)
        finish.pose.position.x, finish.pose.position.y, finish.pose.position.z = finish_xyz
        if not self.valid_tcp_pose(align) or not self.valid_tcp_pose(finish):
            raise RuntimeError('rack push alignment or finish pose exceeds TCP workspace')

        self.set_state('RACK_PUSH_ALIGNING_WITH_CENTRE')
        if not self.move_pose(align, 0.10, 0.10):
            raise RuntimeError('failed to align TCP with rack centre')
        self.set_state('RACK_PUSH_CLOSING_GRIPPER')
        if not self.command_gripper(float(push['gripper_close_m'])):
            raise RuntimeError('failed to close gripper before rack push')
        self.set_state(f'RACK_PUSH_MOVING_FORWARD_{distance * 100.0:G}CM')
        if not self.move_cartesian(finish):
            raise RuntimeError(f'failed to push rack forward {distance * 100.0:g} cm')
