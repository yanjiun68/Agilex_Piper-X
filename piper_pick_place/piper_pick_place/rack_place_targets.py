#!/usr/bin/env python3
"""Publish three rack-relative Place target TFs from one corner observation."""
import math

import rclpy
from piper_pick_place_interfaces.msg import RackCorners
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster


SLOT_OFFSETS_M = {
    # (source corner, image-right metres, image-down metres)
    'left_top': ('left_top', 0.05, 0.02),
    'left_down': ('left_down', 0.05, -0.05),
    'right_down': ('right_down', -0.05, -0.05),
}


def _xyz(point):
    values = (float(point.x), float(point.y), float(point.z))
    if not all(math.isfinite(value) for value in values):
        raise ValueError('rack corner coordinates must be finite')
    return values


def _subtract(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def _length(vector):
    return math.sqrt(sum(value * value for value in vector))


def _unit(vector):
    length = _length(vector)
    if length < 1e-6:
        raise ValueError('rack edge is too short')
    return tuple(value / length for value in vector)


def compute_place_targets(corners, offsets=SLOT_OFFSETS_M):
    """Return slot xyz in the corner message frame, using the rack rim axes."""
    points = {name: _xyz(getattr(corners, name)) for name in
              ('left_top', 'right_top', 'left_down', 'right_down')}
    lt, rt = points['left_top'], points['right_top']
    ld, rd = points['left_down'], points['right_down']
    top_right, bottom_right = _subtract(rt, lt), _subtract(rd, ld)
    left_down, right_down = _subtract(ld, lt), _subtract(rd, rt)
    width = min(_length(top_right), _length(bottom_right))
    depth = min(_length(left_down), _length(right_down))
    if width < 0.11 or depth < 0.08:
        raise ValueError('rack rim is smaller than the configured Place offsets')
    if (sum(a * b for a, b in zip(_unit(top_right), _unit(bottom_right))) < 0.5 or
            sum(a * b for a, b in zip(_unit(left_down), _unit(right_down))) < 0.5):
        raise ValueError('rack corners have inconsistent edge directions')
    image_right = _unit(tuple(top_right[i] + bottom_right[i] for i in range(3)))
    image_down = _unit(tuple(left_down[i] + right_down[i] for i in range(3)))
    if abs(sum(image_right[i] * image_down[i] for i in range(3))) > 0.95:
        raise ValueError('rack rim axes are nearly parallel')
    result = {}
    for slot, (corner, right_m, down_m) in offsets.items():
        if not all(math.isfinite(float(value)) for value in (right_m, down_m)):
            raise ValueError(f'{slot} offset must be finite')
        origin = points[corner]
        result[slot] = tuple(origin[i] + right_m * image_right[i] +
                             down_m * image_down[i] for i in range(3))
    return result


class RackPlaceTargets(Node):
    """Subscribe to RackCorners and broadcast three derived Place slot TF frames."""

    def __init__(self):
        super().__init__('agx_pnp_rack_place_targets')
        self.declare_parameter('corner_topic', '/agx_pnp/rack/corners')
        self.declare_parameter('frame_prefix', 'place')
        self.declare_parameter('max_age_s', 2.0)
        self.declare_parameter('publish_continuously', True)
        for slot, (_, right_m, down_m) in SLOT_OFFSETS_M.items():
            self.declare_parameter(f'{slot}_right_m', right_m)
            self.declare_parameter(f'{slot}_down_m', down_m)
        self.frame_prefix = str(self.get_parameter('frame_prefix').value).strip().strip('/')
        self.max_age_s = float(self.get_parameter('max_age_s').value)
        if not self.frame_prefix or not 0 < self.max_age_s <= 10.0:
            raise ValueError('invalid rack Place target parameters')
        self.offsets = {}
        for slot, (corner, _, _) in SLOT_OFFSETS_M.items():
            right_m = float(self.get_parameter(f'{slot}_right_m').value)
            down_m = float(self.get_parameter(f'{slot}_down_m').value)
            if not all(math.isfinite(v) and abs(v) <= 0.30 for v in (right_m, down_m)):
                raise ValueError(f'{slot} offsets must be finite and within 30 cm')
            self.offsets[slot] = (corner, right_m, down_m)
        self.last_stamp_ns = 0
        self.broadcaster = TransformBroadcaster(self)
        self.latest_corners = None
        self.create_service(Trigger, '/agx_pnp/rack/publish_place_targets', self.publish_targets)
        self.create_subscription(RackCorners,
                                 self.get_parameter('corner_topic').value,
                                 self.on_corners, 10)

    def on_corners(self, corners):
        """Cache the latest RackCorners message and optionally republish slot TFs."""
        self.latest_corners = corners
        if self.get_parameter('publish_continuously').value:
            self.send_targets(corners, require_new=True)

    def publish_targets(self, _, response):
        """Trigger service callback: rebroadcast slot TFs from the latest valid corners."""
        if self.latest_corners is not None:
            response.success = self.send_targets(self.latest_corners, require_new=False)
        response.message = ('Published rack place target transforms' if response.success else
                            'No recent valid rack corners. Enable detection and check the camera.')
        return response

    def send_targets(self, corners, *, require_new):
        """Validate message age/freshness, compute slot positions, and broadcast TFs."""
        stamp_ns = corners.header.stamp.sec * 1_000_000_000 + corners.header.stamp.nanosec
        now_ns = self.get_clock().now().nanoseconds
        if (not corners.header.frame_id or (require_new and stamp_ns <= self.last_stamp_ns) or
                stamp_ns <= 0 or now_ns - stamp_ns > self.max_age_s * 1e9 or
                stamp_ns - now_ns > 0.5e9):
            return False
        try:
            targets = compute_place_targets(corners, self.offsets)
        except ValueError as exc:
            self.get_logger().warn(f'rack Place targets skipped: {exc}',
                                   throttle_duration_sec=2.0)
            return False
        transforms = []
        for slot, xyz in targets.items():
            transform = TransformStamped()
            transform.header = corners.header
            transform.child_frame_id = f'{self.frame_prefix}_{slot}'
            transform.transform.translation.x = xyz[0]
            transform.transform.translation.y = xyz[1]
            transform.transform.translation.z = xyz[2]
            transform.transform.rotation.w = 1.0
            transforms.append(transform)
        self.broadcaster.sendTransform(transforms)
        self.last_stamp_ns = stamp_ns
        return True


def main(args=None):
    """Spin the rack Place target TF broadcaster node."""
    rclpy.init(args=args)
    node = RackPlaceTargets()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
