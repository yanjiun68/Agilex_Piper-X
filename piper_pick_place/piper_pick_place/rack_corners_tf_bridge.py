#!/usr/bin/env python3
"""Transform detected rack corners into the arm base frame."""
from copy import deepcopy

from piper_pick_place_interfaces.msg import RackCorners
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener


CORNER_NAMES = ('left_top', 'right_top', 'left_down', 'right_down')


class RackCornerTFBridge(Node):
    """Publish detected rack corners expressed in arm_base_link."""

    def __init__(self):
        super().__init__('rack_corner_tfbridge')
        self.observation_topic = '/agx_pnp/rack/corners'
        self.publisher = self.create_publisher(RackCorners, 'rack_corner/arm_base_link', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(RackCorners, self.observation_topic, self.execute, 10)
        self.arm_frame = 'arm_base_link'

    def transform_rackcorners(self, corners, target_frame,
                              timeout=Duration(seconds=0.5)) -> RackCorners:
        """Transform all four corners at capture time, preserving detection data."""
        converted_corners = deepcopy(corners)
        if corners.header.frame_id == target_frame:
            return converted_corners

        transform = self.tf_buffer.lookup_transform(
            target_frame, corners.header.frame_id,
            Time.from_msg(corners.header.stamp), timeout=timeout)
        converted_corners.header.frame_id = target_frame
        for name in CORNER_NAMES:
            point = PointStamped()
            point.header = corners.header
            point.point = getattr(corners, name)
            setattr(converted_corners, name, do_transform_point(point, transform).point)
        return converted_corners

    def execute(self, corners):
        """Subscription callback: transform incoming RackCorners and republish."""
        try:
            converted_corners = self.transform_rackcorners(corners, self.arm_frame)
        except TransformException as exc:
            self.get_logger().warning(f'Rack corners transform failed: {exc}')
            return
        self.publisher.publish(converted_corners)


def main(args=None):
    """Spin the RackCornerTFBridge node with a two-thread executor."""
    rclpy.init(args=args)
    node = RackCornerTFBridge()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
