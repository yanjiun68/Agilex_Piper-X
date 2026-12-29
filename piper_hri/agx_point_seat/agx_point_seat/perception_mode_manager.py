#!/usr/bin/env python3
"""Select one HRIC perception model and relay its debug image."""

import rclpy
from piper_hri_interfaces.msg import TargetSelection
from piper_hri_interfaces.srv import SelectTarget
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger


class PerceptionModeManager(Node):
    """Default to chair detection; switch once to bag-handle detection."""

    def __init__(self):
        super().__init__('agx_hric_perception_mode_manager')
        mode_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mode = 'chair'
        self.mode_pub = self.create_publisher(
            String, '/agx_hric/perception_mode', mode_qos)
        self.selection_pub = self.create_publisher(
            TargetSelection, '/agx_hric/target_selection', mode_qos)
        self.debug_pub = self.create_publisher(Image, '/agx_hric/debug_image', 2)
        self.create_subscription(
            Image, '/agx_point_seat/debug_image', self.on_chair_debug, 2)
        self.create_subscription(
            Image, '/agx_carry_luggage/debug_image', self.on_bag_debug, 2)
        self.create_service(Trigger, '/agx_hric/detect_handler', self.detect_handler)
        self.create_service(
            SelectTarget, '/agx_hric/select_target', self.select_target)
        self.selection_id = 0
        self.publish_mode()

    def publish_mode(self):
        """Publish the latched active perception mode."""
        self.mode_pub.publish(String(data=self.mode))
        self.get_logger().info(f'Perception mode: {self.mode}')

    def on_chair_debug(self, image):
        """Relay chair detector debug frames while chair mode is active."""
        if self.mode == 'chair':
            self.debug_pub.publish(image)

    def on_bag_debug(self, image):
        """Relay bag detector debug frames while bag_handler mode is active."""
        if self.mode == 'bag_handler':
            self.debug_pub.publish(image)

    def detect_handler(self, _request, response):
        """Switch perception from chair detection to bag-handle detection."""
        if self.mode == 'bag_handler':
            response.success = True
            response.message = 'bag-handler detection is already active'
            return response
        self.mode = 'bag_handler'
        self.publish_mode()
        response.success = True
        response.message = 'switched from chair detection to bag-handler detection'
        return response

    def select_target(self, request, response):
        """Start a fresh target-locking cycle without waiting for perception."""
        target_kind = request.target_kind.strip().lower()
        target_modes = {'chair': 'chair', 'bag_handle': 'bag_handler'}
        mode = target_modes.get(target_kind)
        if mode is None:
            response.success = False
            response.message = 'target_kind must be "chair" or "bag_handle"'
            response.target_kind = target_kind
            response.selection_id = self.selection_id
            response.auto_prepare = False
            return response
        self.mode = mode
        self.publish_mode()
        self.selection_id += 1
        selection = TargetSelection()
        selection.stamp = self.get_clock().now().to_msg()
        selection.selection_id = self.selection_id
        selection.target_kind = target_kind
        self.selection_pub.publish(selection)
        response.success = True
        response.message = (
            f'{target_kind.upper()}_SELECTED; waiting for a fresh stable locked target')
        response.target_kind = target_kind
        response.selection_id = self.selection_id
        # Moving to a task-specific observation pose is not implemented here;
        # reporting false keeps the service contract honest.
        response.auto_prepare = False
        return response

def main(args=None):
    """Spin the perception mode manager node."""
    rclpy.init(args=args)
    node = PerceptionModeManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
