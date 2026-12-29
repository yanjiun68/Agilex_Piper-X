#!/usr/bin/env python3
"""Small Action-protocol utilities for ROS 2 Humble, whose CLI lacks `action cancel`."""
import argparse

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from piper_serve_interfaces.action import (GraspTowel, ReleaseGripper,
                                              WipeTable)


def main(args=None):
    """Cancel all active goals for one wipe-table action; returns 0 on accept, 1 on miss/timeout, 2 if unavailable."""
    parser = argparse.ArgumentParser(
        description='Cancel all active AGX wipe-table goals of one action type.')
    parser.add_argument('action', choices=('grasp', 'wipe', 'release'))
    parsed = parser.parse_args(args=args)
    action_types = {
        'grasp': GraspTowel,
        'wipe': WipeTable,
        'release': ReleaseGripper,
    }
    action_name = f'/agx_wipe_table/{parsed.action}'

    # Initialize without CLI args so argparse's positional action argument is not passed to rclpy.
    rclpy.init(args=None)
    node = Node('agx_wipe_table_action_canceller')
    client = ActionClient(node, action_types[parsed.action], action_name)
    try:
        if not client.wait_for_server(timeout_sec=5.0):
            node.get_logger().error(f'action server unavailable: {action_name}')
            return 2
        future = client.cancel_all_goals_async()
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        response = future.result()
        if response is None:
            node.get_logger().error('cancel request timed out')
            return 1
        count = len(response.goals_canceling)
        if count:
            node.get_logger().info(f'cancel requested for {count} {parsed.action} goal(s)')
            return 0
        node.get_logger().warn(f'no active {parsed.action} goal accepted cancellation')
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
