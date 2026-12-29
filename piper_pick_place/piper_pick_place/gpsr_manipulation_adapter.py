#!/usr/bin/env python3
"""Adapt GPSR pick/place actions to the calibrated AGX PnP actions."""

import asyncio
import math
import threading
import time

import rclpy
from piper_pick_place_interfaces.action import Pick, Place
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from robot_ai_interfaces.action import PickObject, PlaceObject


def pose_is_specified(pose_stamped):
    """Return whether a caller supplied a target rather than a default message."""
    pose = pose_stamped.pose
    position = (
        pose.position.x,
        pose.position.y,
        pose.position.z,
    )
    orientation = (
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    )
    if not all(math.isfinite(value) for value in position + orientation):
        return True
    rotation_is_default = (
        all(abs(value) <= 1e-12 for value in orientation[:3]) and
        (abs(orientation[3]) <= 1e-12 or
         abs(abs(orientation[3]) - 1.0) <= 1e-12)
    )
    return (
        bool(pose_stamped.header.frame_id.strip()) or
        any(abs(value) > 1e-12 for value in position) or
        not rotation_is_default
    )


class GpsrManipulationAdapter(Node):
    """Expose competition interfaces without bypassing calibrated PnP recipes."""

    def __init__(self):
        super().__init__('gpsr_manipulation_adapter')
        self.callback_group = ReentrantCallbackGroup()
        self.state_lock = threading.Lock()
        self.goal_reserved = False
        self.held_object_id = ''
        self.pick_client = ActionClient(
            self, Pick, '/agx_pnp/watch/pick', callback_group=self.callback_group)
        self.place_client = ActionClient(
            self, Place, '/agx_pnp/watch/place', callback_group=self.callback_group)
        self.pick_server = ActionServer(
            self, PickObject, '/manipulation/pick_object',
            execute_callback=self.execute_pick,
            goal_callback=self.accept_pick,
            cancel_callback=self.accept_cancel,
            callback_group=self.callback_group)
        self.place_server = ActionServer(
            self, PlaceObject, '/manipulation/place_object',
            execute_callback=self.execute_place,
            goal_callback=self.accept_place,
            cancel_callback=self.accept_cancel,
            callback_group=self.callback_group)

    def reserve_goal(self):
        """Claim exclusive adapter execution; return False if another goal is active."""
        with self.state_lock:
            if self.goal_reserved:
                return False
            self.goal_reserved = True
            return True

    def release_goal(self):
        """Release the adapter's single-goal reservation."""
        with self.state_lock:
            self.goal_reserved = False

    def accept_pick(self, goal):
        """Accept a non-empty pick request; any supplied object_pose is only advisory."""
        if not goal.object_id.strip():
            self.get_logger().warning('Rejecting pick with an empty object_id')
            return GoalResponse.REJECT
        if pose_is_specified(goal.object_pose):
            self.get_logger().info(
                'PickObject object_pose is advisory; eye-in-hand perception will '
                'reacquire a fresh calibrated target')
        return GoalResponse.ACCEPT if self.reserve_goal() else GoalResponse.REJECT

    def accept_place(self, goal):
        """Reject explicit target poses and mismatched object_ids before reserving."""
        if pose_is_specified(goal.target_pose):
            self.get_logger().warning(
                'Rejecting target_pose: AGX Place uses a calibrated object recipe')
            return GoalResponse.REJECT
        with self.state_lock:
            held_object = self.held_object_id
        requested_object = goal.object_id.strip().lower()
        if requested_object and held_object and requested_object != held_object:
            self.get_logger().warning(
                f'Rejecting place for {requested_object!r}; holding {held_object!r}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT if self.reserve_goal() else GoalResponse.REJECT

    @staticmethod
    def accept_cancel(_goal_handle):
        return CancelResponse.ACCEPT

    @staticmethod
    def pick_result(success, held_object_id='', message=''):
        result = PickObject.Result()
        result.success = success
        result.held_object_id = held_object_id
        result.message = message
        return result

    @staticmethod
    def place_result(success, message=''):
        result = PlaceObject.Result()
        result.success = success
        result.message = message
        return result

    async def await_legacy_result(self, goal_handle, client, legacy_goal, feedback_type):
        """Forward a goal to a PnP action server, relay feedback, and enforce cancel/timeout."""
        if not client.wait_for_server(timeout_sec=5.0):
            return None, 'calibrated AGX PnP action server is unavailable'

        def forward_feedback(message):
            feedback = feedback_type()
            feedback.status = message.feedback.state
            if goal_handle.is_active:
                goal_handle.publish_feedback(feedback)

        legacy_handle = await client.send_goal_async(
            legacy_goal, feedback_callback=forward_feedback)
        if not legacy_handle.accepted:
            return None, 'calibrated AGX PnP action rejected the goal'

        timeout = float(goal_handle.request.timeout_sec)
        deadline = time.monotonic() + timeout if timeout > 0.0 else None
        result_future = legacy_handle.get_result_async()
        while not result_future.done():
            if goal_handle.is_cancel_requested:
                await legacy_handle.cancel_goal_async()
                return None, 'goal cancelled'
            if deadline is not None and time.monotonic() >= deadline:
                await legacy_handle.cancel_goal_async()
                return None, f'goal exceeded timeout_sec={timeout:g}'
            await asyncio.sleep(0.05)
        return result_future.result().result, ''

    async def execute_pick(self, goal_handle):
        """Delegate PickObject to /agx_pnp/watch/pick and track held_object_id."""
        object_id = goal_handle.request.object_id.strip().lower()
        try:
            legacy_goal = Pick.Goal()
            legacy_goal.object_name = object_id
            legacy_result, error = await self.await_legacy_result(
                goal_handle, self.pick_client, legacy_goal, PickObject.Feedback)
            if legacy_result is None:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return self.pick_result(False, message=error)
            if not legacy_result.goal_reached:
                goal_handle.abort()
                return self.pick_result(
                    False, message=legacy_result.reason or legacy_result.failed_step)
            with self.state_lock:
                self.held_object_id = object_id
            goal_handle.succeed()
            return self.pick_result(True, object_id, 'object grasped')
        except Exception as exc:
            self.get_logger().error(f'Pick adapter failed: {exc}')
            goal_handle.abort()
            return self.pick_result(False, message=str(exc))
        finally:
            self.release_goal()

    async def execute_place(self, goal_handle):
        """Delegate PlaceObject to /agx_pnp/watch/place and clear held_object_id."""
        try:
            legacy_result, error = await self.await_legacy_result(
                goal_handle, self.place_client, Place.Goal(), PlaceObject.Feedback)
            if legacy_result is None:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return self.place_result(False, error)
            if not legacy_result.goal_reached:
                goal_handle.abort()
                return self.place_result(
                    False, legacy_result.reason or legacy_result.failed_step)
            with self.state_lock:
                self.held_object_id = ''
            goal_handle.succeed()
            return self.place_result(True, 'object placed using its calibrated recipe')
        except Exception as exc:
            self.get_logger().error(f'Place adapter failed: {exc}')
            goal_handle.abort()
            return self.place_result(False, str(exc))
        finally:
            self.release_goal()


def main(args=None):
    """Run the GPSR manipulation adapter with a multi-threaded executor."""
    rclpy.init(args=args)
    node = GpsrManipulationAdapter()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
