"""Move to a recorded view after receiving live camera and arm feedback."""
import math
import time

from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectoryPoint


ARM_JOINTS = [f'joint{i}' for i in range(1, 7)]


class ViewStartup(Node):
    def __init__(self):
        super().__init__('view_startup')
        defaults = {
            'camera_color_topic': '/arm_camera/arm_camera/color/image_raw',
            'camera_depth_topic': '/arm_camera/arm_camera/aligned_depth_to_color/image_raw',
            'joint_state_topic': '/feedback/joint_states',
            'arm_group': 'arm',
            'arm_positions': [float('nan')] * 6,
            'state_name': 'watch_front',
            'readiness_timeout_s': 60.0,
            'planning_time_s': 5.0,
            'velocity_scale': 0.1,
            'acceleration_scale': 0.1,
            'move_gripper': False,
            'gripper_position': 0.0,
            'gripper_motion_s': 2.0,
            'ready_topic': '',
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        positions = self.value('arm_positions')
        if len(positions) != len(ARM_JOINTS) or not all(map(math.isfinite, positions)):
            raise ValueError('Startup view must define six finite joint positions in radians')
        timeout = self.value('readiness_timeout_s')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('readiness_timeout_s must be positive')
        self.last_seen = {}
        for name in ('camera_color_topic', 'camera_depth_topic'):
            topic = self.value(name)
            self.create_subscription(
                Image, topic, lambda msg, key=name: self.on_image(key, msg),
                qos_profile_sensor_data,
            )
        self.create_subscription(
            JointState, self.value('joint_state_topic'), self.on_joints, qos_profile_sensor_data,
        )
        self.move_client = ActionClient(self, MoveGroup, '/move_action')
        self.gripper_client = (
            ActionClient(self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')
            if self.value('move_gripper') else None
        )
        self.ready_pub = None
        if self.value('ready_topic'):
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.ready_pub = self.create_publisher(Bool, self.value('ready_topic'), qos)
            self.ready_pub.publish(Bool(data=False))

    def value(self, name):
        return self.get_parameter(name).value

    def on_image(self, key, msg):
        if msg.width and msg.height and msg.data:
            self.last_seen[key] = time.monotonic()

    def on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions and math.isfinite(positions[name]) for name in ARM_JOINTS):
            self.last_seen['joint_state_topic'] = time.monotonic()

    def missing_inputs(self):
        now = time.monotonic()
        missing = [self.value(name) for name in
                   ('camera_color_topic', 'camera_depth_topic', 'joint_state_topic')
                   if now - self.last_seen.get(name, -math.inf) > 2.]
        if not self.move_client.server_is_ready():
            missing.append('/move_action')
        if self.gripper_client and not self.gripper_client.server_is_ready():
            missing.append('/gripper_controller/follow_joint_trajectory')
        return missing

    def await_inputs(self):
        deadline = time.monotonic() + self.value('readiness_timeout_s')
        self.get_logger().info('Waiting for live RGB, aligned depth, arm feedback and MoveIt')
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.1)
            if not self.missing_inputs():
                return True
        missing = ', '.join(self.missing_inputs())
        self.get_logger().error(f'Startup motion skipped. Missing inputs: {missing}')
        return False

    def send(self, client, goal, timeout, success_code):
        pending = client.send_goal_async(goal)
        # The acceptance callback cancels a goal that arrives after this wait expires.
        expired = False

        def cancel_late(future):
            if expired and future.result().accepted:
                future.result().cancel_goal_async()

        pending.add_done_callback(cancel_late)
        rclpy.spin_until_future_complete(self, pending, timeout_sec=5.)
        if not pending.done():
            expired = True
            self.get_logger().error('View goal acceptance timed out')
            rclpy.spin_until_future_complete(self, pending, timeout_sec=2.)
            return False
        handle = pending.result()
        if not handle.accepted:
            self.get_logger().error('View goal was rejected')
            return False
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result, timeout_sec=timeout)
        if not result.done():
            cancellation = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancellation, timeout_sec=3.)
            self.get_logger().error('View motion timed out and cancellation was requested')
            return False
        error = result.result().result.error_code
        code = error if isinstance(error, int) else error.val
        if code != success_code:
            self.get_logger().error(f'View motion returned error code {code}')
        return code == success_code

    def run(self):
        if not self.await_inputs():
            return False
        target = MoveGroup.Goal()
        request = target.request
        request.group_name = self.value('arm_group')
        request.num_planning_attempts = 5
        request.allowed_planning_time = self.value('planning_time_s')
        request.max_velocity_scaling_factor = self.value('velocity_scale')
        request.max_acceleration_scaling_factor = self.value('acceleration_scale')
        request.start_state.is_diff = True
        request.goal_constraints = [Constraints(
            name=self.value('state_name'),
            joint_constraints=[
                JointConstraint(joint_name=name, position=position, weight=1.,
                                tolerance_above=.01, tolerance_below=.01)
                for name, position in zip(ARM_JOINTS, self.value('arm_positions'))
            ],
        )]
        target.planning_options.plan_only = False
        self.get_logger().info(f'Camera and arm ready. Moving to {self.value("state_name")}')
        if not self.send(self.move_client, target, 60., MoveItErrorCodes.SUCCESS):
            return False
        if self.gripper_client:
            gripper = FollowJointTrajectory.Goal()
            gripper.trajectory.joint_names = ['gripper']
            point = JointTrajectoryPoint(positions=[self.value('gripper_position')])
            seconds = self.value('gripper_motion_s')
            point.time_from_start.sec = int(seconds)
            point.time_from_start.nanosec = int(seconds % 1 * 1e9)
            gripper.trajectory.points = [point]
            if not self.send(self.gripper_client, gripper, seconds + 5., 0):
                return False
        self.get_logger().info(f'Reached startup view: {self.value("state_name")}')
        if self.ready_pub:
            # Keep the transient-local publisher alive for legacy coordinators.
            self.ready_pub.publish(Bool(data=True))
            rclpy.spin(self)
        return True


def main():
    rclpy.init()
    node = None
    try:
        node = ViewStartup()
        return 0 if node.run() else 1
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        return 1
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
