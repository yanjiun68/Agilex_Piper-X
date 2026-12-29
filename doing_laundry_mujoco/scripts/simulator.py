#!/usr/bin/env python3
"""Expose MuJoCo position actuators through ROS 2."""
import math
import time
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TransformStamped
import mujoco
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import JointState, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster
from std_srvs.srv import Trigger


class Simulator(Node):
    def __init__(self):
        super().__init__('simulator')
        world = self.declare_parameter('world', 'doing_laundry_mujoco').value
        if world not in ('doing_laundry_mujoco', 'serving_breakfast_mujoco'):
            raise ValueError(f'Unknown world: {world}')
        share = Path(get_package_share_directory('doing_laundry_mujoco'))
        spec = mujoco.MjSpec.from_file(str(share / f'{world}.xml'))
        # Compensate the robot's own weight in its position controller.
        # Compile with compensation enabled and leave object gravity unchanged.
        arm_bodies_to_configure = [spec.body('piper/arm_base_link')]
        while arm_bodies_to_configure:
            body = arm_bodies_to_configure.pop()
            body.gravcomp = 1.
            arm_bodies_to_configure.extend(body.bodies)
        self.model = spec.compile()
        arm_root = self.model.body('piper/arm_base_link').id
        arm_bodies = {arm_root}
        for body_id in range(arm_root + 1, self.model.nbody):
            if self.model.body_parentid[body_id] in arm_bodies:
                arm_bodies.add(body_id)
        self.arm_geom_ids = np.flatnonzero(np.isin(self.model.geom_bodyid, list(arm_bodies)))
        self.data = mujoco.MjData(self.model)
        self.names = [f'joint{i}' for i in range(1, 7)] + [
            'gripper_joint1', 'gripper_joint2']
        self.joint_ranges = np.array([self.model.joint(name).range for name in self.names])
        self.ctrl = {name: self.model.actuator(f'hold/{name}').id for name in self.names}
        self.pending = False
        self.motion = None
        self.viewer = None
        if self.declare_parameter('viewer', True).value:
            from mujoco.viewer import launch_passive
            self.viewer = launch_passive(self.model, self.data)
        self.states = self.create_publisher(JointState, 'joint_states', 10)
        self.create_service(Trigger, 'reset', self.reset)
        self.action = ActionServer(
            self, FollowJointTrajectory, 'follow_joint_trajectory',
            execute_callback=self.execute, goal_callback=self.accept,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
        )
        # Yield to ROS between short batches even when fabric contacts are expensive.
        self.step_batch = max(1, round(.005 / self.model.opt.timestep))
        self.create_timer(.005, self.tick)
        mujoco.mj_forward(self.model, self.data)
        self.last_joint_header = None
        self.depth_renderer = None
        if self.declare_parameter('enable_octomap', True).value:
            self.start_depth_camera()

    def start_depth_camera(self):
        width, height = 320, 240
        self.depth_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.depth_renderer.enable_depth_rendering()
        camera = self.model.camera('overhead')
        focal = height / (2 * math.tan(math.radians(camera.fovy[0]) / 2))
        rows, columns = np.indices((height, width), dtype=np.float32)
        self.depth_x = (columns + .5 - width / 2) / focal
        self.depth_y = (rows + .5 - height / 2) / focal

        pose = TransformStamped(header=self.make_header(), child_frame_id='piper_mujoco_overhead_optical')
        pose.header.frame_id = 'world'
        position = self.data.cam_xpos[camera.id]
        pose.transform.translation.x, pose.transform.translation.y, pose.transform.translation.z = (
            map(float, position)
        )
        # MuJoCo looks along -Z with +Y up. ROS optical axes are +Z
        # forward and +Y down.
        rotation = self.data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1., -1., -1.])
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation.ravel())
        orientation = pose.transform.rotation
        orientation.w, orientation.x, orientation.y, orientation.z = map(float, quaternion)
        self.depth_tf = StaticTransformBroadcaster(self)
        self.depth_tf.sendTransform(pose)
        self.depth_frame = pose.child_frame_id
        self.depth_points = self.create_publisher(PointCloud2, 'overhead/points', 2)
        self.depth_timer = self.create_timer(.5, self.publish_depth)

    def publish_depth(self):
        renderer = self.depth_renderer
        renderer.update_scene(self.data, camera='overhead')
        depth = renderer.render()
        # Identify hits on the actual simulated arm, including its visual meshes.
        # Keep occluded pixels masked so rays never clear space behind the arm.
        renderer.enable_segmentation_rendering()
        try:
            labels = renderer.render()
        finally:
            renderer.enable_depth_rendering()
        arm_pixels = (
            (labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            & np.isin(labels[..., 0], self.arm_geom_ids)
        )
        valid = np.isfinite(depth) & (depth > .05) & (depth < 2.3) & ~arm_pixels
        xyz = np.column_stack((self.depth_x[valid] * depth[valid],
                               self.depth_y[valid] * depth[valid],
                               depth[valid])).astype('<f4')
        # Use the last joint state stamp so MoveIt can resolve self-filter TF.
        header = self.last_joint_header
        if header is None:
            return
        cloud_header = self.make_header()
        cloud_header.stamp = header.stamp
        cloud_header.frame_id = self.depth_frame
        self.depth_points.publish(PointCloud2(
            header=cloud_header, height=1, width=len(xyz),
            fields=[PointField(name=axis, offset=4 * index,
                               datatype=PointField.FLOAT32, count=1)
                    for index, axis in enumerate('xyz')],
            point_step=12, row_step=12 * len(xyz), is_dense=True, data=xyz.tobytes(),
        ))

    def accept(self, request):
        trajectory = request.trajectory
        names = list(trajectory.joint_names)
        if (self.pending or not names or len(set(names)) != len(names)
                or not set(names) <= self.ctrl.keys() or not trajectory.points
                or request.multi_dof_trajectory.points
                or trajectory.header.stamp.sec or trajectory.header.stamp.nanosec):
            self.get_logger().warning('Rejected trajectory with unsupported joints, timing or an active goal')
            return GoalResponse.REJECT
        previous = -1.0
        for point in trajectory.points:
            duration = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            if (duration < 0 or duration <= previous or len(point.positions) != len(names)
                    or point.effort):
                return GoalResponse.REJECT
            if any(vector and (len(vector) != len(names)
                               or not all(map(math.isfinite, vector)))
                   for vector in (point.velocities, point.accelerations)):
                return GoalResponse.REJECT
            for name, position in zip(names, point.positions):
                low, high = self.model.joint(name).range
                if not math.isfinite(position) or not low - 1e-7 <= position <= high + 1e-7:
                    self.get_logger().warning(f'Rejected {name} target {position} outside [{low}, {high}]')
                    return GoalResponse.REJECT
            previous = duration
        # Keep both controls consistent with the simulated finger coupling.
        fingers = ['gripper_joint1', 'gripper_joint2']
        if any(name in names for name in fingers):
            if not all(name in names for name in fingers):
                return GoalResponse.REJECT
            if any(abs(sum(point.positions[names.index(name)] for name in fingers)) > 1e-6
                   for point in trajectory.points):
                return GoalResponse.REJECT
        self.pending = True
        return GoalResponse.ACCEPT

    async def execute(self, goal):
        trajectory = goal.request.trajectory
        indices = [self.ctrl[name] for name in trajectory.joint_names]
        times = [0.] + [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                       for p in trajectory.points]
        values = np.vstack([self.data.ctrl[indices], *[p.positions for p in trajectory.points]])
        if times[1] == 0.:
            times = times[1:]
            values = values[1:]
        future = Future()
        self.motion = (goal, indices, self.data.time, times, values, future)
        self.next_feedback_at = time.monotonic()
        self.next_progress_at = self.next_feedback_at + 5.
        self.get_logger().info(
            f'Executing {len(trajectory.points)} waypoints over {times[-1]:.2f} simulation seconds'
        )
        return await future

    def finish(self, status, code=0, detail=''):
        goal, *_, future = self.motion
        getattr(goal, status)()
        self.motion = None
        self.pending = False
        if detail:
            self.get_logger().warning(detail)
        elif status == 'succeed':
            self.get_logger().info('Trajectory completed')
        else:
            self.get_logger().info('Trajectory canceled')
        future.set_result(FollowJointTrajectory.Result(error_code=code, error_string=detail))

    def reset(self, _, response):
        if self.pending and self.motion is None:
            response.message = 'Goal is starting. Retry reset.'
            return response
        if self.motion:
            self.finish('abort', -1, 'Simulation reset')
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        response.success = True
        response.message = 'World restored to its initial state'
        return response

    def tick(self):
        for _ in range(self.step_batch):
            if self.motion:
                goal, indices, start, times, values, _ = self.motion
                elapsed = self.data.time - start
                if goal.is_cancel_requested:
                    self.finish('canceled')
                else:
                    self.data.ctrl[indices] = [np.interp(elapsed, times, column)
                                               for column in values.T]
                    if elapsed >= times[-1]:
                        actual = np.array([self.data.joint(name).qpos[0]
                                           for name in goal.request.trajectory.joint_names])
                        errors = np.abs(actual - values[-1])
                        if np.all(errors <= .01):
                            self.finish('succeed')
                        elif elapsed > times[-1] + 1.:
                            worst = int(np.argmax(errors))
                            joint = goal.request.trajectory.joint_names[worst]
                            self.finish('abort', -5,
                                        f'Final position missed tolerance on {joint} '
                                        f'(error {errors[worst]:.4f})')
            mujoco.mj_step(self.model, self.data)
        # Soft MuJoCo stops can deflect slightly under load. Report the
        # bounded configuration expected by the URDF and MoveIt.
        positions = [self.data.joint(name).qpos[0] for name in self.names]
        positions = np.clip(positions, self.joint_ranges[:, 0], self.joint_ranges[:, 1])
        self.last_joint_header = self.make_header()
        self.states.publish(JointState(
            header=self.last_joint_header, name=self.names,
            position=positions.tolist(),
            velocity=[float(self.data.joint(name).qvel[0]) for name in self.names],
        ))
        if self.motion:
            self.publish_motion_progress()
        if self.viewer and self.viewer.is_running():
            self.viewer.sync()

    def publish_motion_progress(self):
        now = time.monotonic()
        goal, indices, start, times, _, _ = self.motion
        elapsed = self.data.time - start
        if now >= self.next_feedback_at:
            self.next_feedback_at = now + .2
            names = list(goal.request.trajectory.joint_names)
            feedback = FollowJointTrajectory.Feedback(
                header=self.last_joint_header, joint_names=names)
            feedback.actual.positions = [float(self.data.joint(name).qpos[0]) for name in names]
            feedback.desired.positions = self.data.ctrl[indices].tolist()
            feedback.error.positions = [
                desired - actual for desired, actual in
                zip(feedback.desired.positions, feedback.actual.positions)
            ]
            goal.publish_feedback(feedback)
        if now >= self.next_progress_at:
            self.next_progress_at = now + 5.
            self.get_logger().info(
                f'Trajectory progress {min(elapsed, times[-1]):.2f}/{times[-1]:.2f} simulation seconds'
            )

    def make_header(self):
        from std_msgs.msg import Header
        return Header(stamp=self.get_clock().now().to_msg())


def main():
    rclpy.init()
    node = None
    try:
        node = Simulator()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node:
            if node.viewer:
                node.viewer.close()
            if node.depth_renderer:
                node.depth_renderer.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
