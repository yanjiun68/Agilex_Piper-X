"""供 workflow 使用的机械臂控制接口。"""
from dataclasses import dataclass
from typing import Callable


@dataclass
class MotionController:
    """统一封装关节运动、笛卡尔运动、夹爪和位姿校验。

    实际 MoveIt 实现目前仍在 ``motion.py``；这里让 workflow 不直接依赖 ROS Node。
    """
    # 这些函数由 workflow node 注入，方便替换实现和单元测试。
    move_joints_fn: Callable
    move_pose_fn: Callable
    move_cartesian_fn: Callable
    command_gripper_fn: Callable
    current_tcp_transform_fn: Callable
    valid_target_fn: Callable
    valid_tcp_pose_fn: Callable
    bounds_message_fn: Callable

    def move_joints(self, positions, label):
        return self.move_joints_fn(positions, label)

    def move_pose(self, pose, orientation_tolerance, tool_roll_tolerance):
        return self.move_pose_fn(pose, orientation_tolerance, tool_roll_tolerance)

    def move_cartesian(self, pose):
        return self.move_cartesian_fn(pose)

    def command_gripper(self, width):
        return self.command_gripper_fn(width)

    def current_tcp_transform(self, context):
        return self.current_tcp_transform_fn(context)

    def valid_target(self, pose):
        return self.valid_target_fn(pose)

    def valid_tcp_pose(self, pose):
        return self.valid_tcp_pose_fn(pose)

    def bounds_message(self, label, pose, minimum, maximum):
        return self.bounds_message_fn(label, pose, minimum, maximum)
