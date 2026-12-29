"""Tabletop top-down strategy; all grasp geometry must be calibrated."""
import copy

from geometry_msgs.msg import PoseStamped


class TopDownStrategy:
    """Vertical top-down strategy: pregrasp, above-target hover, Cartesian descent, grasp, lift."""

    def run_top_down_grasp(self):
        """Execute the calibrated top-down grasp sequence for self.locked_object."""
        # 通用顶抓：在目标正上方停住，再垂直下探、夹紧并抬升。
        try:
            name = self.locked_object
            recipe = self.recipes[name]
            path = recipe['path']
            target = self.locked_target
            if target is None or not self.valid_target(target):
                raise RuntimeError('no valid locked tabletop target')
            grasp = PoseStamped()
            grasp.header = copy.deepcopy(target.header)
            grasp.pose.position = copy.deepcopy(target.pose.position)
            # 目标中心不一定等于夹爪应到的位置；grasp_offset_z_m 是每个物体标定的 Z 偏移。
            grasp.pose.position.z -= float(path['grasp_offset_z_m'])
            q = path['orientation_xyzw']
            grasp.pose.orientation.x, grasp.pose.orientation.y = map(float, q[:2])
            grasp.pose.orientation.z, grasp.pose.orientation.w = map(float, q[2:])
            above = copy.deepcopy(grasp)
            # above / grasp / lifted 是同一竖直线上的三个安全关键点。
            above.pose.position.z += float(path['preapproach_clearance_m'])
            lifted = copy.deepcopy(grasp)
            lifted.pose.position.z += float(path['lift_distance_m'])
            if not all(self.valid_tcp_pose(pose) for pose in (above, grasp, lifted)):
                raise RuntimeError('tabletop approach/grasp/lift exceeds TCP workspace')
            self.set_state(f'{name.upper()}_MOVING_TO_PREGRASP')
            if not self.move_joints(recipe['poses']['pregrasp_joint_positions'],
                                    f'restaurant_{name}_pregrasp'):
                raise RuntimeError('failed to reach tabletop pregrasp')
            if not self.command_gripper(float(recipe['gripper']['open_m'])):
                raise RuntimeError('failed to open gripper')
            if not self.move_pose(above, 0.10, 0.10):
                raise RuntimeError('failed to reach above-target pose')
            self.set_state(f'{name.upper()}_DESCENDING')
            # 从上方到抓取点用笛卡尔直线，确保夹爪垂直落下而非绕路。
            if not self.move_cartesian(grasp):
                raise RuntimeError('failed top-down descent')
            if not self.command_gripper(float(recipe['gripper']['grasp_m'])):
                raise RuntimeError('failed to grasp')
            self.set_state(f'{name.upper()}_LIFTING')
            if not self.move_cartesian(lifted):
                raise RuntimeError('failed tabletop lift')
            if not self.move_joints(self.watch_positions, f'restaurant_{name}_holding_watch'):
                raise RuntimeError('failed holding return')
            self.stage = 'HOLDING'
            completion_state = f'HOLDING_{name.upper()}_AT_WATCH'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(self.stage, completion_state)
