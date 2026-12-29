"""Calibrated centre-directed Cartesian grasp strategy."""
import copy
import math

from geometry_msgs.msg import PoseStamped


class CenterApproachStrategy:
    """Move from a recorded pregrasp pose a fixed distance toward a target."""

    def run_center_approach(self):
        """Move to pregrasp, close to pregrasp_gripper_m, advance toward target, and grasp."""
        try:
            name = self.locked_object
            recipe = self.recipes[name]
            target = self.camera_right_offset_target(name, self.locked_target)
            if target is None or not self.valid_target(target):
                raise RuntimeError(f'locked {name} target is invalid')
            poses = recipe['poses']
            pregrasp_name = str(poses.get('pregrasp_name', f'{name}_pregrasp'))
            self.set_state(f'{name.upper()}_MOVING_TO_{pregrasp_name.upper()}')
            if not self.move_joints(
                    poses['pregrasp_joint_positions'],
                    f'pnp_{name}_{pregrasp_name}'):
                raise RuntimeError(f'failed to move to {pregrasp_name}')
            self.set_state(f'{name.upper()}_CLOSING_GRIPPER_AT_{pregrasp_name.upper()}')
            if not self.command_gripper(float(poses['pregrasp_gripper_m'])):
                raise RuntimeError(f'failed to close gripper at {pregrasp_name}')

            transform = self.current_tcp_transform(f'at {pregrasp_name}')
            current = [transform.transform.translation.x, transform.transform.translation.y,
                       transform.transform.translation.z]
            target_xyz = [target.pose.position.x, target.pose.position.y,
                          target.pose.position.z]
            direction = [target_xyz[i] - current[i] for i in range(3)]
            length = math.sqrt(sum(value * value for value in direction))
            if length < 1e-6:
                raise RuntimeError(f'locked {name} target is coincident with TCP')
            direction = [value / length for value in direction]
            approach_m = float(recipe['path']['advance_distance_m'])
            destination = PoseStamped()
            destination.header.frame_id = self.get_parameter('planning_frame').value
            destination.header.stamp = self.get_clock().now().to_msg()
            destination.pose.position.x = current[0] + direction[0] * approach_m
            destination.pose.position.y = current[1] + direction[1] * approach_m
            destination.pose.position.z = current[2] + direction[2] * approach_m
            destination.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    f'{name} centre approach', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'{name.upper()}_ADVANCING_TO_CENTRE_{approach_m * 100.0:G}CM')
            if not self.move_cartesian(destination):
                raise RuntimeError(
                    f'failed {approach_m * 100.0:G} cm {name} centre approach')
            self.set_state(f'{name.upper()}_GRASPING')
            if not self.command_gripper(float(recipe['gripper']['grasp_m'])):
                raise RuntimeError(f'failed to grasp {name}')
            self.stage = 'HOLDING'
            completion_state = f'HOLDING_{name.upper()}_AT_GRASP'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(self.stage, completion_state)
