"""A gripper-free Cartesian approach used during rack commissioning."""
import copy
import math

from geometry_msgs.msg import PoseStamped


class TargetApproachStrategy:
    """Legacy approach-only mixin (no post-approach lift or J6 rotation).

    The active package module is piper_pick_place.strategies.target_approach.
    """

    def run_target_approach(self):
        """Advance once from rackgrab toward the frozen target; never grasp."""
        try:
            name = self.locked_object
            target = self.locked_target
            if target is None or not self.valid_target(target):
                raise RuntimeError(f'locked {name} target is invalid')
            approach = float(self.recipes[name]['path']['advance_distance_m'])
            transform = self.current_tcp_transform(f'before {name} target approach')
            current = [transform.transform.translation.x,
                       transform.transform.translation.y,
                       transform.transform.translation.z]
            target_xyz = [target.pose.position.x, target.pose.position.y,
                          target.pose.position.z]
            direction = [target_xyz[index] - current[index] for index in range(3)]
            remaining = math.sqrt(sum(value * value for value in direction))
            if remaining <= approach:
                raise RuntimeError(
                    f'locked {name} target is only {remaining:.3f} m from TCP; '
                    f'refusing {approach:.3f} m approach')
            direction = [value / remaining for value in direction]
            destination = PoseStamped()
            destination.header.frame_id = self.get_parameter('planning_frame').value
            destination.header.stamp = self.get_clock().now().to_msg()
            destination.pose.position.x = current[0] + direction[0] * approach
            destination.pose.position.y = current[1] + direction[1] * approach
            destination.pose.position.z = current[2] + direction[2] * approach
            destination.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(
                    f'{name} target approach', destination,
                    'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'{name.upper()}_APPROACHING_{approach * 100.0:G}CM')
            if not self.move_cartesian(destination):
                raise RuntimeError(f'failed to approach {name} by {approach * 100.0:G} cm')
            self.finish_motion('ALIGNED', f'{name.upper()}_APPROACHED_{approach * 100.0:G}CM')
        except Exception as exc:
            self.finish_motion(
                'ERROR', 'CANCELLED' if self.cancelled else
                f'TARGET_APPROACH_ERROR: {exc}')
