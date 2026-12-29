"""A gripper-free Cartesian approach used during rack commissioning."""
import copy
import math

from geometry_msgs.msg import PoseStamped


class TargetApproachStrategy:
    """Commissioning mixin for gripper-free rack approach, lift, and J6 rotation."""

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
            lift = float(self.recipes[name]['path']['post_approach_lift_m'])
            if lift:
                raised = copy.deepcopy(destination)
                raised.header.stamp = self.get_clock().now().to_msg()
                raised.pose.position.z += lift
                if not self.valid_tcp_pose(raised):
                    raise RuntimeError(self.bounds_message(
                        f'{name} post-approach lift', raised,
                        'tcp_workspace_min', 'tcp_workspace_max'))
                self.set_state(f'{name.upper()}_LIFTING_{lift * 100.0:G}CM')
                if not self.move_cartesian(raised):
                    raise RuntimeError(f'failed to lift {name} by {lift * 100.0:G} cm')
            joint6_delta = float(self.recipes[name]['path']['joint6_delta_rad'])
            if joint6_delta:
                positions = self.current_arm_positions(
                    f'before {name} joint6 rotation')
                positions[5] += joint6_delta
                self.set_state(f'{name.upper()}_ROTATING_J6_{joint6_delta * 180.0 / math.pi:+G}DEG')
                if not self.move_joints(positions, f'pnp_{name}_joint6_rotate'):
                    raise RuntimeError(f'failed to rotate {name} joint6 by '
                                       f'{joint6_delta * 180.0 / math.pi:+G} degrees')
            self.finish_motion(
                'ALIGNED',
                f'{name.upper()}_APPROACHED_{approach * 100.0:G}CM_LIFTED_{lift * 100.0:G}CM'
                f'_J6_{joint6_delta * 180.0 / math.pi:+G}DEG')
        except Exception as exc:
            self.finish_motion(
                'ERROR', 'CANCELLED' if self.cancelled else
                f'TARGET_APPROACH_ERROR: {exc}')
