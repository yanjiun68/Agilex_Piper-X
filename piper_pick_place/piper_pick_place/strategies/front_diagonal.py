"""Calibrated 45-degree forward-down grasp using an explicit motion dependency."""
import copy
import math

from geometry_msgs.msg import PoseStamped

from piper_pick_place.motion import rotate_vector_by_quaternion


class FrontDiagonalGrasp:
    """Execute one locked forward-down grasp; the coordinator owns its lifecycle."""

    def __init__(self, motion, set_state, log_info):
        self.motion = motion
        self.set_state = set_state
        self.log_info = log_info

    def _grasp_pose(self, name, path, target, pregrasp_tcp):
        """Compute the final TCP grasp pose from the locked target, offsets, and orientation mode."""
        grasp = PoseStamped()
        grasp.header = copy.deepcopy(target.header)
        grasp.pose.position = copy.deepcopy(target.pose.position)

        # Step 2 has already projected the configured bbox rim pixel into the target.
        # bbox_center targets are the object centre; only the base-X and Z
        # offsets below are applied to them.  The other modes keep their
        # existing configured or TCP-nearest offset.
        rim_target_mode = str(path.get('rim_target_mode', '')).strip()
        rim_offset = float(path.get('rim_offset_m', 0.0))
        if rim_target_mode == 'bbox_center':
            self.set_state(f'{name.upper()}_CENTER_TARGET')
            self.log_info(
                f'{name} centre target: centre=[{target.pose.position.x:.4f}, '
                f'{target.pose.position.y:.4f}, {target.pose.position.z:.4f}]')
        elif rim_target_mode in ('bbox_image_left', 'bbox_image_right', 'bbox_image_bottom'):
            fraction = float(path['rim_bbox_fraction'])
            direction_label = ('IMAGE_LEFT' if rim_target_mode == 'bbox_image_left'
                               else 'IMAGE_RIGHT' if rim_target_mode == 'bbox_image_right'
                               else 'IMAGE_BOTTOM')
            self.set_state(
                f'{name.upper()}_RIM_TARGET_{direction_label}_BBOX_{fraction * 100.0:G}PCT')
            self.log_info(
                f'{name} rim target from current detection bbox: '
                f'grasp_xy=[{grasp.pose.position.x:.4f}, '
                f'{grasp.pose.position.y:.4f}] fraction={fraction:.2f}')
        elif rim_offset:
            configured_direction = path.get('rim_direction_camera_xy')
            if configured_direction is not None:
                camera_xy = [float(value) for value in configured_direction]
                q = target.pose.orientation
                quaternion = [float(q.x), float(q.y), float(q.z), float(q.w)]
                q_norm = math.sqrt(sum(value * value for value in quaternion))
                if not math.isfinite(q_norm) or q_norm < 1e-9:
                    raise RuntimeError('bowl target has an invalid camera orientation')
                direction = rotate_vector_by_quaternion(
                    [camera_xy[0], camera_xy[1], 0.0],
                    [value / q_norm for value in quaternion])
                horizontal_distance = math.hypot(direction[0], direction[1])
                if horizontal_distance < 1e-6:
                    raise RuntimeError(
                        'bowl image-relative rim direction has no horizontal component')
                direction_xy = [direction[0] / horizontal_distance,
                                direction[1] / horizontal_distance]
                rim_label = ('IMAGE_LEFT' if camera_xy[0] < 0.0 and
                             abs(camera_xy[1]) < 1e-9 else 'CONFIGURED')
            else:
                dx = pregrasp_tcp.transform.translation.x - grasp.pose.position.x
                dy = pregrasp_tcp.transform.translation.y - grasp.pose.position.y
                horizontal_distance = math.hypot(dx, dy)
                if horizontal_distance < 1e-6:
                    raise RuntimeError(
                        'bowl rim direction is undefined: pregrasp TCP is above target centre')
                direction_xy = [dx / horizontal_distance, dy / horizontal_distance]
                rim_label = 'TCP_NEAREST'
            grasp.pose.position.x += rim_offset * direction_xy[0]
            grasp.pose.position.y += rim_offset * direction_xy[1]
            self.set_state(
                f'{name.upper()}_RIM_TARGET_{rim_label}_{rim_offset * 100.0:G}CM')
            self.log_info(
                f'{name} rim target: centre=[{target.pose.position.x:.4f}, '
                f'{target.pose.position.y:.4f}, {target.pose.position.z:.4f}] '
                f'direction_xy=[{direction_xy[0]:.4f}, {direction_xy[1]:.4f}] '
                f'grasp_xy=[{grasp.pose.position.x:.4f}, {grasp.pose.position.y:.4f}]')

        base_x_retract = float(path.get('base_x_retract_m', 0.0))
        if base_x_retract:
            grasp.pose.position.x -= base_x_retract
            self.set_state(
                f'{name.upper()}_BASE_X_RETRACT_{base_x_retract * 100.0:G}CM')
            self.log_info(
                f'{name} final target retracted {base_x_retract:.3f} m in '
                f'arm_base_link -X: grasp_xy=[{grasp.pose.position.x:.4f}, '
                f'{grasp.pose.position.y:.4f}]')
        # Positive Z offset moves lower; negative offset stops higher.
        grasp_offset_z = float(path['grasp_offset_z_m'])
        grasp.pose.position.z -= grasp_offset_z
        self.log_info(
            f'{name} final grasp position: [{grasp.pose.position.x:.4f}, '
            f'{grasp.pose.position.y:.4f}, {grasp.pose.position.z:.4f}] '
            f'(target=[{target.pose.position.x:.4f}, {target.pose.position.y:.4f}, '
            f'{target.pose.position.z:.4f}] base_x_retract_m={base_x_retract:.3f} '
            f'grasp_offset_z_m={grasp_offset_z:.3f})')
        if path.get('use_pregrasp_tcp_orientation', False):
            grasp.pose.orientation = copy.deepcopy(pregrasp_tcp.transform.rotation)
        else:
            q = path['orientation_xyzw']
            grasp.pose.orientation.x, grasp.pose.orientation.y = map(float, q[:2])
            grasp.pose.orientation.z, grasp.pose.orientation.w = map(float, q[2:])
        return grasp

    def execute(self, name, recipe, locked_target, watch_positions):
        """Return the holding state; raise on any failed or cancelled motion."""
        motion = self.motion
        path = recipe['path']
        target = motion.camera_right_offset_target(name, locked_target)
        if target is None or not motion.valid_target(target):
            raise RuntimeError('no valid locked tabletop target')

        self.set_state(f'{name.upper()}_MOVING_TO_PREGRASP')
        if not motion.move_joints(recipe['poses']['pregrasp_joint_positions'],
                                  f'pnp_{name}_pregrasp'):
            raise RuntimeError('failed to reach tabletop pregrasp')
        if not motion.command_gripper(float(recipe['gripper']['open_m'])):
            raise RuntimeError('failed to open gripper')

        pregrasp_tcp = motion.current_tcp_transform(f'at {name} pregrasp')
        grasp = self._grasp_pose(name, path, target, pregrasp_tcp)
        above = copy.deepcopy(grasp)
        # arm_base_link +X is forward and +Z is up.  Equal horizontal
        # and vertical offsets give a 45-degree forward/down Cartesian path.
        # Keep clearance as vertical height, matching the top-down recipe.
        clearance = float(path['preapproach_clearance_m'])
        above.pose.position.x -= clearance
        above.pose.position.z += clearance
        lifted = copy.deepcopy(grasp)
        lifted.pose.position.z += float(path['lift_distance_m'])
        if not all(motion.valid_tcp_pose(pose) for pose in (above, grasp, lifted)):
            raise RuntimeError('tabletop approach/grasp/lift exceeds TCP workspace')
        if not motion.move_pose(above, 0.10, 0.10):
            raise RuntimeError('failed to reach above-target pose')

        self.set_state(f'{name.upper()}_APPROACHING_FORWARD_DOWN')
        if not motion.move_cartesian(grasp):
            raise RuntimeError('failed forward-down approach')
        feedback_marker = motion.gripper_feedback_marker()
        grasp_width = float(recipe['gripper']['grasp_m'])
        if not motion.command_gripper(grasp_width):
            raise RuntimeError('failed to grasp')
        if path.get('require_gripper_contact', False):
            self.set_state(f'{name.upper()}_VERIFYING_GRIPPER_CONTACT')
            contact = motion.wait_for_gripper_contact(
                feedback_marker, grasp_width,
                float(path['grasp_contact_min_excess_m']),
                float(path['grasp_contact_timeout_s']))
            if contact is None:
                raise RuntimeError('no fresh gripper feedback after close; refusing unverified lift')
            if not contact:
                raise RuntimeError('gripper reached its commanded gap; bowl rim contact was not detected')

        self.set_state(f'{name.upper()}_LIFTING')
        if not motion.move_cartesian(lifted):
            raise RuntimeError('failed tabletop lift')
        holding_watch = [float(value) for value in watch_positions]
        holding_joint2_delta = float(path.get('holding_return_joint2_delta_rad', 0.0))
        holding_watch[1] += holding_joint2_delta
        if holding_joint2_delta:
            self.set_state(
                f'{name.upper()}_RETURNING_HOLDING_WATCH_J2_'
                f'{holding_joint2_delta * 180.0 / math.pi:+G}DEG')
        if not motion.move_joints(holding_watch, f'pnp_{name}_holding_watch'):
            raise RuntimeError('failed holding return')
        return f'HOLDING_{name.upper()}_AT_WATCH'
