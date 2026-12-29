"""Tabletop top-down strategy; all grasp geometry must be calibrated."""
import copy
import math

from geometry_msgs.msg import PoseStamped, Quaternion

from piper_pick_place.motion import quaternion_multiply, rotate_vector_by_quaternion


class TopDownStrategy:
    """Vertical top-down grasp mixin supporting rim targets, axis yaw, and contact checks."""

    def run_top_down_grasp(self):
        """Execute the calibrated vertical top-down grasp sequence for self.locked_object."""
        # 通用顶抓：在目标正上方停住，再垂直下探、夹紧并抬升。
        try:
            name = self.locked_object
            recipe = self.recipes[name]
            path = recipe['path']
            target = self.camera_right_offset_target(name, self.locked_target)
            if target is None or not self.valid_target(target):
                raise RuntimeError('no valid locked tabletop target')
            self.set_state(f'{name.upper()}_MOVING_TO_PREGRASP')
            if not self.move_joints(recipe['poses']['pregrasp_joint_positions'],
                                    f'pnp_{name}_pregrasp'):
                raise RuntimeError('failed to reach tabletop pregrasp')
            if not self.command_gripper(float(recipe['gripper']['open_m'])):
                raise RuntimeError('failed to open gripper')
            pregrasp_tcp = self.current_tcp_transform(f'at {name} pregrasp')
            grasp = PoseStamped()
            grasp.header = copy.deepcopy(target.header)
            grasp.pose.position = copy.deepcopy(target.pose.position)
            # For bowl's bbox_image_left mode Step 2 already turned the live
            # bounding box into a rim target.  Do not add a second offset here.
            # Other recipes retain the generic configured/nearest-rim logic.
            rim_target_mode = str(path.get('rim_target_mode', '')).strip()
            rim_offset = float(path.get('rim_offset_m', 0.0))
            if rim_target_mode == 'bbox_image_left':
                fraction = float(path['rim_bbox_fraction'])
                self.set_state(
                    f'{name.upper()}_RIM_TARGET_IMAGE_LEFT_BBOX_{fraction * 100.0:G}PCT')
                self.get_logger().info(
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
                self.get_logger().info(
                    f'{name} rim target: centre=[{target.pose.position.x:.4f}, '
                    f'{target.pose.position.y:.4f}, {target.pose.position.z:.4f}] '
                    f'direction_xy=[{direction_xy[0]:.4f}, {direction_xy[1]:.4f}] '
                    f'grasp_xy=[{grasp.pose.position.x:.4f}, {grasp.pose.position.y:.4f}]')
            # The camera still selects the rim dynamically.  This separate,
            # calibrated base-frame correction shortens the arm's forward
            # reach without changing the detected bowl-relative rim offset.
            base_x_retract = float(path.get('base_x_retract_m', 0.0))
            if base_x_retract:
                grasp.pose.position.x -= base_x_retract
                self.set_state(
                    f'{name.upper()}_BASE_X_RETRACT_{base_x_retract * 100.0:G}CM')
                self.get_logger().info(
                    f'{name} final target retracted {base_x_retract:.3f} m in '
                    f'arm_base_link -X: grasp_xy=[{grasp.pose.position.x:.4f}, '
                    f'{grasp.pose.position.y:.4f}]')
            # 目标中心不一定等于夹爪应到的高度；这是有符号 Z 偏移：正值更低，负值更高。
            grasp.pose.position.z -= float(path['grasp_offset_z_m'])
            if path.get('use_pregrasp_tcp_orientation', False):
                grasp.pose.orientation = copy.deepcopy(pregrasp_tcp.transform.rotation)
            else:
                q = path['orientation_xyzw']
                grasp.pose.orientation.x, grasp.pose.orientation.y = map(float, q[:2])
                grasp.pose.orientation.z, grasp.pose.orientation.w = map(float, q[2:])
            if path.get('align_jaws_to_target_axis', False):
                grasp.pose.orientation = self.jaws_across_target_axis(
                    name, path, target, grasp.pose.orientation)
            # Place the point between the jaws on the detected target. With a
            # tilted tool this shifts the TCP along its configured tool axis.
            jaw_target = float(path.get('jaw_target_tcp_m', 0.0))
            if jaw_target:
                orientation = grasp.pose.orientation
                tool_axis = rotate_vector_by_quaternion(
                    [float(value) for value in path.get(
                        'tool_axis_tcp', [0.0, 0.0, 1.0])],
                    [float(orientation.x), float(orientation.y),
                     float(orientation.z), float(orientation.w)])
                norm = math.sqrt(sum(value * value for value in tool_axis))
                if not math.isfinite(norm) or norm < 1e-9:
                    raise RuntimeError(f'{name} grasp tool axis is invalid')
                grasp.pose.position.x -= jaw_target * tool_axis[0] / norm
                grasp.pose.position.y -= jaw_target * tool_axis[1] / norm
                grasp.pose.position.z -= jaw_target * tool_axis[2] / norm
            above = copy.deepcopy(grasp)
            # above / grasp / lifted 是同一竖直线上的三个安全关键点。
            above.pose.position.z += float(path['preapproach_clearance_m'])
            lifted = copy.deepcopy(grasp)
            lifted.pose.position.z += float(path['lift_distance_m'])
            if not all(self.valid_tcp_pose(pose) for pose in (above, grasp, lifted)):
                raise RuntimeError('tabletop approach/grasp/lift exceeds TCP workspace')
            if not self.move_pose(above, 0.10, 0.10):
                raise RuntimeError('failed to reach above-target pose')
            self.set_state(f'{name.upper()}_DESCENDING')
            # 从上方到抓取点用笛卡尔直线，确保夹爪垂直落下而非绕路。
            if not self.move_cartesian(grasp):
                raise RuntimeError('failed top-down descent')
            feedback_marker = self.gripper_feedback_marker()
            if not self.command_gripper(float(recipe['gripper']['grasp_m'])):
                raise RuntimeError('failed to grasp')
            if path.get('require_gripper_contact', False):
                self.set_state(f'{name.upper()}_VERIFYING_GRIPPER_CONTACT')
                contact = self.wait_for_gripper_contact(
                    feedback_marker,
                    float(recipe['gripper']['grasp_m']),
                    float(path['grasp_contact_min_excess_m']),
                    float(path['grasp_contact_timeout_s']))
                if contact is None:
                    raise RuntimeError('no fresh gripper feedback after close; refusing unverified lift')
                if not contact:
                    contact_label = (f'{name} rim' if path.get('rim_target_mode')
                                     else name)
                    raise RuntimeError(
                        f'gripper reached its commanded gap; {contact_label} '
                        'contact was not detected')
            self.set_state(f'{name.upper()}_LIFTING')
            if not self.move_cartesian(lifted):
                raise RuntimeError('failed tabletop lift')
            # Recipes may retain the normal return pose while applying a
            # measured J2-only clearance adjustment for a held object.
            holding_watch = [float(value) for value in self.watch_positions]
            holding_joint2_delta = float(
                path.get('holding_return_joint2_delta_rad', 0.0))
            holding_watch[1] += holding_joint2_delta
            if holding_joint2_delta:
                self.set_state(
                    f'{name.upper()}_RETURNING_HOLDING_WATCH_J2_'
                    f'{holding_joint2_delta * 180.0 / math.pi:+G}DEG')
            if not self.move_joints(holding_watch, f'pnp_{name}_holding_watch'):
                raise RuntimeError('failed holding return')
            self.stage = 'HOLDING'
            completion_state = f'HOLDING_{name.upper()}_AT_WATCH'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(self.stage, completion_state)

    def jaws_across_target_axis(self, name, path, target, orientation):
        """Yaw the tool about base +Z so the jaws close across an object axis."""
        q = target.pose.orientation
        if abs(float(q.x)) > 1e-3 or abs(float(q.y)) > 1e-3:
            raise RuntimeError(
                f'{name} target orientation is not an object-axis yaw; '
                'check target_axis_mode in the recipe')
        axis_yaw = 2.0 * math.atan2(float(q.z), float(q.w))
        tool_q = [float(orientation.x), float(orientation.y),
                  float(orientation.z), float(orientation.w)]
        norm = math.sqrt(sum(value * value for value in tool_q))
        if not math.isfinite(norm) or norm < 1e-9:
            raise RuntimeError(f'{name} grasp orientation is invalid')
        tool_q = [value / norm for value in tool_q]
        jaw_axis = path.get('jaw_axis_tcp', [0.0, 1.0, 0.0])
        jaw = rotate_vector_by_quaternion(
            [float(value) for value in jaw_axis], tool_q)
        horizontal = math.hypot(jaw[0], jaw[1])
        if horizontal < 0.7 * math.sqrt(sum(value * value for value in jaw)):
            raise RuntimeError(
                f'{name} jaw axis is not horizontal at the grasp orientation; '
                'the fingertips would not reach the table together')
        current = math.atan2(jaw[1], jaw[0])
        desired = axis_yaw + math.pi / 2.0
        delta = (desired - current + math.pi / 2.0) % math.pi - math.pi / 2.0
        rotated = quaternion_multiply(
            [0.0, 0.0, math.sin(delta / 2.0), math.cos(delta / 2.0)], tool_q)
        self.set_state(f'{name.upper()}_JAWS_ACROSS_AXIS_YAW_{math.degrees(delta):+.0f}DEG')
        result = Quaternion()
        result.x, result.y, result.z, result.w = rotated
        return result
