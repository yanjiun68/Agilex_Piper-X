"""Fruit visual servo: centre a red point, aim the TCP, then approach."""
import copy
import math
import time

from piper_restaurant_manipulation.motion import rotate_vector_by_quaternion


class FruitAimStrategy:
    """Align the YOLO box-centre red point with the camera optical centre.

    J1 responds to horizontal image error; J2 and J3 respond to vertical
    image error.  Every correction is bounded and the camera must settle for
    one second before a new frame can authorise another correction.
    """

    def fruit_aim_start_errors(self, name):
        """Validate fruit_aim recipe parameters, commissioning mode, and TCP alignment bounds."""
        recipe = self.recipes[name]
        alignment = recipe.get('alignment', {})
        gripper = recipe.get('gripper', {})
        commissioning_mode = str(
            recipe.get('commissioning', {}).get('mode', '')).strip()
        top_alignment_only = commissioning_mode == 'top_alignment_only'
        top_grasp = commissioning_mode == 'top_grasp'
        top_mode = top_alignment_only or top_grasp
        errors = []
        if not isinstance(alignment, dict):
            return ['fruit alignment must be a mapping']
        if commissioning_mode not in ('', 'top_alignment_only', 'top_grasp'):
            errors.append(
                f'unsupported fruit commissioning mode {commissioning_mode!r}')
        if not top_mode:
            errors.extend(self.fruit_visual_alignment_errors(alignment))
        try:
            open_m = float(gripper.get('open_m'))
            grasp_m = float(gripper.get('grasp_m'))
            if (not math.isfinite(open_m) or not math.isfinite(grasp_m)
                    or not 0.0 <= open_m <= 0.12 or not 0.0 <= grasp_m <= 0.12):
                raise ValueError
        except (TypeError, ValueError):
            errors.append('fruit gripper open_m and grasp_m must be within [0.0, 0.12]')
        path = recipe.get('path', {})
        try:
            preapproach = float(path.get('preapproach_clearance_m'))
            final = float(path.get('final_approach_distance_m'))
            # A top grasp may be calibrated as close as 1 mm to the measured
            # surface. Other fruit modes retain their 1 cm lower bound.
            minimum_distance = 0.001 if top_grasp else 0.01
            if (not minimum_distance <= preapproach <= 0.20 or
                    not minimum_distance <= final <= 0.20):
                raise ValueError
        except (TypeError, ValueError):
            errors.append(
                'fruit preapproach and final approach distances must be within '
                f'[{0.001 if top_grasp else 0.01}, 0.20] m')
        if type(path.get('use_final_approach')) is not bool:
            errors.append('fruit path use_final_approach must be a YAML boolean')
        elif top_alignment_only and path['use_final_approach']:
            errors.append('top_alignment_only commissioning forbids final approach')
        elif top_grasp and not path['use_final_approach']:
            errors.append('top_grasp commissioning requires final approach')
        if top_grasp:
            try:
                top_clearance = float(path.get('top_alignment_clearance_m'))
                if (not math.isfinite(top_clearance) or
                        not preapproach < top_clearance <= 0.20):
                    raise ValueError
                if final > preapproach:
                    raise ValueError
            except (NameError, TypeError, ValueError):
                errors.append(
                    'top_grasp distances must satisfy final approach <= '
                    'preapproach < top alignment <= 0.20 m')

        tcp = recipe.get('tcp_alignment', {})
        if not isinstance(tcp, dict):
            return errors + ['fruit tcp_alignment must be a mapping']
        reference = str(tcp.get('reference_link', '')).strip()
        expected_reference = str(self.get_parameter('end_effector_link').value).strip()
        if reference != expected_reference:
            errors.append(
                f'fruit TCP reference_link must match end_effector_link {expected_reference!r}')
        try:
            offset = float(tcp.get('target_center_offset_m'))
            if not math.isfinite(offset) or not 0.0 <= offset <= 0.10:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(
                'fruit target_center_offset_m must be measured within [0.0, 0.10] m')
        try:
            axis = [float(value) for value in tcp.get('tool_axis_tcp', [])]
            if (len(axis) != 3 or not all(math.isfinite(value) for value in axis)
                    or sum(value * value for value in axis) < 1e-12):
                raise ValueError
        except (TypeError, ValueError):
            errors.append('fruit tool_axis_tcp must be a finite non-zero 3-vector')
        for key, upper in (('lateral_tolerance_m', 0.03),
                           ('axial_tolerance_m', 0.03),
                           ('tool_axis_tolerance_rad', 0.35),
                           ('target_timeout_s', 30.0)):
            try:
                value = float(tcp.get(key))
                if not math.isfinite(value) or not 0.0 < value <= upper:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f'fruit TCP alignment {key} must be within (0, {upper}]')
        try:
            required = int(tcp.get('target_required_consecutive_frames'))
            if required < 1:
                raise ValueError
        except (TypeError, ValueError):
            errors.append('fruit TCP target_required_consecutive_frames must be positive')
        return errors

    @staticmethod
    def fruit_visual_alignment_errors(alignment):
        """Validate pixel-to-joint gains, step caps, tolerances, and iteration counts."""
        errors = []
        for key in ('pixel_tolerance_px', 'max_joint1_step_rad',
                    'min_joint23_step_rad', 'max_joint23_step_rad',
                    'red_point_max_age_s', 'settle_time_s',
                    'fixed_joint_tolerance_rad'):
            try:
                value = float(alignment.get(key))
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f'fruit alignment {key} must be a positive finite number')
        for key in ('pixel_to_joint1_rad_per_px',
                    'pixel_to_joint2_rad_per_px',
                    'pixel_to_joint3_rad_per_px'):
            try:
                gain = float(alignment.get(key))
                if not math.isfinite(gain) or abs(gain) < 1e-9:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f'fruit alignment {key} must be measured and non-zero')
        try:
            minimum = float(alignment.get('min_joint23_step_rad'))
            maximum = float(alignment.get('max_joint23_step_rad'))
            if not 0.0 < minimum <= maximum <= 0.04:
                raise ValueError
        except (TypeError, ValueError):
            errors.append('fruit J2/J3 steps must satisfy 0 < min <= max <= 0.04 rad')
        for key in ('required_consecutive_frames', 'max_iterations'):
            try:
                value = int(alignment.get(key))
                if value < 1:
                    raise ValueError
                if key == 'max_iterations' and value < int(
                        alignment.get('required_consecutive_frames')):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append('fruit alignment iteration counts are invalid')
                break
        try:
            limits = [float(value) for value in alignment.get('joint1_limits_rad', [])]
            if (len(limits) != 2 or not all(math.isfinite(value) for value in limits)
                    or limits[0] >= limits[1]):
                raise ValueError
        except (TypeError, ValueError):
            errors.append('fruit alignment joint1_limits_rad must be an ordered pair')
        return errors

    @staticmethod
    def pose_stamp_ns(pose):
        """Convert a PoseStamped header timestamp into integer nanoseconds."""
        return pose.header.stamp.sec * 1000000000 + pose.header.stamp.nanosec

    def wait_for_fresh_stable_fruit_target(self, name, not_before_ns, required, timeout_s):
        """Require new stable base-frame targets after the camera has finished moving."""
        deadline = time.monotonic() + timeout_s
        consecutive = 0
        last_stamp = -1
        latest = None
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            target = self.fresh_stable_target(name)
            if target is None:
                consecutive = 0
                time.sleep(0.02)
                continue
            stamp = self.pose_stamp_ns(target)
            if stamp >= not_before_ns and stamp > last_stamp:
                latest = copy.deepcopy(target)
                last_stamp = stamp
                consecutive += 1
                self.set_state(
                    f'{name.upper()}_TCP_TARGET_STABLE_{consecutive}_OF_{required}')
                if consecutive >= required:
                    return latest
            time.sleep(0.02)
        raise RuntimeError('fresh stable fruit target unavailable after visual alignment')

    @staticmethod
    def fruit_target_center(target, offset_m):
        """Move the visible surface point along camera optical +Z toward the fruit centre."""
        q = [float(target.pose.orientation.x), float(target.pose.orientation.y),
             float(target.pose.orientation.z), float(target.pose.orientation.w)]
        norm = math.sqrt(sum(value * value for value in q))
        if not math.isfinite(norm) or norm < 1e-9:
            raise RuntimeError('fruit target has an invalid camera orientation')
        q = [value / norm for value in q]
        optical_z = rotate_vector_by_quaternion([0.0, 0.0, 1.0], q)
        surface = [float(target.pose.position.x), float(target.pose.position.y),
                   float(target.pose.position.z)]
        return [surface[index] + optical_z[index] * offset_m for index in range(3)]

    @staticmethod
    def tcp_alignment_error(transform, target_xyz, axis_tcp, expected_standoff_m):
        """Return (lateral_m, axial_error_m, tool_angle_rad) along the TCP tool axis."""
        q = [float(transform.transform.rotation.x), float(transform.transform.rotation.y),
             float(transform.transform.rotation.z), float(transform.transform.rotation.w)]
        q_norm = math.sqrt(sum(value * value for value in q))
        axis_norm = math.sqrt(sum(float(value) ** 2 for value in axis_tcp))
        if q_norm < 1e-9 or axis_norm < 1e-9:
            raise RuntimeError(
                'cannot validate TCP alignment with a zero-length orientation or axis')
        q = [value / q_norm for value in q]
        axis = rotate_vector_by_quaternion(
            [float(value) / axis_norm for value in axis_tcp], q)
        origin = [float(transform.transform.translation.x),
                  float(transform.transform.translation.y),
                  float(transform.transform.translation.z)]
        to_target = [target_xyz[index] - origin[index] for index in range(3)]
        distance = math.sqrt(sum(value * value for value in to_target))
        if distance < 1e-9:
            angle = 0.0
        else:
            cosine = max(-1.0, min(1.0, sum(
                axis[index] * to_target[index] for index in range(3)) / distance))
            angle = math.acos(cosine)
        axial = sum(axis[index] * to_target[index] for index in range(3))
        lateral = math.sqrt(max(0.0, distance * distance - axial * axial))
        return lateral, axial - float(expected_standoff_m), angle

    @staticmethod
    def top_alignment_error(transform, target_xyz, axis_tcp,
                            expected_standoff_m):
        """Measure base X/Y, base Z standoff, and tool-axis errors separately."""
        q = [float(transform.transform.rotation.x),
             float(transform.transform.rotation.y),
             float(transform.transform.rotation.z),
             float(transform.transform.rotation.w)]
        q_norm = math.sqrt(sum(value * value for value in q))
        axis = [float(value) for value in axis_tcp]
        axis_norm = math.sqrt(sum(value * value for value in axis))
        if q_norm < 1e-9 or axis_norm < 1e-9:
            raise RuntimeError(
                'cannot validate top alignment with a zero-length orientation '
                'or axis')
        q = [value / q_norm for value in q]
        axis = rotate_vector_by_quaternion(
            [value / axis_norm for value in axis], q)
        origin = [float(transform.transform.translation.x),
                  float(transform.transform.translation.y),
                  float(transform.transform.translation.z)]
        xy_error = math.hypot(
            target_xyz[0] - origin[0], target_xyz[1] - origin[1])
        standoff_error = (
            origin[2] - target_xyz[2] - float(expected_standoff_m))
        # A top grasp requires the configured TCP tool axis to point along
        # arm_base_link -Z, independently of the X/Y position measurement.
        cosine = max(-1.0, min(1.0, -axis[2]))
        angle = math.acos(cosine)
        return xy_error, standoff_error, angle

    def fresh_fruit_red_point_error(self, name, max_age_s, after_sequence=0):
        """Return the latest red-point pixel error if newer than after_sequence and max_age_s."""
        source = self.perception_sources[name]
        with self.data_lock:
            error = self.red_point_errors.get(source)
            received_at = self.red_point_error_times.get(source, 0.0)
            sequence = self.red_point_error_sequences.get(source, 0)
        if error is None or sequence <= after_sequence:
            return None, sequence
        if time.monotonic() - received_at > max_age_s:
            return None, sequence
        return error, sequence

    def wait_for_fruit_red_point_error(self, name, max_age_s, after_sequence,
                                       timeout_s):
        """Poll until a fresh red-point pixel error arrives or raise on timeout/cancel."""
        deadline = time.monotonic() + timeout_s
        sequence = after_sequence
        while time.monotonic() < deadline:
            self.ensure_not_cancelled()
            error, sequence = self.fresh_fruit_red_point_error(
                name, max_age_s, sequence)
            if error is not None:
                return error, sequence
            time.sleep(0.02)
        raise RuntimeError('fresh fruit detection centre red point is unavailable')

    @staticmethod
    def bounded_joint23_step(value, minimum, maximum):
        """Clamp non-zero step magnitude into [minimum, maximum] while preserving sign."""
        if abs(value) < 1e-9:
            return 0.0
        return math.copysign(max(minimum, min(maximum, abs(value))), value)

    def run_fruit_red_point_alignment(self, name, alignment):
        """Run the calibrated camera-centering stage for normal fruit grasps."""
        # 常规水果侧抓：用检测框中心相对画面红点的偏差，迭代调整 J1/J2/J3 来居中水果。
        max_age_s = float(alignment['red_point_max_age_s'])
        tolerance = float(alignment['pixel_tolerance_px'])
        max_joint1_step = float(alignment['max_joint1_step_rad'])
        min_joint23_step = float(alignment['min_joint23_step_rad'])
        max_joint23_step = float(alignment['max_joint23_step_rad'])
        gains = [float(alignment[key]) for key in (
            'pixel_to_joint1_rad_per_px', 'pixel_to_joint2_rad_per_px',
            'pixel_to_joint3_rad_per_px')]
        required = int(alignment['required_consecutive_frames'])
        limits = [float(value) for value in alignment['joint1_limits_rad']]
        fixed_tolerance = float(alignment['fixed_joint_tolerance_rad'])
        settled = float(alignment['settle_time_s'])
        anchor = self.current_arm_positions('before fruit red-point alignment')
        sequence = 0
        centred = 0
        for iteration in range(1, int(alignment['max_iterations']) + 1):
            error, sequence = self.wait_for_fruit_red_point_error(
                name, max_age_s, sequence, max_age_s + 1.0)
            horizontal_error, vertical_error = map(float, error)
            # 同样要求连续多帧居中，避免 YOLO 检测框短暂跳动便继续向前抓取。
            if (abs(horizontal_error) <= tolerance and
                    abs(vertical_error) <= tolerance):
                centred += 1
                self.set_state(
                    f'{name.upper()}_RED_POINT_CENTRED_{centred}_OF_{required}')
                if centred >= required:
                    return
                time.sleep(settled)
                continue
            centred = 0
            current = self.current_arm_positions(
                'during fruit red-point alignment')
            if any(abs(current[index] - anchor[index]) > fixed_tolerance
                   for index in range(3, 6)):
                raise RuntimeError(
                    'joint4--joint6 moved during fruit red-point alignment')
            correction1 = max(-max_joint1_step, min(
                max_joint1_step, -gains[0] * horizontal_error))
            # 垂直偏差由 J2/J3 协同修正；每一步设上下限，既避免过大也避免过小不动。
            correction2 = self.bounded_joint23_step(
                -gains[1] * vertical_error,
                min_joint23_step, max_joint23_step)
            correction3 = self.bounded_joint23_step(
                -gains[2] * vertical_error,
                min_joint23_step, max_joint23_step)
            next_positions = list(current)
            next_positions[0] += correction1
            next_positions[1] += correction2
            next_positions[2] += correction3
            if not limits[0] <= next_positions[0] <= limits[1]:
                raise RuntimeError(
                    'fruit red-point alignment would exceed joint1 limits')
            self.set_state(
                f'{name.upper()}_ALIGNING_RED_POINT_STEP_{iteration}')
            if not self.move_joint1_joint2_joint3_only(
                    next_positions, anchor, fixed_tolerance):
                raise RuntimeError(
                    'fruit red-point J1/J2/J3 alignment move failed')
            time.sleep(settled)
        raise RuntimeError('fruit red point did not centre before max_iterations')

    def run_fruit_aim(self):
        """Execute visual alignment (when enabled), TCP standoff verification, and fruit grasp."""
        completion_observation = None
        # 完整水果流程：视觉居中 -> 等待相机移动后的新稳定目标 -> 校验 TCP 对准 -> 接近/夹取。
        try:
            name = self.locked_object
            recipe = self.recipes[name]
            alignment = recipe['alignment']
            commissioning_mode = recipe.get('commissioning', {}).get('mode')
            top_alignment_only = commissioning_mode == 'top_alignment_only'
            top_grasp = commissioning_mode == 'top_grasp'
            top_mode = top_alignment_only or top_grasp
            if self.locked_target is None or not self.valid_target(self.locked_target):
                raise RuntimeError('locked fruit target is invalid')
            self.set_state(f'{name.upper()}_MOVING_TO_PREGRASP')
            if not self.move_joints(
                    recipe['poses']['pregrasp_joint_positions'],
                    recipe['poses'].get('pregrasp_name', f'{name}_fruit_aim_pregrasp')):
                raise RuntimeError('failed to reach fruit aim pregrasp')
            if not top_mode:
                self.run_fruit_red_point_alignment(name, alignment)

            tcp_config = recipe['tcp_alignment']
            target = self.wait_for_fresh_stable_fruit_target(
                name, self.get_clock().now().nanoseconds,
                int(tcp_config['target_required_consecutive_frames']),
                float(tcp_config['target_timeout_s']))
            # Apply the recipe's image-left/right correction to the fresh
            # depth target used for the physical approach, rather than to the
            # detector overlay or red-point visual-servo measurement.
            target = self.camera_right_offset_target(name, target)
            target_xyz = self.fruit_target_center(
                target, float(tcp_config['target_center_offset_m']))
            # 深度相机量到的是可见表面；沿相机光轴补偿后，目标点更接近水果中心。
            transform = self.current_tcp_transform('before fruit preapproach')
            current_xyz = [transform.transform.translation.x, transform.transform.translation.y,
                           transform.transform.translation.z]
            path = recipe['path']
            any_direction_alignment = bool(
                path.get('any_direction_alignment', False))
            if top_mode and not any_direction_alignment:
                # 顶部模式固定从正上方（arm_base_link 的 -Z）接近，而不是从当前 TCP 指向目标。
                direction = [0.0, 0.0, -1.0]
            else:
                direction = [target_xyz[i] - current_xyz[i]
                             for i in range(3)]
                length = math.sqrt(sum(value * value for value in direction))
                if length < 1e-6:
                    raise RuntimeError('fruit target is coincident with TCP')
                direction = [value / length for value in direction]
                if not top_mode:
                    self.set_state(f'{name.upper()}_OPENING_GRIPPER')
                    if not self.command_gripper(
                            float(recipe['gripper']['open_m'])):
                        raise RuntimeError(
                            'failed to open gripper after fruit alignment')
            alignment_clearance = float(
                path['top_alignment_clearance_m'] if top_grasp else
                path['preapproach_clearance_m'])
            alignment_pose = self.preapproach_pose(transform, target_xyz, direction, {
                'preapproach_clearance_m': alignment_clearance,
                'tool_axis_tcp': tcp_config['tool_axis_tcp'],
            })
            if not self.valid_tcp_pose(alignment_pose):
                raise RuntimeError(self.bounds_message('fruit top alignment', alignment_pose,
                                                       'tcp_workspace_min', 'tcp_workspace_max'))
            alignment_name = ('ALIGNING' if any_direction_alignment else
                              ('TOP_ALIGNING' if top_mode else 'TCP_AIMING'))
            self.set_state(
                f'{name.upper()}_{alignment_name}_AT_'
                f'{alignment_clearance * 100.0:.1f}CM')
            alignment_ok = (self.move_position(alignment_pose)
                            if any_direction_alignment else
                            self.move_pose_with_retries(
                                alignment_pose, 'fruit safe top alignment'))
            if not alignment_ok:
                raise RuntimeError('failed fruit safe top alignment')
            actual = self.current_tcp_transform('after fruit TCP top alignment')
            # 到达预抓取位后重新测量：横向、前后距离和工具轴角度都须在标定容差内。
            verify_alignment = bool(path.get('verify_top_alignment', True))
            if top_mode and verify_alignment:
                lateral, axial_error, angle = self.top_alignment_error(
                    actual, target_xyz, tcp_config['tool_axis_tcp'],
                    alignment_clearance)
                position_error_name = 'XY'
            elif verify_alignment:
                lateral, axial_error, angle = self.tcp_alignment_error(
                    actual, target_xyz, tcp_config['tool_axis_tcp'],
                    alignment_clearance)
                position_error_name = 'LATERAL'
            if verify_alignment:
                self.set_state(
                    f'{name.upper()}_TCP_ALIGNMENT_MEASURED_'
                    f'{position_error_name}_{lateral:.4f}M_'
                    f'AXIAL_ERROR_{axial_error:.4f}M_ANGLE_{angle:.4f}RAD')
                if lateral > float(tcp_config['lateral_tolerance_m']):
                    raise RuntimeError(
                        f'fruit TCP {position_error_name.lower()} alignment '
                        f'error {lateral:.4f} m')
                if abs(axial_error) > float(tcp_config['axial_tolerance_m']):
                    raise RuntimeError(f'fruit TCP axial alignment error {axial_error:.4f} m')
                if angle > float(tcp_config['tool_axis_tolerance_rad']):
                    raise RuntimeError(f'fruit TCP tool-axis alignment error {angle:.4f} rad')
            if top_grasp:
                self.set_state(f'{name.upper()}_OPENING_GRIPPER_AFTER_TOP_ALIGNMENT')
                if not self.command_gripper(
                        float(recipe['gripper']['open_m'])):
                    raise RuntimeError(
                        'failed to open gripper after fruit top alignment')
                preapproach = self.approach_standoff_pose(
                    actual, target_xyz, direction,
                    float(path['preapproach_clearance_m']))
                if not self.valid_tcp_pose(preapproach):
                    raise RuntimeError(self.bounds_message(
                        'fruit Cartesian preapproach', preapproach,
                        'tcp_workspace_min', 'tcp_workspace_max'))
                self.set_state(
                    f'{name.upper()}_CARTESIAN_PREAPPROACHING_TO_'
                    f'{float(path["preapproach_clearance_m"]) * 100.0:.1f}CM')
                if not self.move_cartesian(preapproach):
                    raise RuntimeError('failed fruit Cartesian preapproach')
            else:
                preapproach = alignment_pose
            if not bool(path['use_final_approach']):
                self.stage = 'ALIGNED'
                if top_alignment_only:
                    completion_state = (
                        f'{name.upper()}_TOP_ALIGNED_AT_'
                        f'{alignment_clearance * 100.0:.1f}CM')
                else:
                    completion_state = (
                        f'{name.upper()}_TCP_ALIGNED_AT_PREAPPROACH')
                return
            final = copy.deepcopy(preapproach)
            final.header.stamp = self.get_clock().now().to_msg()
            final_standoff = (float(path['preapproach_clearance_m']) -
                              float(path['final_approach_distance_m']))
            # final_standoff 表示 TCP 到目标的剩余距离，因此从目标反向沿接近方向计算最终点。
            final.pose.position.x = target_xyz[0] - direction[0] * final_standoff
            final.pose.position.y = target_xyz[1] - direction[1] * final_standoff
            final.pose.position.z = target_xyz[2] - direction[2] * final_standoff
            if not self.valid_tcp_pose(final):
                raise RuntimeError(self.bounds_message('fruit final approach', final,
                                                       'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(
                f'{name.upper()}_FINAL_APPROACHING_'
                f'{float(path["final_approach_distance_m"]) * 100.0:.1f}CM')
            if not self.move_cartesian(final):
                raise RuntimeError('failed fruit final approach')
            self.set_state(f'{name.upper()}_CLOSING_GRIPPER')
            if not self.command_gripper(float(recipe['gripper']['grasp_m'])):
                raise RuntimeError('failed to grasp fruit')
            if top_grasp:
                self.set_state(f'{name.upper()}_RETURNING_TO_WATCH_WHILE_HOLDING')
                if not self.move_joints(
                        self.watch_positions,
                        f'restaurant_{name}_holding_watch'):
                    raise RuntimeError(
                        'failed to return to watch while holding fruit')
                completion_observation = 'watch_front'
            self.stage = 'HOLDING'
            completion_state = f'HOLDING_{name.upper()}'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(
                self.stage, completion_state,
                observation=completion_observation)
