"""SideGraspStrategy: extracted calibrated grasp behavior."""
import copy
import math
import time

from geometry_msgs.msg import PoseStamped


class SideGraspStrategy:
    """Side-approach grasp mixin with J1 aiming, preapproach, Cartesian advance, and return."""

    def run_side_grasp(self):
        """Execute the calibrated side-grasp sequence for self.locked_object."""
        # 通用侧抓流程：先到每种物体录制好的预抓取姿态，再按相机量到的目标位置微调并夹取。
        try:
            name = self.locked_object
            if self.locked_target is None:
                raise RuntimeError('locked object has no calibrated grasp recipe')
            label = name.upper()
            recipe = self.recipes[name]
            target = self.camera_right_offset_target(name, self.locked_target)
            poses = recipe['poses']
            pregrasp = list(poses['pregrasp_joint_positions'])
            pregrasp_name = str(recipe['poses'].get('pregrasp_name', f'grab{name}'))
            path = recipe['path']
            fixed_joint_indices = tuple(path.get('fixed_joint_indices', []))
            hold_joint5 = bool(poses.get('lock_joint5_after_pregrasp', False))
            maintain_tcp_orientation = bool(
                path.get('maintain_tcp_orientation_during_grasp', False))
            grasp_orientation_tolerance = float(path.get(
                'grasp_orientation_tolerance_rad', path['orientation_tolerance_rad']))
            if maintain_tcp_orientation and not 0.0 < grasp_orientation_tolerance <= 0.20:
                raise RuntimeError(
                    f'{name} grasp_orientation_tolerance_rad must be within (0, 0.20]')
            if hold_joint5:
                if fixed_joint_indices != (5,):
                    raise RuntimeError(
                        f'{name} Pick must set fixed_joint_indices to exactly [5]')
                fixed_tolerance = float(path.get('fixed_joint_tolerance_rad', 0.001))
                if not 0.0 < fixed_tolerance <= 0.01:
                    raise RuntimeError(
                        f'{name} fixed_joint_tolerance_rad must be within (0, 0.01]')
            fixed_positions = None
            fixed_tolerance = (float(path.get('fixed_joint_tolerance_rad', 0.001))
                               if hold_joint5 else 0.001)
            self.set_state(f'{label}_LOCKED_TARGET_MOVING_TO_{pregrasp_name.upper()}')
            # Reaching pregrasp is unrestricted; J5 becomes fixed only after
            # that recorded pose has actually been reached.
            pregrasp_ok = self.move_joints(pregrasp, f'pnp_{name}_{pregrasp_name}')
            if not pregrasp_ok:
                raise RuntimeError(f'failed to move to {pregrasp_name}')
            if hold_joint5:
                fixed_positions = self.current_arm_positions(
                    f'at {pregrasp_name} before locking joint5')
            if not self.valid_target(target):
                raise RuntimeError(self.bounds_message(f'locked {name} target', target))
            transform = self.current_tcp_transform(f'at {pregrasp_name}')
            # 只转动 J1（底座），让 TCP 在水平方向朝向目标；atan2 可正确处理四个象限。
            target_angle = math.atan2(target.pose.position.y, target.pose.position.x)
            tcp_angle = math.atan2(transform.transform.translation.y,
                                   transform.transform.translation.x)
            delta = math.atan2(math.sin(target_angle - tcp_angle),
                               math.cos(target_angle - tcp_angle))
            with self.data_lock:
                positions = [self.joints.get(f'joint{i}') for i in range(1, 7)]
            if any(value is None for value in positions):
                raise RuntimeError('arm joint feedback unavailable for joint1 aim')
            positions[0] += delta
            # 即使视觉给出目标，也不能让关节超过机械臂物理行程。
            if not -2.6179938 <= positions[0] <= 2.6179938:
                raise RuntimeError(f'{name} joint1 aim is outside limits')
            self.set_state(f'{label}_AIMING_LOCKED_TARGET')
            if hold_joint5:
                fixed_positions = self.current_arm_positions(
                    f'before {name} joint1 aim with joint5 locked')
                aim_ok = self.move_joints_holding_joint5(
                    positions, fixed_positions, fixed_tolerance)
            else:
                aim_ok = self.move_joints(positions, f'pnp_{name}_joint1_aim')
            if not aim_ok:
                raise RuntimeError(f'failed to aim {name} with joint1')
            self.set_state(f'{label}_OPENING_GRIPPER')
            open_m = recipe['gripper']['open_m']
            if not self.command_gripper(open_m):
                raise RuntimeError('failed to open gripper')

            transform = self.current_tcp_transform(f'before {name} approach')
            if fixed_joint_indices:
                if fixed_joint_indices != (5,):
                    raise RuntimeError(
                        f'{name} fixed_joint_indices must be exactly [5]')
                fixed_positions = self.current_arm_positions(
                    f'before {name} approach')
                # Refresh the reference after the J1 aim.  The Cartesian checks
                # below reject every planned point whose J5 leaves this value.
                fixed_tolerance = float(path.get('fixed_joint_tolerance_rad', 0.001))
                if not 0.0 < fixed_tolerance <= 0.01:
                    raise RuntimeError(f'{name} fixed_joint_tolerance_rad must be within (0, 0.01]')
            else:
                fixed_positions = None
                fixed_tolerance = 0.001
            current = [transform.transform.translation.x, transform.transform.translation.y,
                       transform.transform.translation.z]
            target_xyz = [target.pose.position.x, target.pose.position.y,
                          target.pose.position.z]
            direction = [target_xyz[i] - current[i] for i in range(3)]
            distance = math.sqrt(sum(value * value for value in direction))
            if distance < 1e-6:
                raise RuntimeError(f'locked {name} target is coincident with TCP')
            direction = [value / distance for value in direction]
            # 先停在目标前方的安全距离，避免规划运动直接碰到物体。
            # When grasp-area stability is requested, keep the TCP quaternion
            # captured after J1 aiming. J5/J4/J6 may still solve IK freely,
            # but the gripper contact plane cannot tilt with the approach.
            if maintain_tcp_orientation:
                preapproach = self.approach_standoff_pose(
                    transform, target_xyz, direction,
                    path['preapproach_clearance_m'])
                orientation_tolerance = grasp_orientation_tolerance
                tool_roll_tolerance = grasp_orientation_tolerance
            else:
                preapproach = self.preapproach_pose(
                    transform, target_xyz, direction, path)
                orientation_tolerance = path['orientation_tolerance_rad']
                tool_roll_tolerance = path['tool_roll_tolerance_rad']
            if not self.valid_tcp_pose(preapproach):
                raise RuntimeError(self.bounds_message(f'{name} pre-approach', preapproach,
                                                       'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'{label}_MOVING_TO_PREAPPROACH')
            prefer_joint23 = bool(path.get(
                'prefer_joint2_joint3_for_preapproach', False))
            joint5_window = float(path.get(
                'joint5_preapproach_tolerance_rad', 0.0))
            if joint5_window and not 0.0 < joint5_window <= math.pi:
                raise RuntimeError(
                    f'{name} joint5_preapproach_tolerance_rad must be within (0, pi]')
            bounded_positions = fixed_positions if joint5_window else None
            bounded_indices = (5,) if joint5_window else ()
            if prefer_joint23:
                # First attempt the calibrated radial/vertical adjustment using
                # J2/J3 only.  J1, J4 and J6 are held at the post-aim pose.
                # A planning failure never executes; only then may MoveIt use
                # the other joints. J5 stays within its configured window in
                # both attempts.
                joint23_anchor = self.current_arm_positions(
                    f'before {name} J2/J3-preferred preapproach')
                self.set_state(f'{label}_TRYING_J2_J3_PREAPPROACH')
                preapproach_ok = self.move_pose(
                    preapproach, orientation_tolerance,
                    tool_roll_tolerance, joint23_anchor,
                    (1, 4, 6), fixed_tolerance, joint23_anchor,
                    bounded_indices, joint5_window)
                if not preapproach_ok:
                    self.set_state(f'{label}_J2_J3_PREAPPROACH_FALLBACK')
                    preapproach_ok = self.move_pose(
                        preapproach, orientation_tolerance,
                        tool_roll_tolerance, fixed_positions,
                        (() if joint5_window else fixed_joint_indices),
                        fixed_tolerance, bounded_positions, bounded_indices,
                        joint5_window)
            else:
                preapproach_ok = self.move_pose(
                    preapproach, orientation_tolerance,
                    tool_roll_tolerance, fixed_positions,
                    (() if joint5_window else fixed_joint_indices),
                    fixed_tolerance, bounded_positions, bounded_indices,
                    joint5_window)
            if not preapproach_ok:
                raise RuntimeError(f'failed to reach {name} pre-approach')
            # Any permitted J5 adjustment ends at preapproach. The final
            # Cartesian approach and holding return lock this reached angle.
            if joint5_window:
                fixed_positions = self.current_arm_positions(
                    f'after {name} preapproach before locking joint5')
            transform = self.current_tcp_transform(f'before final {name} approach')
            destination = PoseStamped()
            destination.header.frame_id = self.get_parameter('planning_frame').value
            destination.header.stamp = self.get_clock().now().to_msg()
            approach = float(path['advance_distance_m'])
            # 最后这段使用笛卡尔直线运动：沿刚才计算的“朝向目标”方向前进。
            destination.pose.position.x = transform.transform.translation.x + direction[0] * approach
            destination.pose.position.y = transform.transform.translation.y + direction[1] * approach
            destination.pose.position.z = transform.transform.translation.z + direction[2] * approach
            destination.pose.orientation = copy.deepcopy(transform.transform.rotation)
            if not self.valid_tcp_pose(destination):
                raise RuntimeError(self.bounds_message(f'{name} final approach', destination,
                                                       'tcp_workspace_min', 'tcp_workspace_max'))
            self.set_state(f'{label}_APPROACHING_{approach * 100.0:G}CM')
            if fixed_joint_indices:
                cartesian_ok = self.move_cartesian(
                    destination, fixed_positions, fixed_joint_indices,
                    fixed_tolerance)
            else:
                cartesian_ok = self.move_cartesian(destination)
            if not cartesian_ok:
                raise RuntimeError(
                    f'failed final {approach * 100.0:G} cm {name} approach')
            post_final_descent_m = float(path.get('post_final_descent_m', 0.0))
            if post_final_descent_m:
                transform = self.current_tcp_transform(
                    f'after final {name} approach')
                descent = PoseStamped()
                descent.header.frame_id = self.get_parameter('planning_frame').value
                descent.header.stamp = self.get_clock().now().to_msg()
                descent.pose.position.x = transform.transform.translation.x
                descent.pose.position.y = transform.transform.translation.y
                descent.pose.position.z = (
                    transform.transform.translation.z - post_final_descent_m)
                descent.pose.orientation = copy.deepcopy(transform.transform.rotation)
                if not self.valid_tcp_pose(descent):
                    raise RuntimeError(self.bounds_message(
                        f'{name} post-final descent', descent,
                        'tcp_workspace_min', 'tcp_workspace_max'))
                self.set_state(
                    f'{label}_DESCENDING_{post_final_descent_m * 100.0:G}CM_AFTER_FINAL_APPROACH')
                if fixed_joint_indices:
                    descent_ok = self.move_cartesian(
                        descent, fixed_positions, fixed_joint_indices,
                        fixed_tolerance)
                else:
                    descent_ok = self.move_cartesian(descent)
                if not descent_ok:
                    raise RuntimeError(
                        f'failed {post_final_descent_m * 100.0:G} cm {name} post-final descent')
            self.set_state(f'{label}_HALF_CLOSING_GRIPPER')
            # grasp_m 不是一定闭到 0；针对容器/盒子的已标定开口宽度保留合适夹持力。
            grasp_m = recipe['gripper']['grasp_m']
            if not self.command_gripper(grasp_m):
                raise RuntimeError('failed to half-close gripper')
            # Some container recipes require a short, calibrated manipulation
            # before returning to the watch pose.  The three joint motions are
            # intentionally explicit: reach the pour pose, rotate J6 only,
            # then restore that same pose while keeping the gripper closed.
            post_grasp_positions = poses.get('post_grasp_joint_positions')
            if post_grasp_positions is not None:
                post_grasp_positions = list(post_grasp_positions)
                joint6_delta = float(poses['post_grasp_joint6_delta_rad'])
                dwell_s = float(poses['post_grasp_joint6_dwell_s'])
                if (len(post_grasp_positions) != 6 or
                        not all(math.isfinite(float(value))
                                for value in post_grasp_positions) or
                        not math.isfinite(joint6_delta) or
                        not math.isfinite(dwell_s)):
                    raise RuntimeError(f'{name} post-grasp motion is invalid')
                self.set_state(f'{label}_MOVING_TO_POST_GRASP_POSE')
                if not self.move_joints(post_grasp_positions,
                                        f'pnp_{name}_post_grasp'):
                    raise RuntimeError(f'failed to move {name} to post-grasp pose')
                rotated_positions = list(post_grasp_positions)
                rotated_positions[5] += joint6_delta
                self.set_state(f'{label}_ROTATING_JOINT6_POST_GRASP')
                if not self.move_joints(rotated_positions,
                                        f'pnp_{name}_post_grasp_joint6_rotate'):
                    raise RuntimeError(f'failed to rotate {name} joint6 post-grasp')
                self.set_state(f'{label}_HOLDING_POST_GRASP_ROTATION')
                time.sleep(dwell_s)
                self.set_state(f'{label}_RESTORING_POST_GRASP_POSE')
                if not self.move_joints(post_grasp_positions,
                                        f'pnp_{name}_post_grasp_joint6_restore'):
                    raise RuntimeError(f'failed to restore {name} post-grasp pose')
            self.set_state(f'{label}_RETURNING_TO_WATCH')
            # Keep the normal watch posture by default.  A recipe can apply
            # a calibrated J2-only clearance adjustment while holding an
            # object without changing the other return joints.
            watch_positions = [float(value) for value in self.watch_positions]
            holding_joint2_delta = float(
                path.get('holding_return_joint2_delta_rad', 0.0))
            watch_positions[1] += holding_joint2_delta
            if holding_joint2_delta:
                self.set_state(
                    f'{label}_RETURNING_TO_WATCH_J2_'
                    f'{holding_joint2_delta * 180.0 / math.pi:+G}DEG')
            if hold_joint5:
                fixed_positions = self.current_arm_positions(
                    f'before {name} return to watch with joint5 locked')
                watch_positions[4] = fixed_positions[4]
                watch_ok = self.move_joints_holding_joint5(
                    watch_positions, fixed_positions, fixed_tolerance)
            else:
                watch_ok = self.move_joints(watch_positions,
                                             f'pnp_{name}_holding_watch')
            if not watch_ok:
                raise RuntimeError(f'failed to return to watch while holding {name}')
            self.stage = 'HOLDING'
            completion_state = f'HOLDING_{label}_AT_WATCH'
        except Exception as exc:
            self.stage = 'ERROR'
            completion_state = 'CANCELLED' if self.cancelled else f'ERROR: {exc}'
        finally:
            self.finish_motion(self.stage, completion_state)
