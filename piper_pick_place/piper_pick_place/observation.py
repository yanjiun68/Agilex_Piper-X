"""Observation is a motion phase that does not require a detected object."""
import math
import threading
import time

import rclpy
from rclpy.action import CancelResponse
from std_srvs.srv import Trigger
from piper_pick_place_interfaces.action import MoveToView

from piper_pick_place.configuration import observation_pose


class ObservationMixin:
    """Observation-view motion and post-motion target acquisition helpers."""

    def on_view_image(self, stream, message):
        """Record the receipt time of the latest non-empty color or depth frame."""
        if message.width and message.height and message.data:
            with self.data_lock:
                self.view_frame_times[stream] = time.monotonic()

    def cancel_view(self, goal):
        """Flag cancellation for the active MoveToView goal and cancel its MoveGroup."""
        with self.motion_lock:
            if self.active_action_goal_handle is not goal:
                return CancelResponse.ACCEPT
            self.view_cancel_requested = True
            motion = self.active_goal_handle
        if motion is not None:
            motion.cancel_goal_async()
        return CancelResponse.ACCEPT

    def execute_move_to_view(self, goal):
        """Run a named observation move under the task coordinator's motion lock."""
        name = goal.request.view_name.strip()
        try:
            positions = observation_pose(self.observations, name)
        except ValueError as exc:
            goal.abort()
            return self.action_result(MoveToView, False, 'VIEW_PRECHECK', str(exc))

        with self.motion_lock:
            if self.running or self.active_action_goal_handle is not None:
                goal.abort()
                return self.action_result(MoveToView, False, 'VIEW_PRECHECK', 'motion busy')
            now = time.monotonic()
            with self.data_lock:
                streams = all(now - self.view_frame_times.get(key, -math.inf) <= 2.
                              for key in ('color', 'depth'))
                joints = (
                    now - self.view_arm_feedback_time <= 2.
                    and all(math.isfinite(self.joints.get(f'joint{i}', math.nan))
                            for i in range(1, 7))
                )
            if not streams or not joints or not self.move_client.server_is_ready():
                goal.abort()
                return self.action_result(
                    MoveToView, False, 'VIEW_PRECHECK',
                    'Live RGB-D, six arm joints and MoveIt are required',
                )
            self.running = True
            self.cancelled = False
            self.active_action_goal_handle = goal
            self.active_action_feedback_type = MoveToView.Feedback
            self.observation_motion = True
            self.current_observation = ''
            self.locked_object = ''
            self.locked_target = None
            self.stage = 'MOVING_TO_VIEW'
            self.view_cancel_requested = False

        reached = False
        reason = ''
        try:
            self.set_state(f'MOVING_TO_VIEW:{name}')
            if not goal.is_cancel_requested:
                reached = self.move_joints(positions, f'pnp_observe_{name}')
            if not reached:
                reason = f'failed to reach {name}'
        except (RuntimeError, ValueError) as exc:
            reason = str(exc)
        finally:
            with self.motion_lock:
                canceled = goal.is_cancel_requested or self.view_cancel_requested
                reached = reached and not canceled
                self.observation_motion = False
                self.current_observation = name if reached else ''
                self.stage = 'IDLE'
                self.active_action_goal_handle = None
                self.active_action_feedback_type = None
                self.running = False
                self.set_state(f'VIEW_REACHED:{name}' if reached else
                               ('CANCELLED' if canceled else f'ERROR: {reason}'))
        if canceled:
            goal.canceled()
            return self.action_result(MoveToView, False, 'MOVE_TO_VIEW', 'cancelled')
        if reached:
            goal.succeed()
            return self.action_result(MoveToView, True)
        goal.abort()
        return self.action_result(MoveToView, False, 'MOVE_TO_VIEW', reason)

    def prepare(self, _request, response):
        """Validate readiness and start a background observation move for the selected object."""
        with self.motion_lock:
            if self.running or self.stage != 'IDLE':
                return self.respond(response, False, 'motion busy or reset required')
            name = self.selected_object
            if not name:
                return self.respond(response, False, 'select an object first')
            profile = self.recipes[name]['observation']
            try:
                positions = observation_pose(self.observations, profile)
                for key in ('prepare_timeout_s', 'observation_settle_s'):
                    value = float(self.get_parameter(key).value)
                    if not math.isfinite(value) or value <= 0.0:
                        raise ValueError(f'{key} must be positive and finite')
            except (TypeError, ValueError) as exc:
                return self.respond(response, False, str(exc))
            errors = self.system_errors()
            if not self.reset_observations_client.service_is_ready():
                errors.append('perception reset service unavailable; start Step 2')
            if errors:
                return self.respond(response, False, '; '.join(errors))
            self.running = True
            self.cancelled = False
            self.stage = 'PREPARING'
            self.current_observation = ''
        threading.Thread(target=self.prepare_observation,
                         args=(name, profile, positions), daemon=True).start()
        return self.respond(response, True, f'{name.upper()}_PREPARE_STARTED')

    def prepare_observation(self, name, profile, positions):
        """Move to observation pose, reset perception, and wait to lock a fresh stable target."""
        try:
            self.set_state(f'{name.upper()}_MOVING_TO_{profile.upper()}')
            self.observation_motion = True
            if not self.move_joints(positions, f'pnp_observe_{profile}'):
                raise RuntimeError(f'failed to reach {profile}')
            # Some recorded observation poses also specify the gripper state.
            # This is used for cereal_closed and remains opt-in for all other
            # recipes, whose observation movement must not touch the gripper.
            gripper_m = self.recipes[name].get('poses', {}).get(
                'observation_gripper_m')
            if gripper_m is not None:
                gripper_m = float(gripper_m)
                if not math.isfinite(gripper_m) or not 0.0 <= gripper_m <= 0.12:
                    raise RuntimeError(
                        f'{name} observation gripper width must be within [0, 0.12]')
                self.set_state(f'{name.upper()}_SETTING_OBSERVATION_GRIPPER')
                if not self.command_gripper(gripper_m):
                    raise RuntimeError(f'failed to set {name} observation gripper width')
            self.observation_motion = False
            time.sleep(float(self.get_parameter('observation_settle_s').value))
            # The detector discards pre-reset color/depth frames and its complete
            # stability window. The coordinator independently rejects old poses.
            with self.data_lock:
                self.minimum_target_stamp_ns = self.get_clock().now().nanoseconds
                for obj in self.objects:
                    self.targets[obj] = None
                    self.target_times[obj] = 0.0
                    self.stable[obj] = False
            reset_result = self.wait_future(
                self.reset_observations_client.call_async(Trigger.Request()), 5.0)
            if reset_result is None or not reset_result.success:
                raise RuntimeError('failed to reset perception after observation motion')
            self.set_state(f'{name.upper()}_WAITING_FOR_FRESH_TARGET')
            deadline = time.monotonic() + float(self.get_parameter('prepare_timeout_s').value)
            while rclpy.ok() and time.monotonic() < deadline:
                self.ensure_not_cancelled()
                target = self.fresh_stable_target(name)
                if target is not None and self.valid_target(target):
                    # Freeze the exact stable pose selected by the user. Later
                    # detector updates must not move the object used by Pick.
                    with self.motion_lock:
                        if self.selected_object != name:
                            raise RuntimeError('selection changed while acquiring target')
                        self.locked_object = name
                        self.locked_target = target
                    completion_observation = profile
                    completion_state = f'{name.upper()}_TARGET_LOCKED'
                    return
                time.sleep(0.05)
            raise RuntimeError(f'no fresh stable {name} at {profile}; check model and visibility')
        except Exception as exc:
            completion_observation = ''
            completion_state = ('CANCELLED' if self.cancelled else
                                f'PREPARE_ERROR: {exc}; select again or retry prepare')
        finally:
            self.observation_motion = False
            self.finish_motion('IDLE', completion_state, observation=completion_observation)
