"""Observation is a motion phase that does not require a detected object."""
import math
import threading
import time

import rclpy
from std_srvs.srv import Trigger

from piper_restaurant_manipulation.configuration import observation_pose


class ObservationMixin:
    """Coordinator mixin for moving to an observation pose and locking a fresh stable target."""

    def prepare(self, _request, response):
        """Validate selection/readiness and launch observation motion on a background thread."""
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
        """Move to the observation pose, reset perception, and wait to lock a fresh target."""
        try:
            self.set_state(f'{name.upper()}_MOVING_TO_{profile.upper()}')
            self.observation_motion = True
            if not self.move_joints(positions, f'restaurant_observe_{profile}'):
                raise RuntimeError(f'failed to reach {profile}')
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
