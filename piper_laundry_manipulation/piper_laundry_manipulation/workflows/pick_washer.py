"""Independent workflow for picking a shirt from the washing machine."""
import threading

from piper_laundry_manipulation.models.workflow_config import PickWasherConfig
from piper_laundry_manipulation.models.workflow_state import PickWasherStep
from piper_laundry_manipulation.workflows.base import Workflow


class PickWasherWorkflow(Workflow):
    """Observe a crumpled shirt in the washer, approach in two stages, grasp, and return home."""

    operation_name = 'pick_washer'

    def succeeded(self, state, stage):
        """Return true once the shirt is grasped and the arm has returned home."""
        return (state == PickWasherStep.RETURNED_HOME.value and stage == 'IDLE')

    def begin(self):
        """Validate config and system readiness, then start `run()` on a daemon thread."""
        with self.node.motion_lock:
            if self.node.running:
                return False, 'motion busy'
            try:
                PickWasherConfig.from_node(self.node)
            except RuntimeError as exc:
                return False, str(exc)
            errors = self.system_errors(require_perception=True)
            if errors:
                return False, '; '.join(errors)
            self.node.running = True
            self.node.cancelled = False
            self.node.stage = PickWasherStep.MOVING_TO_OBSERVATION.value
        threading.Thread(target=self.run, daemon=True).start()
        return True, 'PICK_WASHER_STARTED'

    def run(self):
        """Execute observation, target lock, two-stage depth approach, grasp, and return home."""
        try:
            config = PickWasherConfig.from_node(self.node)
            self.state(PickWasherStep.MOVING_TO_OBSERVATION)
            if not self.motion.move_joints(
                    config.observation_joints, 'laundry_pick_washer_observation_pose'):
                raise RuntimeError('failed to reach pick_washer observation pose')
            shirt = self.reset_and_wait_for_target(
                'crumpled_shirt', config.target_timeout_s,
                PickWasherStep.RESETTING_OBSERVATION,
                PickWasherStep.WAITING_FOR_TARGET)
            self.state(PickWasherStep.OPENING_GRIPPER)
            if not self.motion.command_gripper(
                    self.node.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper before pick_washer approach')
            approach = self.depth_standoff_pose(shirt, config.approach_m, '13 cm approach')
            self.state(f'PICK_WASHER_MOVING_TO_SHIRT_APPROACH_{config.approach_m * 100.0:G}CM')
            if not self.motion.move_pose(approach, 0.10, 0.10):
                raise RuntimeError('failed to reach pick_washer 13 cm shirt approach')
            preapproach = self.depth_standoff_pose(shirt, config.preapproach_m, '2 cm preapproach')
            self.state(
                f'PICK_WASHER_MOVING_TO_SHIRT_PREAPPROACH_{config.preapproach_m * 100.0:G}CM')
            if not self.motion.move_pose(preapproach, 0.10, 0.10):
                raise RuntimeError('failed to reach pick_washer 2 cm shirt preapproach')
            self.state(PickWasherStep.CLOSING_GRIPPER)
            if not self.motion.command_gripper(
                    self.node.get_parameter('gripper_closed_m').value):
                raise RuntimeError('failed to close gripper on pick_washer crumpled shirt')
            self.state(PickWasherStep.RETURNING_TO_OBSERVATION)
            if not self.motion.move_joints(
                    config.observation_joints, 'laundry_pick_washer_return_pose'):
                raise RuntimeError('failed to return to pick_washer observation pose')
            self.state(PickWasherStep.RETURNING_HOME)
            if not self.motion.move_joints(
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 'laundry_pick_washer_home'):
                raise RuntimeError('failed to return home after pick_washer')
            completion_stage, completion_state = 'IDLE', PickWasherStep.RETURNED_HOME.value
        except Exception as exc:
            completion_stage = 'ERROR'
            completion_state = ('CANCELLED' if self.node.cancelled else f'ERROR: {exc}')
        finally:
            self.node.finish_motion(completion_stage, completion_state)
