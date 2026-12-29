"""Independent workflow for picking a shirt from the laundry basket."""
import threading

from piper_laundry_manipulation.models.workflow_config import PickBasketConfig
from piper_laundry_manipulation.models.workflow_state import PickBasketStep
from piper_laundry_manipulation.workflows.base import Workflow


class PickBasketWorkflow(Workflow):
    """Observe a crumpled shirt in the basket, grasp at depth standoff, and hold."""

    operation_name = 'pick_basket'

    def succeeded(self, state, stage):
        """Return true once the arm is holding the shirt at the post-grasp pose."""
        return (state == PickBasketStep.HOLDING.value and stage == 'HOLDING')

    def begin(self):
        """Validate config and system readiness, then start `run()` on a daemon thread."""
        with self.node.motion_lock:
            if self.node.running:
                return False, 'motion busy'
            try:
                PickBasketConfig.from_node(self.node)
            except RuntimeError as exc:
                return False, str(exc)
            errors = self.system_errors(require_perception=True)
            if errors:
                return False, '; '.join(errors)
            self.node.running = True
            self.node.cancelled = False
            self.node.stage = PickBasketStep.MOVING_TO_OBSERVATION.value
        threading.Thread(target=self.run, daemon=True).start()
        return True, 'PICK_BASKET_STARTED'

    def run(self):
        """Execute observation, fresh target lock, depth preapproach, grasp, and carry."""
        try:
            config = PickBasketConfig.from_node(self.node)
            self.state(PickBasketStep.MOVING_TO_OBSERVATION)
            if not self.motion.move_joints(
                    config.observation_joints, 'laundry_pick_basket_observation_pose'):
                raise RuntimeError('failed to reach pick_basket observation pose')
            shirt = self.reset_and_wait_for_target(
                'crumpled_shirt', config.target_timeout_s,
                PickBasketStep.RESETTING_OBSERVATION,
                PickBasketStep.WAITING_FOR_TARGET)
            self.state(PickBasketStep.OPENING_GRIPPER)
            if not self.motion.command_gripper(
                    self.node.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper before pick_basket approach')
            preapproach = self.depth_standoff_pose(
                shirt, config.preapproach_m, 'before pick_basket depth preapproach')
            self.state(
                f'PICK_BASKET_MOVING_TO_SHIRT_DEPTH_PREAPPROACH_{config.preapproach_m * 100.0:G}CM')
            if not self.motion.move_pose(preapproach, 0.10, 0.10):
                raise RuntimeError('failed to reach pick_basket crumpled shirt depth preapproach')
            self.state(PickBasketStep.CLOSING_GRIPPER)
            if not self.motion.command_gripper(
                    self.node.get_parameter('gripper_closed_m').value):
                raise RuntimeError('failed to close gripper on pick_basket crumpled shirt')
            self.state(PickBasketStep.MOVING_TO_POST_GRASP)
            if not self.motion.move_joints(
                    config.post_grasp_joints, 'laundry_pick_basket_post_grasp_pose'):
                raise RuntimeError('failed to reach pick_basket post-grasp pose')
            completion_stage, completion_state = 'HOLDING', PickBasketStep.HOLDING.value
        except Exception as exc:
            completion_stage = 'ERROR'
            completion_state = ('CANCELLED' if self.node.cancelled else f'ERROR: {exc}')
        finally:
            self.node.finish_motion(completion_stage, completion_state)
