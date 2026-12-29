"""Fixed two-pose Place workflow."""
import threading

from piper_laundry_manipulation.models.workflow_config import PlaceConfig
from piper_laundry_manipulation.models.workflow_state import PlaceStep
from piper_laundry_manipulation.workflows.base import Workflow


class PlaceWorkflow(Workflow):
    """Move through fixed pre-release and release joint poses, open gripper, and return home."""

    operation_name = 'place'

    def succeeded(self, state, stage):
        """Return true once the gripper has opened at release and the arm is home."""
        return state == PlaceStep.RETURNED_HOME.value and stage == 'IDLE'

    def begin(self):
        """Validate system readiness, then start `run()` on a daemon thread."""
        with self.node.motion_lock:
            if self.node.running:
                return False, 'motion busy'
            errors = self.system_errors()
            if errors:
                return False, '; '.join(errors)
            self.node.running = True
            self.node.cancelled = False
            self.node.stage = PlaceStep.MOVING_TO_PRE_RELEASE.value
        threading.Thread(target=self.run, daemon=True).start()
        return True, 'PLACE_STARTED'

    def run(self):
        """Execute pre-release, release, gripper open, and return-home motions."""
        try:
            config = PlaceConfig()
            self.state(PlaceStep.MOVING_TO_PRE_RELEASE)
            if not self.motion.move_joints(
                    config.pre_release_joints, 'laundry_place_pre_release'):
                raise RuntimeError('failed to reach the pre-release pose')
            self.state(PlaceStep.MOVING_TO_RELEASE)
            if not self.motion.move_joints(config.release_joints, 'laundry_place_release'):
                raise RuntimeError('failed to reach the release pose')
            self.state(PlaceStep.OPENING_GRIPPER)
            if not self.motion.command_gripper(
                    self.node.get_parameter('gripper_open_m').value):
                raise RuntimeError('failed to open gripper at the release pose')
            self.state(PlaceStep.RETURNING_HOME)
            if not self.motion.move_joints(
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 'laundry_place_home'):
                raise RuntimeError('failed to return home after Place')
            completion_stage, completion_state = 'IDLE', PlaceStep.RETURNED_HOME.value
        except Exception as exc:
            completion_stage, completion_state = 'ERROR', f'ERROR: {exc}'
        finally:
            self.node.finish_motion(completion_stage, completion_state)
