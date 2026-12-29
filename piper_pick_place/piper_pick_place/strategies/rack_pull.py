"""Dedicated rack-pull motion executed after a fresh rack target is locked."""
import math

class RackPullStrategy:
    """Contact the rack's arm-nearest edge and pull it without gripper IO."""

    def require_rack_pull_j6(self, marker, target_rad, tolerance_rad, phase):
        """Do not continue Rack Pull unless fresh hardware feedback keeps J6 fixed."""
        held = self.wait_for_joint_angle(marker, 6, target_rad, tolerance_rad)
        if held is None:
            raise RuntimeError(f'no fresh joint6 feedback {phase}; refusing rack pull')
        if not held:
            raise RuntimeError(
                f'joint6 left required hold angle {target_rad * 180.0 / math.pi:.0f} degrees '
                f'{phase}; refusing rack pull')

    def run_rack_pull(self):
        """Engage rack, retract via J2/J3/J4 holding J6, raise J2, and return home."""
        try:
            target = self.locked_target
            if target is None or not self.valid_target(target):
                raise RuntimeError('locked rack target is invalid')
            pull = self.recipes['rack']['rack_pull']
            # First reach the recorded lower Rack engagement posture.  Its
            # J6=-87 degrees is the fixed wrist angle for the direct pull
            # that follows.  There is deliberately no additional alignment
            # or descent planning step after this recorded pose.
            engage_positions = [float(value) for value in pull['engage_joint_positions']]
            tolerance = float(pull['joint6_tolerance_rad'])
            self.set_state('RACK_PULL_MOVING_TO_ENGAGE_POSE')
            feedback_marker = self.arm_feedback_marker()
            if not self.move_joints(engage_positions, 'pnp_rack_pull_engage'):
                raise RuntimeError('failed to reach rack-pull engagement pose')
            self.require_rack_pull_j6(
                feedback_marker, float(pull['j6_hold_rad']), tolerance,
                'after reaching engagement pose')

            # The detector is still required to prove a fresh rack is present
            # before engagement.  Once the jaws are inside the rack, a TCP
            # position/Cartesian goal is under-constrained at this wrist
            # posture and has repeatedly failed IK.  Use the model-derived
            # base-frame -X retraction instead.  Its recorded endpoint has
            # only J2/J3/J4 changed; J6 is kept fixed at every trajectory
            # point, which is the contact-orientation safety requirement.
            retraction = [float(value) for value in pull['pull_joint_positions']]
            distance = float(pull['pull_toward_arm_m'])
            self.set_state(
                f'RACK_PULL_RETRACTING_NEGATIVE_X_{distance * 100.0:G}CM_'
                'WITH_J2_J3_J4')
            feedback_marker = self.arm_feedback_marker()
            if not self.move_joints_holding_joint6(
                    retraction, engage_positions, tolerance):
                raise RuntimeError(
                    'failed calibrated negative-X retraction using joint2/joint3/joint4')
            self.require_rack_pull_j6(
                feedback_marker, float(pull['j6_hold_rad']), tolerance,
                'after calibrated negative-X retraction')
            post_pull = [float(value) for value in pull['post_pull_joint_positions']]
            joint2_delta_deg = ((post_pull[1] - retraction[1]) * 180.0 / math.pi)
            self.set_state(
                f'RACK_PULL_RAISING_JOINT2_{abs(joint2_delta_deg):G}DEG_BEFORE_HOME')
            feedback_marker = self.arm_feedback_marker()
            if not self.move_joints_holding_joint6(post_pull, retraction, tolerance):
                raise RuntimeError('failed to raise joint2 before returning home after rack pull')
            self.require_rack_pull_j6(
                feedback_marker, float(pull['j6_hold_rad']), tolerance,
                'after raising joint2 before home')
            self.set_state('RACK_PULL_RETURNING_HOME')
            if not self.move_joints([0.0] * 6, 'pnp_rack_pull_home'):
                raise RuntimeError('failed to return home after rack pull')
            self.finish_motion('IDLE', 'RACK_PULLED_HOME', observation='')
        except Exception as exc:
            self.finish_motion(
                'ERROR', 'CANCELLED' if self.cancelled else f'RACK_PULL_ERROR: {exc}',
                observation='')
