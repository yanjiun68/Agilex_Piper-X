"""Dedicated rack-push motion using the two recorded safe joint poses."""


class RackPushStrategy:
    """Push the rack back without perception-driven Cartesian motion."""

    def run_rack_push(self):
        """Push the rack using either recorded joint poses or detection-guided push mode."""
        try:
            push = self.recipes['rack']['rack_push']
            if str(push.get('mode', 'recorded')).strip() == 'detection_guided':
                preplace = self.recipes['rack']['poses']['preplace_joint_positions']
                self.set_state('RACK_PUSH_MOVING_TO_PREPLACE')
                if not self.move_joints(preplace, 'pnp_rack_push_preplace'):
                    raise RuntimeError('failed to reach rack-push preplace pose')
                self.push_detected_rack()
                self.set_state('RACK_PUSH_RETURNING_HOME')
                if not self.move_joints([0.0] * 6, 'pnp_rack_push_home'):
                    raise RuntimeError('failed to return home after rack push')
                self.finish_motion('IDLE', 'RACK_PUSHED', observation='')
                return
            start = [float(value) for value in push['start_joint_positions']]
            finish = [float(value) for value in push['finish_joint_positions']]
            self.set_state('RACK_PUSH_MOVING_TO_START')
            if not self.move_joints(start, 'pnp_rack_push_start'):
                raise RuntimeError('failed to reach rack-push start pose')
            self.set_state('RACK_PUSH_CLOSING_GRIPPER')
            if not self.command_gripper(float(push['gripper_close_m'])):
                raise RuntimeError('failed to close gripper before rack push')
            self.set_state('RACK_PUSH_MOVING_TO_FINISH')
            if not self.move_joints(finish, 'pnp_rack_push_finish'):
                raise RuntimeError('failed to reach rack-push finish pose')
            # Leave the gripper closed while departing.  Only after the
            # recorded push pose has been reached may the arm return home.
            self.set_state('RACK_PUSH_RETURNING_HOME')
            if not self.move_joints([0.0] * 6, 'pnp_rack_push_home'):
                raise RuntimeError('failed to return home after rack push')
            self.finish_motion('IDLE', 'RACK_PUSHED', observation='')
        except Exception as exc:
            self.finish_motion(
                'ERROR', 'CANCELLED' if self.cancelled else f'RACK_PUSH_ERROR: {exc}',
                observation='')
