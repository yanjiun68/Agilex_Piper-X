from piper_laundry_manipulation.models.workflow_config import PickWasherConfig
from piper_laundry_manipulation.models.workflow_state import PickWasherStep


class FakeParameter:
    def __init__(self, value):
        self.value = value


class FakeNode:
    values = {
        'pick_washer_joint_positions': [0.0, 1.3541486067448405, -1.1602425268482706,
                                        0.0, 0.5183802411348358, 0.0],
        'pick_washer_target_timeout_s': 15.0,
        'pick_washer_approach_m': 0.13,
        'pick_washer_preapproach_m': 0.02,
    }

    def get_parameter(self, name):
        return FakeParameter(self.values[name])


def test_pick_washer_configuration_and_terminal_step_are_explicit():
    config = PickWasherConfig.from_node(FakeNode())
    assert config.approach_m == 0.13
    assert config.preapproach_m == 0.02
    assert config.preapproach_m < config.approach_m
    assert PickWasherStep.RETURNED_HOME.value == 'PICK_WASHER_RETURNED_HOME'
