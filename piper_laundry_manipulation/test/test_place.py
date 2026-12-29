from piper_laundry_manipulation.models.workflow_state import PlaceStep


def test_place_steps_have_a_single_unambiguous_ordering_vocabulary():
    assert PlaceStep.MOVING_TO_PRE_RELEASE.value == 'PLACE_MOVING_TO_PRE_RELEASE'
    assert PlaceStep.MOVING_TO_RELEASE.value == 'PLACE_MOVING_TO_RELEASE'
    assert PlaceStep.RETURNED_HOME.value == 'PLACE_RETURNED_HOME'
