"""Terminal selection and the two-action public contract."""
from types import SimpleNamespace as S

from piper_restaurant_manipulation.restaurant_object_selector import SelectionResetPrompt
from piper_restaurant_manipulation.restaurant_grab_coordinator import RestaurantGrabCoordinator as Coordinator


def test_action_goal_rejects_only_when_a_motion_is_running():
    host = S(motion_lock=__import__('threading').Lock(), running=False,
             active_action_goal_handle=None)
    assert Coordinator.action_goal_callback(host, None).name == 'ACCEPT'
    host.running = True
    assert Coordinator.action_goal_callback(host, None).name == 'REJECT'


def test_selector_reprints_prompt_after_selection_is_cleared():
    output = []
    tracker = SelectionResetPrompt('milk/lemon', output=lambda *args, **kwargs: output.append(args[0]))
    tracker.on_selection(S(data='lemon'))
    tracker.on_state(S(data='IDLE'))
    tracker.on_selection(S(data=''))
    assert len(output) == 1
    assert 'Reset complete' in output[0]
