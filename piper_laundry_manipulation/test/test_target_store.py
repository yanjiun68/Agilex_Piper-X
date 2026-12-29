from threading import Lock
from types import SimpleNamespace

from piper_laundry_manipulation.services.target_store import TargetStore


def pose(stamp_ns, frame='arm_base_link'):
    return SimpleNamespace(header=SimpleNamespace(
        stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000,
                              nanosec=stamp_ns % 1_000_000_000),
        frame_id=frame))


def test_reset_rejects_a_target_captured_before_the_new_observation():
    clock = [2_000_000_000]
    monotonic = [10.0]
    store = TargetStore(('crumpled_shirt',), Lock(), lambda: clock[0], lambda: monotonic[0])

    store.update_target('crumpled_shirt', pose(1_500_000_000))
    store.update_stable('crumpled_shirt', True)
    assert store.fresh_stable_target('crumpled_shirt', 2.0, 'arm_base_link') is not None

    store.reset('crumpled_shirt')
    store.update_target('crumpled_shirt', pose(1_900_000_000))
    store.update_stable('crumpled_shirt', True)
    assert store.fresh_stable_target('crumpled_shirt', 2.0, 'arm_base_link') is None

    clock[0] = 2_100_000_000
    store.update_target('crumpled_shirt', pose(2_100_000_000))
    assert store.fresh_stable_target('crumpled_shirt', 2.0, 'arm_base_link') is not None
