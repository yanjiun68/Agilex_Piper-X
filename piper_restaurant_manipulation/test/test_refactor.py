"""Hardware-free regression checks. Never create a ROS node or action client."""
import copy
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace as S

import pytest
import yaml
from geometry_msgs.msg import PoseStamped, TransformStamped
from moveit_msgs.action import MoveGroup
from std_srvs.srv import Trigger

from piper_restaurant_manipulation.configuration import (
    basic_grasp_errors, load_mapping, load_recipes, observation_pose, perception_classes,
)
from piper_restaurant_manipulation.motion import MotionMixin
from piper_restaurant_manipulation.observation import ObservationMixin
from piper_restaurant_manipulation.restaurant_grab_coordinator import RestaurantGrabCoordinator as Coordinator
from piper_restaurant_manipulation.strategies.side_grasp import SideGraspStrategy
from piper_restaurant_manipulation.strategies.top_down import TopDownStrategy
from piper_restaurant_manipulation.strategies.fruit_aim import FruitAimStrategy

ROOT = Path(__file__).resolve().parents[1]
LEGACY = json.loads((Path(__file__).parent / 'fixtures/legacy_calibration.json').read_text())
RECIPES = load_recipes(ROOT / 'config/restaurant_grasp_recipes.yaml')
GRABMILK = [0.0, 0.8783369460661464, -0.5027595443294866,
            -0.007557275661135447, -0.2352529298763157,
            -0.007696902001294993]
FOOD_CLASSES = ['apple', 'banana', 'strawberry', 'lemon', 'mustard_sauce',
                'chilli_sauce', 'chips', 'pocky', 'sardin']
OBS = load_mapping(ROOT / 'config/restaurant_observation.yaml', 'observation_poses')


def pose(x=0.5, y=0.0, z=0.2, stamp=1):
    """Build an arm_base_link PoseStamped test fixture with unit orientation."""
    result = PoseStamped()
    result.header.frame_id = 'arm_base_link'
    result.header.stamp.sec = stamp
    result.pose.position.x, result.pose.position.y, result.pose.position.z = x, y, z
    result.pose.orientation.w = 1.0
    return result


class Host(SideGraspStrategy, TopDownStrategy, FruitAimStrategy,
           ObservationMixin, MotionMixin):
    """In-memory mock host recording motion commands without ROS or hardware."""
    respond = staticmethod(Coordinator.respond)
    fresh_stable_target = Coordinator.fresh_stable_target
    on_object_target = Coordinator.on_object_target
    start_recipe_errors = Coordinator.start_recipe_errors
    select_object = Coordinator.select_object
    finish_motion = Coordinator.finish_motion
    object_place_positions = Coordinator.object_place_positions

    def __init__(self, name='milk'):
        self.recipes = copy.deepcopy(RECIPES)
        self.objects = tuple(self.recipes)
        self.aliases = {name: name for name in self.recipes}
        self.params = dict(LEGACY['pick'], prepare_timeout_s=0.01, observation_settle_s=0.001)
        self.watch_positions = observation_pose(OBS, 'watch_front')
        self.observations = copy.deepcopy(OBS)
        self.current_observation = 'watch_front'
        self.minimum_target_stamp_ns = 0
        self.now_ns = 10000000000
        self.selected_object = self.locked_object = name
        self.locked_target = pose()
        self.targets = {key: pose() for key in self.objects}
        self.target_times = {key: time.monotonic() for key in self.objects}
        self.stable = {key: True for key in self.objects}
        self.data_lock, self.motion_lock = threading.Lock(), threading.Lock()
        self.running = self.cancelled = False
        self.stage = 'IDLE'
        self.commands, self.states = [], []
        self.joints = {f'joint{i}': 0.0 for i in range(1, 7)}
        self.transform = TransformStamped()
        self.transform.transform.translation.x = 0.3
        self.transform.transform.translation.z = 0.2
        self.transform.transform.rotation.w = 1.0
        self.start_handlers = {'side_grasp': self.run_side_grasp,
                               'top_down': self.run_top_down_grasp,
                               'fruit_aim': self.run_fruit_aim}
        self.selection_pub = S(publish=lambda message: None)
        self.reset_observations_client = S(service_is_ready=lambda: True)

    def get_parameter(self, key):
        return S(value=self.params[key])

    def get_clock(self):
        return S(now=lambda: S(nanoseconds=self.now_ns, to_msg=lambda: pose(stamp=10).header.stamp))

    def get_logger(self):
        return S(info=lambda text: None, error=lambda text: None)

    def set_state(self, state):
        self.states.append(state)

    def system_errors(self):
        return []

    def current_tcp_transform(self, context):
        return copy.deepcopy(self.transform)

    def move_joints(self, values, name):
        self.commands.append(('joints', list(values)))
        self.joints.update({f'joint{i}': value for i, value in enumerate(values, 1)})
        return True

    def move_joints_holding_joint5(self, values, fixed_positions, tolerance):
        self.commands.append(('joints_holding_joint5', list(values)))
        self.joints.update({f'joint{i}': value for i, value in enumerate(values, 1)})
        return True

    def command_gripper(self, width):
        self.commands.append(('gripper', width))
        return True

    def move_pose(self, target, *args):
        self.commands.append(('pose', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        self.transform.transform.rotation = copy.deepcopy(target.pose.orientation)
        return True

    def move_position(self, target):
        self.commands.append(('position', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        return True

    def move_cartesian(self, target, *args):
        self.commands.append(('cartesian', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        self.transform.transform.rotation = copy.deepcopy(target.pose.orientation)
        return True


@pytest.mark.parametrize('name', ['milk', 'cup'])
def test_shared_grabmilk_pregrasp_is_used(name):
    # Verify milk and cup run the full side-grasp command sequence using shared grabmilk pregrasp.
    host = Host(name)
    host.run_side_grasp()
    assert host.stage == 'HOLDING', host.states
    expected = ['joints', 'joints', 'gripper', 'pose', 'cartesian', 'gripper', 'joints']
    assert [item[0] for item in host.commands] == expected
    old = LEGACY['recipes'][name]
    shift = 0
    expected_pregrasp = RECIPES[name]['poses']['pregrasp_joint_positions']
    assert host.commands[shift][1] == expected_pregrasp
    assert host.commands[2 + shift][1] == old['gripper']['open_m']
    preapproach_x, final_x = (0.455, 0.475)
    assert host.commands[3 + shift][1].pose.position.x == pytest.approx(preapproach_x)
    assert host.commands[4 + shift][1].pose.position.x == pytest.approx(final_x)
    assert host.commands[5 + shift][1] == old['gripper']['grasp_m']
    assert host.commands[6 + shift][1] == host.watch_positions


def test_calibration_values_and_distance_semantics_preserved():
    # Regression guard locking calibrated watch_front, grabmilk, and milk/cup gripper widths.
    assert observation_pose(OBS, 'watch_front') == [
        0.0019024088846738192,
        0.8625940762131575,
        -1.0159212510008593,
        0.0,
        0.5812819073767115,
        0.0,
    ]
    for name in ('milk', 'cup'):
        assert RECIPES[name]['poses']['pregrasp_joint_positions'] == GRABMILK
    for name in ('milk', 'cup'):
        assert RECIPES[name]['gripper'] == LEGACY['recipes'][name]['gripper']


def test_chilli_sauce_uses_a_short_side_approach():
    path = RECIPES['chilli_sauce']['path']
    assert path['preapproach_clearance_m'] == 0.03
    assert path['advance_distance_m'] == 0.02
    assert path['maintain_tcp_orientation_during_grasp'] is True
    assert path['grasp_orientation_tolerance_rad'] == 0.02
    assert RECIPES['chilli_sauce']['poses']['joint5_zero_before_release'] is True


@pytest.mark.parametrize('name,grasp_m,initial_descent_m', [
    ('cereal', 0.060, 0.0), ('pocky', 0.033, 0.05),
])
def test_cereal_and_pocky_use_chilli_sauce_motion_with_calibrated_gripper(
        name, grasp_m, initial_descent_m):
    recipe = RECIPES[name]
    chilli = RECIPES['chilli_sauce']
    assert recipe['enabled'] and recipe['calibrated'] and recipe['perception_enabled']
    assert recipe['observation'] == chilli['observation'] == 'watch_front'
    assert recipe['start_handler'] == chilli['start_handler'] == 'side_grasp'
    assert recipe['camera_right_offset_m'] == chilli['camera_right_offset_m']
    poses = dict(recipe['poses'])
    assert poses.pop('place_initial_descent_m', 0.0) == initial_descent_m
    assert poses == chilli['poses']
    assert recipe['gripper'] == {'open_m': chilli['gripper']['open_m'], 'grasp_m': grasp_m}
    assert recipe['path'] == chilli['path']


def test_milk_and_cup_use_chilli_sauce_pick_motion():
    chilli = RECIPES['chilli_sauce']
    for name in ('milk', 'cup'):
        recipe = RECIPES[name]
        assert recipe['start_handler'] == chilli['start_handler'] == 'side_grasp'
        assert recipe['poses']['pregrasp_name'] == chilli['poses']['pregrasp_name'] == 'grabmilk'
        assert recipe['poses']['pregrasp_joint_positions'] == (
            chilli['poses']['pregrasp_joint_positions'])
        assert recipe['path'] == chilli['path']


def test_requested_place_objects_zero_joint5_before_release():
    chilli_place = RECIPES['chilli_sauce']['poses']
    for name in ('milk', 'cup', 'mustard_sauce', 'chips'):
        assert RECIPES[name]['poses']['place_joint_positions'] == (
            chilli_place['place_joint_positions'])
        assert RECIPES[name]['poses']['joint5_zero_before_release'] is True
        assert RECIPES[name]['poses']['pregrasp_joint_positions'][4] == GRABMILK[4]
        assert RECIPES[name]['poses']['place_joint_positions'][4] == (
            chilli_place['place_joint_positions'][4])
        path = RECIPES[name]['path']
        assert path['maintain_tcp_orientation_during_grasp'] is True
        assert path['grasp_orientation_tolerance_rad'] == 0.02


def test_all_enabled_grasps_shift_left_in_camera_frame():
    for name, recipe in RECIPES.items():
        if recipe.get('enabled') and recipe.get('calibrated'):
            assert recipe['camera_right_offset_m'] == -0.015, name


def test_requested_side_grasps_allow_free_joint5_but_hold_tcp_orientation():
    for name in ('chilli_sauce', 'chips', 'mustard_sauce', 'cup', 'milk'):
        recipe = RECIPES[name]
        assert recipe['poses']['pregrasp_joint_positions'][4] == GRABMILK[4]
        assert 'lock_joint5_after_pregrasp' not in recipe['poses']
        assert 'fixed_joint_indices' not in recipe['path']
        assert 'fixed_joint_tolerance_rad' not in recipe['path']
        assert 'prefer_joint2_joint3_for_preapproach' not in recipe['path']
        assert 'joint5_preapproach_tolerance_rad' not in recipe['path']
        assert recipe['path']['maintain_tcp_orientation_during_grasp'] is True
        assert recipe['path']['grasp_orientation_tolerance_rad'] == 0.02


def test_recipe_changes_drive_milk_and_new_can_without_name_branch():
    # Verify side_grasp uses recipe geometry generically with no hardcoded object-name branches.
    for name in ('milk', 'can'):
        host = Host(name)
        host.recipes[name] = copy.deepcopy(RECIPES['milk'])
        recipe = host.recipes[name]
        recipe['path']['preapproach_clearance_m'] = 0.08
        recipe['path']['advance_distance_m'] = 0.03
        recipe['gripper']['grasp_m'] = 0.06
        host.run_side_grasp()
        assert host.stage == 'HOLDING'
        assert host.commands[3][1].pose.position.x == pytest.approx(0.405)
        assert host.commands[4][1].pose.position.x == pytest.approx(0.435)
        assert host.commands[5] == ('gripper', 0.06)


def test_examples_cannot_start_even_with_visible_targets():
    for name in ('can',):
        host = Host(name)
        errors = host.start_recipe_errors(name)
        assert any('disabled' in error for error in errors)
        assert not host.commands
    assert perception_classes(RECIPES) == ['milk', 'cereal', 'cup', 'tray'] + FOOD_CLASSES
    for name in ('apple', 'banana', 'strawberry', 'lemon', 'sardin'):
        assert RECIPES[name]['enabled'] and RECIPES[name]['calibrated']


def test_enabled_but_unmeasured_recipe_rejected():
    for name in ('can',):
        host = Host(name)
        host.recipes[name].update(enabled=True, calibrated=True, perception_enabled=True)
        assert host.start_recipe_errors(name)
    invalid = copy.deepcopy(RECIPES['milk'])
    invalid['poses']['pregrasp_joint_positions'][0] = math.nan
    assert basic_grasp_errors(invalid)


def test_apple_uses_the_fruit_watch_table_calibration():
    host = Host('apple')
    response = host.prepare(Trigger.Request(), Trigger.Response())
    assert response.success
    assert host.commands == [('joints', observation_pose(OBS, 'watch_table'))]


def test_banana_uses_chips_side_grasp():
    host = Host('banana')
    recipe = host.recipes['banana']
    assert recipe['start_handler'] == 'side_grasp'
    host.run_side_grasp()

    assert host.stage == 'HOLDING', host.states
    assert [command[0] for command in host.commands] == [
        'joints', 'joints', 'gripper', 'pose', 'cartesian', 'cartesian',
        'gripper', 'joints']
    assert host.commands[5][1].pose.position.z == pytest.approx(0.17)


@pytest.mark.parametrize('name,grasp_m', [
    ('apple', 0.078),
    ('banana', 0.042),
    ('strawberry', 0.038),
    ('lemon', 0.066),
    ('sardin', 0.082),
])
def test_requested_fruits_share_chips_side_grasp_geometry(name, grasp_m):
    recipe = RECIPES[name]
    chips = RECIPES['chips']
    fruit_pregrasp = [
        0.0, 0.4159119607502488, -0.265621658861017,
        0.0, 0.16917476439581036, 0.0,
    ]
    assert recipe['enabled'] and recipe['calibrated']
    assert recipe['observation'] == 'watch_table'
    assert recipe['start_handler'] == chips['start_handler'] == 'side_grasp'
    assert recipe['camera_right_offset_m'] == chips['camera_right_offset_m']
    assert recipe['poses']['pregrasp_name'] == chips['poses']['pregrasp_name']
    assert recipe['poses']['pregrasp_joint_positions'] == fruit_pregrasp
    assert recipe['path']['post_final_descent_m'] == 0.03
    fruit_path = dict(recipe['path'])
    fruit_path.pop('post_final_descent_m')
    assert fruit_path == chips['path']
    assert recipe['gripper'] == {'open_m': 0.0995, 'grasp_m': grasp_m}
    assert Host(name).start_recipe_errors(name) == []


def test_top_alignment_keeps_xy_error_separate_from_tool_tilt():
    # Verify top_alignment_error reports XY offset, Z standoff, and tool tilt independently.
    host = Host('lemon')
    transform = TransformStamped()
    transform.transform.translation.x = 0.5
    transform.transform.translation.y = 0.0
    transform.transform.translation.z = 0.3024
    tilt = math.pi - 0.1285
    transform.transform.rotation.y = math.sin(tilt / 2.0)
    transform.transform.rotation.w = math.cos(tilt / 2.0)

    xy, height, angle = host.top_alignment_error(
        transform, [0.5, 0.0, 0.2], [0.0, 0.0, 1.0], 0.10)

    assert xy == pytest.approx(0.0)
    assert height == pytest.approx(0.0024)
    assert angle == pytest.approx(0.1285)


def test_fruit_tcp_target_refresh_rejects_pre_alignment_samples():
    # Verify fresh target locking ignores pre-alignment and duplicate-timestamp frames.
    host = Host('lemon')
    targets = iter([pose(stamp=9), pose(stamp=10), pose(stamp=10), pose(stamp=11)])
    host.fresh_stable_target = lambda _name: next(targets)

    target = host.wait_for_fresh_stable_fruit_target(
        'lemon', not_before_ns=10_000_000_000, required=2, timeout_s=0.2)

    assert target.header.stamp.sec == 11
    assert host.states[-2:] == [
        'LEMON_TCP_TARGET_STABLE_1_OF_2', 'LEMON_TCP_TARGET_STABLE_2_OF_2']


def test_prepare_moves_without_initial_detection_then_rejects_old_data(monkeypatch):
    host = Host('milk')
    host.targets = dict.fromkeys(host.objects)
    host.stable = dict.fromkeys(host.objects, False)
    host.reset_observations_client.call_async = lambda request: S(success=True)
    host.wait_future = lambda result, timeout: result
    monkeypatch.setattr('piper_restaurant_manipulation.observation.rclpy.ok', lambda: True)
    original_fresh = host.fresh_stable_target

    def fresh(name):
        host.on_object_target(name, pose(stamp=1))  # queued before the move
        assert host.targets[name] is None
        host.now_ns = 11000000000
        host.on_object_target(name, pose(stamp=11))
        host.stable[name] = True
        return original_fresh(name)

    host.fresh_stable_target = fresh
    host.prepare_observation('milk', 'watch_front', host.watch_positions)
    assert host.commands[0][0] == 'joints'
    assert host.current_observation == 'watch_front'
    assert host.states[-1] == 'MILK_TARGET_LOCKED'
    assert host.stage == 'IDLE' and not host.running


def test_prepare_timeout_is_retryable_and_does_not_grasp(monkeypatch):
    # Verify prepare timeout resets cleanly to IDLE without issuing any grasp command.
    host = Host()
    host.reset_observations_client.call_async = lambda request: S(success=True)
    host.wait_future = lambda result, timeout: result
    monkeypatch.setattr('piper_restaurant_manipulation.observation.rclpy.ok', lambda: True)
    host.prepare_observation('milk', 'watch_front', host.watch_positions)
    assert host.stage == 'IDLE' and not host.running
    assert host.current_observation == ''
    assert host.states[-1].startswith('PREPARE_ERROR')
    assert len(host.commands) == 1


def test_apple_top_down_simulated_geometry_only():
    host = Host('apple')
    # Synthetic test geometry, deliberately never written to a runtime recipe.
    recipe = host.recipes['apple']
    recipe['start_handler'] = 'top_down'
    recipe['poses']['pregrasp_joint_positions'] = [0.0] * 6
    recipe['gripper'] = {'open_m': 0.09, 'grasp_m': 0.05}
    recipe['path'] = dict(preapproach_clearance_m=0.08, advance_distance_m=0.01,
                          grasp_offset_z_m=0.01,
                          lift_distance_m=0.10, orientation_xyzw=[1.0, 0.0, 0.0, 0.0])
    assert basic_grasp_errors(recipe) == []
    host.run_top_down_grasp()
    assert host.stage == 'HOLDING', host.states
    cartesian_z = [item[1].pose.position.z for item in host.commands if item[0] == 'cartesian']
    assert cartesian_z == pytest.approx([0.19, 0.29])


def test_fixed_joint_guard_rejects_bad_trajectory_without_execution():
    # Verify move_joint1_joint2_joint3_only aborts before execution if J4 moves past tolerance.
    host = Host()
    host.base_move_goal = lambda: MoveGroup.Goal()
    host.wait_future = lambda result, timeout: result
    calls = []
    trajectory = S(joint_trajectory=S(joint_names=[f'joint{i}' for i in range(1, 7)],
                                      points=[S(positions=[0.0, 0.0, 0.0, 0.1, 0.0, 0.0])]))
    outcome = S(result=S(error_code=S(val=1), planned_trajectory=trajectory))
    host.move_client = S(wait_for_server=lambda **kwargs: True,
                         send_goal_async=lambda goal: S(accepted=True, get_result_async=lambda: outcome))
    host.execute_client = S(wait_for_server=lambda **kwargs: True,
                            send_goal_async=lambda goal: calls.append(goal))
    assert not host.move_joint1_joint2_joint3_only([0.0] * 6, [0.0] * 6, 0.01)
    assert calls == []


def test_moving_blocks_selection():
    host = Host('apple')
    host.running = True
    response = host.select_object(S(object_name='milk'), Trigger.Response())
    assert not response.success



def test_prepare_service_accepts_missing_detection(monkeypatch):
    host = Host()
    host.targets = dict.fromkeys(host.objects)
    host.stable = dict.fromkeys(host.objects, False)
    workers = []
    monkeypatch.setattr('piper_restaurant_manipulation.observation.threading.Thread',
                        lambda **kwargs: S(start=lambda: workers.append(kwargs)))
    response = host.prepare(Trigger.Request(), Trigger.Response())
    assert response.success
    assert host.running and host.stage == 'PREPARING'
    assert len(workers) == 1
