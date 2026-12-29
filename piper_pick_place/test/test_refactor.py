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

from piper_pick_place.configuration import (
    basic_grasp_errors, load_mapping, load_recipes, observation_pose, perception_classes,
)
from piper_pick_place.motion import MotionMixin
from piper_pick_place.observation import ObservationMixin
from piper_pick_place.pnp_grab_coordinator import PnPGrabCoordinator as Coordinator
from piper_pick_place.strategies.side_grasp import SideGraspStrategy
from piper_pick_place.strategies.top_down import TopDownStrategy
from piper_pick_place.strategies.fruit_aim import FruitAimStrategy
from piper_pick_place.strategies.target_approach import TargetApproachStrategy
from piper_pick_place.strategies.center_approach import CenterApproachStrategy
from piper_pick_place.strategies.rack_left_place import RackLeftPlaceStrategy
from piper_pick_place.strategies.rack_pull import RackPullStrategy
from piper_pick_place.strategies.rack_push import RackPushStrategy

ROOT = Path(__file__).resolve().parents[1]
LEGACY = json.loads((Path(__file__).parent / 'fixtures/legacy_calibration.json').read_text())
RECIPES = load_recipes(ROOT / 'config/pnp_grasp_recipes.yaml')
GRABMILK = [0.0, 0.8783369460661464, -0.5027595443294866,
            -0.007557275661135447, -0.2352529298763157,
            -0.007696902001294993]
BOWL_TOP = [-0.017453292519943295, 0.9773843811168246,
            -1.53588974175501, -0.05235987755982989,
            1.3264502315156905, 0.06981317007977318]
OBS = load_mapping(ROOT / 'config/pnp_observation.yaml', 'observation_poses')


def pose(x=0.5, y=0.0, z=0.2, stamp=1):
    result = PoseStamped()
    result.header.frame_id = 'arm_base_link'
    result.header.stamp.sec = stamp
    result.pose.position.x, result.pose.position.y, result.pose.position.z = x, y, z
    result.pose.orientation.w = 1.0
    return result


class Host(SideGraspStrategy, TopDownStrategy, FruitAimStrategy, TargetApproachStrategy,
           CenterApproachStrategy, RackLeftPlaceStrategy,
           RackPullStrategy,
           RackPushStrategy,
           ObservationMixin, MotionMixin):
    respond = staticmethod(Coordinator.respond)
    fresh_stable_target = Coordinator.fresh_stable_target
    on_object_target = Coordinator.on_object_target
    start_recipe_errors = Coordinator.start_recipe_errors
    select_object = Coordinator.select_object
    pregrasp_only_positions = Coordinator.pregrasp_only_positions
    move_to_pregrasp_only = Coordinator.move_to_pregrasp_only
    prepare_target_approach = Coordinator.prepare_target_approach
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
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence = 0
        self.gripper_feedback_width = 0.0995
        self.gripper_feedback_time = time.monotonic()
        self.gripper_feedback_sequence = 0
        self.transform = TransformStamped()
        self.transform.transform.translation.x = 0.3
        self.transform.transform.translation.z = 0.2
        self.transform.transform.rotation.w = 1.0
        self.start_handlers = {'side_grasp': self.run_side_grasp,
                               'top_down': self.run_top_down_grasp,
                               'fruit_aim': self.run_fruit_aim,
                               'target_approach': self.run_target_approach,
                               'center_approach': self.run_center_approach}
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
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence += 1
        return True

    def move_joints_holding_joint5(self, values, fixed_positions, tolerance):
        self.commands.append(('joints_holding_joint5', list(values)))
        self.joints.update({f'joint{i}': value for i, value in enumerate(values, 1)})
        return True

    def move_joints_holding_joint6(self, values, fixed_positions, tolerance):
        self.commands.append(('joints_holding_joint6', list(values)))
        self.joints.update({f'joint{i}': value for i, value in enumerate(values, 1)})
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence += 1
        return True

    def command_gripper(self, width):
        self.commands.append(('gripper', width))
        self.gripper_feedback_sequence += 1
        # For a Bowl close, model a rim stopping the jaws 7 mm before the
        # command; other test commands retain their requested opening.
        self.gripper_feedback_width = (0.020 if width == 0.013 else
                                       (0.025 if width == 0.021 else float(width)))
        self.gripper_feedback_time = time.monotonic()
        self.arm_feedback_time = self.gripper_feedback_time
        self.arm_feedback_sequence += 1
        return True

    def move_pose(self, target, *args):
        self.commands.append(('pose', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        self.transform.transform.rotation = copy.deepcopy(target.pose.orientation)
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence += 1
        return True

    def move_position(self, target, *args):
        self.commands.append(('position', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence += 1
        return True

    def move_cartesian(self, target, *args):
        self.commands.append(('cartesian', copy.deepcopy(target)))
        self.transform.transform.translation.x = target.pose.position.x
        self.transform.transform.translation.y = target.pose.position.y
        self.transform.transform.translation.z = target.pose.position.z
        self.transform.transform.rotation = copy.deepcopy(target.pose.orientation)
        self.arm_feedback_time = time.monotonic()
        self.arm_feedback_sequence += 1
        return True


@pytest.mark.parametrize('name', ['milk', 'cereal', 'cup'])
def test_shared_grabmilk_pregrasp_is_used(name):
    host = Host(name)
    host.run_side_grasp()
    assert host.stage == 'HOLDING', host.states
    expected = ['joints', 'joints', 'gripper', 'pose', 'cartesian']
    if name in ('milk', 'cereal'):
        expected += ['cartesian']
    expected += ['gripper']
    if name in ('milk', 'cereal'):
        expected += ['joints', 'joints', 'joints']
    expected += ['joints']
    assert [item[0] for item in host.commands] == expected
    shift = 0
    expected_pregrasp = RECIPES[name]['poses']['pregrasp_joint_positions']
    assert host.commands[shift][1] == expected_pregrasp
    assert host.commands[2 + shift][1] == RECIPES[name]['gripper']['open_m']
    # Milk now uses the detector centre directly; cup retains its 1.5 cm
    # camera-right correction.
    preapproach_x, final_x = ((0.470, 0.490) if name in ('milk', 'cereal')
                              else (0.455, 0.475))
    assert host.commands[3 + shift][1].pose.position.x == pytest.approx(preapproach_x)
    assert host.commands[4 + shift][1].pose.position.x == pytest.approx(final_x)
    grasp_index = 6 if name in ('milk', 'cereal') else 5
    assert host.commands[grasp_index][1] == RECIPES[name]['gripper']['grasp_m']
    expected_return = list(host.watch_positions)
    if name == 'cup':
        expected_return[1] += math.radians(-20)
    assert host.commands[-1][1] == pytest.approx(expected_return)


@pytest.mark.parametrize(('name', 'joint6_delta'), [
    ('milk', -math.pi / 2),
    ('cereal', math.pi / 2),
])
def test_milk_and_cereal_post_grasp_pour_with_joint6_then_restore(
        monkeypatch, name, joint6_delta):
    host = Host(name)
    pour_pose = [-0.2579596634447619, 1.2133703492789778,
                 -0.8798902891004213, 0.0, -0.3140894521888995, 0.0]
    sleeps = []
    monkeypatch.setattr('piper_pick_place.strategies.side_grasp.time.sleep',
                        lambda seconds: sleeps.append(seconds))

    host.run_side_grasp()

    assert host.stage == 'HOLDING', host.states
    assert [command[0] for command in host.commands] == [
        'joints', 'joints', 'gripper', 'pose', 'cartesian', 'cartesian', 'gripper',
        'joints', 'joints', 'joints', 'joints',
    ]
    descent = host.commands[5][1]
    assert descent.pose.position.z == pytest.approx(0.15)
    assert host.commands[7][1] == pour_pose
    assert host.commands[8][1] == pytest.approx(
        pour_pose[:-1] + [joint6_delta])
    assert host.commands[9][1] == pour_pose
    assert host.commands[10][1] == host.watch_positions
    assert sleeps == [2.0]


def test_calibration_values_and_distance_semantics_preserved():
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
    assert RECIPES['cup']['poses']['place_joint_positions'] == pytest.approx([
        math.radians(20), math.radians(77), math.radians(-93), math.radians(-23),
        math.radians(37), math.radians(24)])


def test_rack_pull_holds_recorded_joint6_then_pulls_toward_arm_and_homes():
    host = Host('rack')
    host.run_rack_pull()
    assert host.stage == 'IDLE', host.states
    assert host.states[-1] == 'RACK_PULLED_HOME'
    assert [command[0] for command in host.commands] == [
        'joints', 'joints_holding_joint6', 'joints_holding_joint6', 'joints']
    pull = RECIPES['rack']['rack_pull']
    assert pull['open_m'] == 0.0995
    engage = host.commands[0][1]
    assert engage == pytest.approx(pull['engage_joint_positions'])
    assert engage[5] == pytest.approx(math.radians(-87))
    # The hardware-tested base-frame -X retraction is joint-space only: it
    # avoids the TCP-position IK route that failed before, with J6 held.
    retraction = host.commands[1][1]
    assert retraction == pytest.approx(pull['pull_joint_positions'])
    assert all(retraction[index] == pytest.approx(engage[index])
               for index in (0, 4, 5))
    assert [math.degrees(retraction[index] - engage[index])
            for index in (1, 2, 3)] == pytest.approx([-28.0, 30.0, -3.0])
    post_pull = host.commands[2][1]
    assert post_pull == pytest.approx(pull['post_pull_joint_positions'])
    assert math.degrees(post_pull[1] - retraction[1]) == pytest.approx(-20.0)
    assert all(post_pull[index] == pytest.approx(retraction[index])
               for index in (0, 2, 3, 4, 5))
    assert host.commands[3] == ('joints', [0.0] * 6)
    # The pull strategy itself never closes the gripper; opening happens once
    # in the action's overhead preparation phase.
    assert all(command[0] != 'gripper' for command in host.commands)


def test_rack_push_follows_the_recorded_two_pose_sequence_then_returns_home():
    host = Host('rack')
    host.run_rack_push()
    assert host.stage == 'IDLE', host.states
    assert host.states[-1] == 'RACK_PUSHED'
    push = RECIPES['rack']['rack_push']
    assert host.commands == [
        ('joints', push['start_joint_positions']),
        ('gripper', push['gripper_close_m']),
        ('joints', push['finish_joint_positions']),
        ('joints', [0.0] * 6),
    ]


def test_rack_pull_refuses_to_pull_when_real_joint6_feedback_leaves_hold_angle():
    host = Host('rack')
    original_move_joints = host.move_joints

    def move_joints_with_bad_joint6(values, name):
        result = original_move_joints(values, name)
        host.joints['joint6'] = 0.0
        host.arm_feedback_time = time.monotonic()
        host.arm_feedback_sequence += 1
        return result

    host.move_joints = move_joints_with_bad_joint6
    host.run_rack_pull()
    assert host.stage == 'ERROR'
    assert any('joint6 left required hold angle -87 degrees after reaching engagement pose' in state
               for state in host.states)
    # The direct pull is never commanded when J6 feedback is wrong.
    assert [command[0] for command in host.commands] == ['joints']


def test_supported_model_objects_have_calibrated_grasp_motion():
    for name in ('milk', 'cereal', 'cup'):
        recipe = RECIPES[name]
        assert recipe['enabled'] and recipe['calibrated'] and recipe['perception_enabled']
        assert recipe['observation'] == 'watch_front'
        assert recipe['start_handler'] == 'side_grasp'
        assert recipe['poses']['pregrasp_name'] == 'grabmilk'
        assert recipe['poses']['pregrasp_joint_positions'] == GRABMILK
        assert recipe['poses'].get('joint5_zero_before_release', False) is (name != 'cup')
        assert recipe['path']['maintain_tcp_orientation_during_grasp'] is True
        assert recipe['path']['grasp_orientation_tolerance_rad'] == 0.02
    plate = RECIPES['plate']
    assert plate['enabled'] and plate['calibrated'] and plate['perception_enabled']
    assert plate['start_handler'] == 'center_approach'
    assert plate['poses']['pregrasp_name'] == 'preplate'
    assert plate['path']['advance_distance_m'] == 0.05
    assert plate['gripper']['grasp_m'] == 0.012
    bowl = RECIPES['bowl']
    assert bowl['enabled'] and bowl['calibrated'] and bowl['perception_enabled']
    assert bowl['observation'] == 'watch_bowl_top'
    assert bowl['start_handler'] == 'top_down'
    assert observation_pose(OBS, 'watch_bowl_top') == BOWL_TOP
    assert bowl['poses']['pregrasp_joint_positions'] == BOWL_TOP
    assert bowl['gripper']['grasp_m'] == 0.013
    assert bowl['path']['rim_target_mode'] == 'bbox_image_left'
    assert bowl['path']['rim_bbox_fraction'] == 0.80
    assert bowl['path']['base_x_retract_m'] == 0.10
    assert bowl['path']['require_gripper_contact'] is True
    assert bowl['path']['grasp_contact_min_excess_m'] == 0.002
    assert bowl['path']['grasp_contact_timeout_s'] == 1.0
    assert bowl['path']['grasp_offset_z_m'] == -0.05
    assert bowl['path']['holding_return_joint2_delta_rad'] == pytest.approx(
        math.radians(-20))
    assert bowl['place_handler'] == 'fixed_release'
    assert bowl['poses']['place_joint_positions'] == pytest.approx([
        math.radians(20), math.radians(77), math.radians(-93), math.radians(-23),
        math.radians(37), math.radians(24)])
    assert bowl['poses']['place_descent_m'] == 0.05
    assert bowl['path']['use_pregrasp_tcp_orientation'] is True
    assert RECIPES['cup']['path']['holding_return_joint2_delta_rad'] == pytest.approx(
        math.radians(-20))


def test_detector_only_model_objects_are_not_calibrated():
    for name in ('fork', 'spoon'):
        recipe = RECIPES[name]
        assert recipe['perception_enabled'] is True
        assert recipe['enabled'] is False
        assert recipe['calibrated'] is False
    rack = RECIPES['rack']
    assert rack['perception_enabled'] is True
    assert rack['enabled'] is True
    assert rack['calibrated'] is False
    assert rack['commissioning']['mode'] == 'approach_only'


def test_all_enabled_grasps_shift_left_in_camera_frame():
    for name, recipe in RECIPES.items():
        if recipe.get('enabled') and recipe.get('calibrated'):
            expected = 0.0 if name in ('milk', 'cereal', 'plate', 'bowl') else -0.015
            assert recipe['camera_right_offset_m'] == expected, name


def test_requested_side_grasps_allow_free_joint5_but_hold_tcp_orientation():
    for name in ('milk', 'cereal', 'cup'):
        recipe = RECIPES[name]
        assert recipe['poses']['pregrasp_joint_positions'][4] == GRABMILK[4]
        assert 'lock_joint5_after_pregrasp' not in recipe['poses']
        assert 'fixed_joint_indices' not in recipe['path']
        assert 'fixed_joint_tolerance_rad' not in recipe['path']
        assert 'prefer_joint2_joint3_for_preapproach' not in recipe['path']
        assert 'joint5_preapproach_tolerance_rad' not in recipe['path']
        assert recipe['path']['maintain_tcp_orientation_during_grasp'] is True
        assert recipe['path']['grasp_orientation_tolerance_rad'] == 0.02


def test_recipe_changes_drive_milk_and_new_rack_without_name_branch():
    for name in ('milk', 'rack'):
        host = Host(name)
        host.recipes[name] = copy.deepcopy(RECIPES['milk'])
        recipe = host.recipes[name]
        recipe['path']['preapproach_clearance_m'] = 0.08
        recipe['path']['advance_distance_m'] = 0.03
        recipe['gripper']['grasp_m'] = 0.06
        host.run_side_grasp()
        assert host.stage == 'HOLDING'
        assert host.commands[3][1].pose.position.x == pytest.approx(0.420)
        assert host.commands[4][1].pose.position.x == pytest.approx(0.450)
        assert host.commands[6] == ('gripper', 0.06)


def test_detector_only_objects_cannot_start_even_with_visible_targets():
    for name in ('fork', 'spoon'):
        host = Host(name)
        errors = host.start_recipe_errors(name)
        assert any('disabled' in error for error in errors)
        assert not host.commands
    assert perception_classes(RECIPES) == [
        'milk', 'cereal', 'cup', 'bowl', 'fork', 'plate', 'rack', 'spoon']


def test_plate_advances_five_cm_toward_centre_then_grasps():
    host = Host('plate')
    host.run_center_approach()
    assert host.stage == 'HOLDING', host.states
    assert [command[0] for command in host.commands] == [
        'joints', 'gripper', 'cartesian', 'gripper']
    assert host.commands[0][1] == RECIPES['plate']['poses']['pregrasp_joint_positions']
    assert host.commands[1][1] == 0.0
    assert host.commands[2][1].pose.position.x == pytest.approx(0.35)
    assert host.commands[3][1] == 0.012


def test_enabled_but_unmeasured_recipe_rejected():
    host = Host('bowl')
    # Merely claiming calibration is insufficient: the top-down path must
    # retain all measured geometric values.
    del host.recipes['bowl']['path']['lift_distance_m']
    assert host.start_recipe_errors('bowl')
    invalid = copy.deepcopy(RECIPES['milk'])
    invalid['poses']['pregrasp_joint_positions'][0] = math.nan
    assert basic_grasp_errors(invalid)


def test_top_alignment_keeps_xy_error_separate_from_tool_tilt():
    host = Host('rack')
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
    host = Host('rack')
    targets = iter([pose(stamp=9), pose(stamp=10), pose(stamp=10), pose(stamp=11)])
    host.fresh_stable_target = lambda _name: next(targets)

    target = host.wait_for_fresh_stable_fruit_target(
        'rack', not_before_ns=10_000_000_000, required=2, timeout_s=0.2)

    assert target.header.stamp.sec == 11
    assert host.states[-2:] == [
        'RACK_TCP_TARGET_STABLE_1_OF_2', 'RACK_TCP_TARGET_STABLE_2_OF_2']


def test_prepare_moves_without_initial_detection_then_rejects_old_data(monkeypatch):
    host = Host('milk')
    host.targets = dict.fromkeys(host.objects)
    host.stable = dict.fromkeys(host.objects, False)
    host.reset_observations_client.call_async = lambda request: S(success=True)
    host.wait_future = lambda result, timeout: result
    monkeypatch.setattr('piper_pick_place.observation.rclpy.ok', lambda: True)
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
    host = Host()
    host.reset_observations_client.call_async = lambda request: S(success=True)
    host.wait_future = lambda result, timeout: result
    monkeypatch.setattr('piper_pick_place.observation.rclpy.ok', lambda: True)
    host.prepare_observation('milk', 'watch_front', host.watch_positions)
    assert host.stage == 'IDLE' and not host.running
    assert host.current_observation == ''
    assert host.states[-1].startswith('PREPARE_ERROR')
    assert len(host.commands) == 1


def test_top_down_simulated_geometry_only():
    host = Host('milk')
    # Synthetic test geometry, deliberately never written to a runtime recipe.
    recipe = host.recipes['milk']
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


def test_bowl_top_down_uses_detector_supplied_bbox_rim_target_without_double_offset():
    host = Host('bowl')
    host.run_top_down_grasp()
    assert host.stage == 'HOLDING', host.states
    assert [command[0] for command in host.commands] == [
        'joints', 'gripper', 'pose', 'cartesian', 'gripper', 'cartesian', 'joints']
    # Step 2 has already converted the live bowl box to a rim target.  The
    # grasp layer must use that target unchanged rather than applying a second
    # metric offset.  Its separately calibrated base-frame retraction pulls
    # both vertical waypoints 10 cm back: this synthetic target is x=0.50.
    assert host.commands[2][1].pose.position.x == pytest.approx(0.40)
    assert host.commands[3][1].pose.position.x == pytest.approx(0.40)
    assert host.commands[3][1].pose.position.z == pytest.approx(0.25)
    assert host.commands[4] == ('gripper', 0.013)
    assert host.commands[5][1].pose.position.z == pytest.approx(0.33)
    expected_return = list(host.watch_positions)
    expected_return[1] += math.radians(-20)
    assert host.commands[6] == ('joints', pytest.approx(expected_return))


def test_bowl_refuses_to_lift_when_real_gripper_feedback_shows_no_rim_contact():
    host = Host('bowl')

    def close_without_contact(width):
        host.commands.append(('gripper', width))
        host.gripper_feedback_sequence += 1
        host.gripper_feedback_width = float(width)
        host.gripper_feedback_time = time.monotonic()
        return True

    host.command_gripper = close_without_contact
    host.run_top_down_grasp()
    assert host.stage == 'ERROR'
    assert any('bowl rim contact was not detected' in state for state in host.states)
    assert 'BOWL_LIFTING' not in host.states


def test_fixed_joint_guard_rejects_bad_trajectory_without_execution():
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
    host = Host('milk')
    host.running = True
    response = host.select_object(S(object_name='milk'), Trigger.Response())
    assert not response.success


def test_detector_only_selection_is_rejected_before_any_arm_motion():
    host = Host()
    host.recipes['milk']['enabled'] = False
    response = host.select_object(S(object_name='milk'), Trigger.Response())
    assert not response.success
    assert 'detector-only' in response.message
    assert host.commands == []


def test_rack_selection_prepares_rackgrab_and_fresh_target(monkeypatch):
    host = Host('rack')
    workers = []
    monkeypatch.setattr('piper_pick_place.pnp_grab_coordinator.threading.Thread',
                        lambda **kwargs: S(start=lambda: workers.append(kwargs)))
    response = host.select_object(S(object_name='rack'), Trigger.Response())
    assert response.success
    assert host.stage == 'PREPARING_TARGET_APPROACH' and host.running
    assert 'locking a fresh target' in response.message
    assert workers[0]['target'] == host.prepare_target_approach
    assert workers[0]['args'][1] == 'rackgrab'
    assert workers[0]['args'][2] == pytest.approx(
        [0.0, 0.6423509779039931, -1.0818423368486851,
         0.0, 0.8536928970279865, 0.0])


def test_rack_pick_approaches_locked_target_by_fifteen_cm_without_gripper():
    host = Host('rack')
    host.running, host.stage = True, 'MOVING_TO_PREGRASP'
    host.run_target_approach()
    assert [command[0] for command in host.commands] == ['cartesian', 'cartesian', 'joints']
    destination = host.commands[0][1].pose.position
    lifted = host.commands[1][1].pose.position
    assert (destination.x, destination.y, destination.z) == pytest.approx((0.45, 0.0, 0.2))
    assert (lifted.x, lifted.y, lifted.z) == pytest.approx((0.45, 0.0, 0.28))
    assert host.commands[2][1] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2.0])
    assert host.states[-4:] == [
        'RACK_APPROACHING_15CM', 'RACK_LIFTING_8CM', 'RACK_ROTATING_J6_+90DEG',
        'RACK_APPROACHED_15CM_LIFTED_8CM_J6_+90DEG']
    assert host.stage == 'ALIGNED' and not host.running



def test_prepare_service_accepts_missing_detection(monkeypatch):
    host = Host()
    host.targets = dict.fromkeys(host.objects)
    host.stable = dict.fromkeys(host.objects, False)
    workers = []
    monkeypatch.setattr('piper_pick_place.observation.threading.Thread',
                        lambda **kwargs: S(start=lambda: workers.append(kwargs)))
    response = host.prepare(Trigger.Request(), Trigger.Response())
    assert response.success
    assert host.running and host.stage == 'PREPARING'
    assert len(workers) == 1
