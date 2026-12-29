"""Boundary checks for lifecycle publication, configuration and launch wiring."""
import copy
import math
import runpy
from types import SimpleNamespace as S

import pytest
import yaml
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.utilities import evaluate_parameters
from std_srvs.srv import Trigger

from piper_pick_place.configuration import load_mapping, load_recipes
from piper_pick_place.pnp_grab_coordinator import (
    MOVEIT_HOME_JOINT_POSITIONS,
    PnPGrabCoordinator as Coordinator,
)
from test_refactor import Host, RECIPES, ROOT, pose


@pytest.mark.parametrize('fail', [False, True])
def test_terminal_grasp_state_published_after_busy_cleared(fail):
    host = Host()
    host.running, host.stage = True, 'MOVING_TO_PREGRASP'
    observations = []
    host.set_state = lambda state: observations.append((state, host.running, host.stage))
    if fail:
        host.move_joints = lambda *args: False
    host.run_side_grasp()
    state, running, stage = observations[-1]
    assert running is False
    assert stage == ('ERROR' if fail else 'HOLDING')
    assert state.startswith('ERROR:' if fail else 'HOLDING_')


@pytest.mark.parametrize(('name', 'joint1_position'), [
    ('milk', -math.pi / 9),
    ('cereal', math.pi / 9),
])
def test_milk_and_cereal_place_set_joint1_then_zero_joint5_and_descend(
        name, joint1_position):
    host = Host()
    host.selected_object = host.locked_object = name
    host.running, host.stage = True, 'HOLDING'
    snapshots = []
    host.set_state = lambda state: snapshots.append((state, host.running, host.selected_object, host.locked_object))
    place_pose = [0.1] * 6
    host.recipes[name]['poses']['place_joint_positions'] = place_pose
    host.object_place_positions = lambda name: host.recipes[name]['poses']['place_joint_positions']
    Coordinator.place_locked_object(host)
    assert [command[0] for command in host.commands] == [
        'joints', 'joints', 'joints', 'cartesian', 'gripper', 'joints', 'gripper']
    assert host.commands[0] == ('joints', place_pose)
    assert host.commands[1] == ('joints', [joint1_position, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert host.commands[2] == ('joints', [joint1_position, 0.1, 0.1, 0.1, 0.0, 0.1])
    descent = host.commands[3][1]
    assert descent.pose.position.x == pytest.approx(0.3)
    assert descent.pose.position.y == pytest.approx(0.0)
    assert descent.pose.position.z == pytest.approx(0.05)
    assert host.commands[4] == ('gripper', host.params['gripper_open_m'])
    assert host.commands[5] == ('joints', MOVEIT_HOME_JOINT_POSITIONS)
    assert host.commands[6] == ('gripper', host.params['gripper_closed_m'])
    assert snapshots[-1] == (f'{name.upper()}_PLACED', False, name, name)


def test_cup_place_descends_five_cm_directly_from_its_recorded_pose():
    assert RECIPES['cup']['poses']['place_joint_positions'] == pytest.approx([
        math.radians(20), math.radians(77), math.radians(-93), math.radians(-23),
        math.radians(37), math.radians(24)])
    assert RECIPES['cup']['poses'].get('joint5_zero_before_release', False) is False
    host = Host('cup')
    host.running, host.stage = True, 'HOLDING'
    host.params['planning_frame'] = 'arm_base_link'
    Coordinator.place_locked_object(host)
    commands = [command[0] for command in host.commands]
    assert commands == [
        'joints', 'cartesian', 'gripper', 'joints', 'gripper']
    assert host.commands[0] == ('joints', RECIPES['cup']['poses']['place_joint_positions'])
    descent = host.commands[1][1]
    assert descent.pose.position.x == pytest.approx(0.3)
    assert descent.pose.position.y == pytest.approx(0.0)
    assert descent.pose.position.z == pytest.approx(0.15)


def test_bowl_place_descends_five_cm_from_fixed_release_pose_without_rack_detection():
    recipe = RECIPES['bowl']
    bowl = recipe['poses']
    assert recipe['place_handler'] == 'fixed_release'
    assert bowl['place_joint_positions'] == pytest.approx([
        math.radians(20), math.radians(77), math.radians(-93), math.radians(-23),
        math.radians(37), math.radians(24)])
    assert bowl['place_descent_m'] == 0.05
    host = Host('bowl')
    host.running, host.stage = True, 'HOLDING'
    host.params['planning_frame'] = 'arm_base_link'
    Coordinator.place_locked_object(host)
    assert [command[0] for command in host.commands] == [
        'joints', 'cartesian', 'gripper', 'joints', 'gripper']
    assert host.commands[0] == ('joints', bowl['place_joint_positions'])
    assert host.commands[1][1].pose.position.z == pytest.approx(0.15)


def test_plate_place_holds_at_0012m_descends_eight_cm_then_stays_open_at_home():
    host = Host('plate')
    host.running, host.stage = True, 'HOLDING'
    host.params['planning_frame'] = 'arm_base_link'
    Coordinator.place_locked_object(host)
    assert [command[0] for command in host.commands] == [
        'joints', 'gripper', 'cartesian', 'gripper', 'joints']
    assert host.commands[0][1] == host.recipes['plate']['poses']['place_joint_positions']
    assert host.commands[1] == ('gripper', 0.012)
    descent = host.commands[2][1]
    assert descent.pose.position.z == pytest.approx(0.12)
    assert host.commands[3] == ('gripper', host.params['gripper_open_m'])
    assert host.commands[4] == ('joints', MOVEIT_HOME_JOINT_POSITIONS)


def test_observation_ready_publication_is_immediately_usable(monkeypatch):
    host = Host()
    host.running, host.stage = True, 'PREPARING'
    host.reset_observations_client.call_async = lambda request: S(success=True)
    host.wait_future = lambda result, timeout: result
    host.fresh_stable_target = lambda name: pose(stamp=10)
    monkeypatch.setattr('piper_pick_place.observation.rclpy.ok', lambda: True)
    snapshots = []
    host.set_state = lambda state: snapshots.append((state, host.running, host.stage, host.current_observation))
    host.prepare_observation('milk', 'watch_front', host.watch_positions)
    assert snapshots[-1] == ('MILK_TARGET_LOCKED', False, 'IDLE', 'watch_front')


def test_old_and_future_capture_times_do_not_become_fresh_on_receipt():
    host = Host()
    host.now_ns = 100000000000
    host.on_object_target('milk', pose(stamp=1))
    assert host.fresh_stable_target('milk') is None
    host.on_object_target('milk', pose(stamp=101))
    assert host.fresh_stable_target('milk') is None
    host.on_object_target('milk', pose(stamp=99))
    assert host.fresh_stable_target('milk') is not None


def test_yaml_duplicate_key_is_not_silently_accepted(tmp_path):
    path = tmp_path / 'duplicate.yaml'
    path.write_text('object_recipes:\n  milk: {}\n  milk: {}\n')
    with pytest.raises(ValueError, match='duplicate YAML key'):
        load_mapping(path, 'object_recipes')


@pytest.mark.parametrize('mutation, expected', [
    (lambda r: r['milk'].update(aliases=['cup']), 'ambiguous object alias'),
    (lambda r: r['milk'].update(aliases='milk carton'), 'aliases'),
    (lambda r: r['milk'].update(perception_object='Milk'), 'perception_object'),
    (lambda r: r['milk'].update(path=None), 'path must be a mapping'),
    (lambda r: r['milk']['path'].update(final_approach_distance_m=0.05), 'obsolete'),
    (lambda r: r['cereal'].update(enabled='false'), 'YAML boolean'),
])
def test_configuration_conflicts_fail_explicitly(tmp_path, mutation, expected):
    recipes = copy.deepcopy(RECIPES)
    mutation(recipes)
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump({'object_recipes': recipes}))
    with pytest.raises(ValueError, match=expected):
        load_recipes(path)



def launch_nodes(filename, overrides):
    module = runpy.run_path(str(ROOT / 'launch' / filename))
    description = module['generate_launch_description']()
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
    nodes = []
    for entity in description.entities:
        if isinstance(entity, OpaqueFunction) and entity._OpaqueFunction__function.__name__ in (
                'create_detector', 'start_coordinator'):
            nodes.extend(entity.execute(context))
    return context, nodes


@pytest.mark.parametrize('explicit', ['', '/tmp/explicit_recipes.yaml'])
def test_step2_step3_use_identical_effective_recipe_and_workspace(tmp_path, explicit):
    pick = yaml.safe_load((ROOT / 'config/pnp_pick.yaml').read_text())
    params = pick['agx_pnp_grab_coordinator']['ros__parameters']
    params['grasp_recipes_path'] = '/tmp/pick_recipes.yaml'
    params['observation_config_path'] = '/tmp/pick_views.yaml'
    params['workspace_min'] = [-0.8, -0.7, 0.0]
    path = tmp_path / 'pick.yaml'
    path.write_text(yaml.safe_dump(pick))
    overrides = dict(pnp_pick_config=str(path), grasp_recipes_path=explicit)
    results = []
    for filename in ('step2_perception.launch.py', 'step3_grab.launch.py'):
        context, nodes = launch_nodes(filename, overrides)
        results.append(evaluate_parameters(context, nodes[0]._Node__parameters)[-1])
    assert results[0]['grasp_recipes_path'] == results[1]['grasp_recipes_path'] == (
        explicit or '/tmp/pick_recipes.yaml')
    assert results[0]['workspace_min'] == (-0.8, -0.7, 0.0)
    assert results[1]['observation_config_path'] == '/tmp/pick_views.yaml'


def test_legacy_pick_parameters_are_not_silently_ignored(tmp_path):
    from piper_pick_place.configuration import load_pick_parameters
    path = tmp_path / 'old_pick.yaml'
    path.write_text(yaml.safe_dump({'agx_pnp_grab_coordinator': {
        'ros__parameters': {'milk_approach_distance_m': 0.123}}}))
    with pytest.raises(ValueError, match='migrated parameters'):
        load_pick_parameters(path)


@pytest.mark.parametrize('explicit', ['', '/tmp/explicit_view.yaml'])
def test_all_in_one_passes_one_observation_to_step1_and_step3(tmp_path, explicit):
    from piper_pick_place.launch_components import bringup
    from launch.actions import SetLaunchConfiguration
    pick = yaml.safe_load((ROOT / 'config/pnp_pick.yaml').read_text())
    pick['agx_pnp_grab_coordinator']['ros__parameters']['observation_config_path'] = '/tmp/pick_view.yaml'
    path = tmp_path / 'pick.yaml'
    path.write_text(yaml.safe_dump(pick))
    context = LaunchContext()
    context.launch_configurations.update(pnp_pick_config=str(path), observation_config_path=explicit,
                                        move_to_view='false')
    for action in bringup.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    actions = bringup.start_components(context)
    paths = []
    for component in (actions[0], actions[2]):
        overrides = [item for item in component.get_sub_entities()
                     if isinstance(item, SetLaunchConfiguration)]
        for item in overrides:
            item.execute(context)
        paths.append(context.launch_configurations['observation_config_path'])
    assert paths[0] == paths[1] == (
        explicit or '/tmp/pick_view.yaml')
