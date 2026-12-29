"""Shared, ROS-independent validation of recipes and observation poses."""
import math
import re
from pathlib import Path

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate explicit keys rather than silently replacing calibration."""
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _value_node in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise ValueError(f'duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}')
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def config_path(filename, override=''):
    """Return an explicit resolved override path or the packaged config path."""
    if override:
        return str(Path(override).expanduser().resolve())
    from ament_index_python.packages import get_package_share_directory
    return str(Path(get_package_share_directory('piper_pick_place')) / 'config' / filename)


def load_mapping(path, key):
    """Load a YAML file without duplicate keys and return the named mapping."""
    with open(path, encoding='utf-8') as stream:
        data = yaml.load(stream, Loader=UniqueKeyLoader)
    if not isinstance(data, dict) or not isinstance(data.get(key), dict):
        raise ValueError(f'{path} must contain a {key} mapping')
    return data[key]


def load_pick_parameters(path):
    """Load coordinator ROS parameters and reject legacy migrated keys."""
    node = load_mapping(path, 'agx_pnp_grab_coordinator')
    parameters = node.get('ros__parameters')
    if not isinstance(parameters, dict):
        raise ValueError(f'{path}: ros__parameters must be a mapping')
    legacy = {'supported_objects', 'watch_arm_positions', 'grabmilk_arm_positions'}
    obsolete = sorted(key for key in parameters if key in legacy or
                      key.startswith('milk_'))
    if obsolete:
        raise ValueError(f'{path}: migrated parameters {obsolete}; put object values in '
                         'pnp_grasp_recipes.yaml and watch in pnp_observation.yaml')
    return parameters


def load_recipes(path):
    """Load and validate all object grasp recipes and alias uniqueness."""
    recipes = load_mapping(path, 'object_recipes')
    if not recipes:
        raise ValueError('object_recipes cannot be empty')
    for name, recipe in recipes.items():
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
            raise ValueError(f'invalid recipe name: {name!r}')
        if not isinstance(recipe, dict):
            raise ValueError(f'{name} recipe must be a mapping')
        for key in ('enabled', 'calibrated', 'perception_enabled'):
            if type(recipe.get(key)) is not bool:
                raise ValueError(f'{name}.{key} must be a YAML boolean')
        if not isinstance(recipe.get('start_handler'), str):
            raise ValueError(f'{name}.start_handler must be a string')
        if not isinstance(recipe.get('observation'), str):
            raise ValueError(f'{name}.observation must name an observation pose')
        source = recipe.get('perception_object', name)
        if not isinstance(source, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', source):
            raise ValueError(f'{name}.perception_object must be a lowercase topic component')
        validate_recipe_structure(recipe)
    recipe_aliases(recipes)
    return recipes


def validate_recipe_structure(recipe):
    """Check schema types, exclusive flags, and numeric bounds for one recipe."""
    for key in ('poses', 'path', 'gripper', 'alignment', 'view_gate',
                'tcp_alignment', 'commissioning', 'rack_pull', 'rack_push'):
        if key in recipe and not isinstance(recipe[key], dict):
            raise ValueError(f'{key} must be a mapping')
    path = recipe.get('path', {})
    axis_mode = str(path.get('target_axis_mode', '')).strip()
    if axis_mode not in ('', 'mask_principal_axis'):
        raise ValueError('target_axis_mode must be empty or mask_principal_axis')
    if axis_mode:
        fraction = float(path.get('target_axis_position_fraction', 0.5))
        if not math.isfinite(fraction) or not 0.2 <= fraction <= 0.8:
            raise ValueError('target_axis_position_fraction must be within [0.2, 0.8]')
        if str(path.get('rim_target_mode', '')).strip():
            raise ValueError('target_axis_mode and rim_target_mode are exclusive')
    if 'final_approach_distance_m' in path:
        if recipe.get('start_handler') != 'fruit_aim':
                raise ValueError('obsolete final_approach_distance_m; use advance_distance_m '
                                 'for side_grasp or final_standoff_m for fruit_aim')
    boolean_keys = {'enabled', 'calibrated', 'range_calibrated', 'use_final_approach',
                    'require_uncropped_box', 'perception_enabled', 'place_at_pregrasp',
                    'close_gripper_after_place', 'selection_enabled',
                    'align_jaws_to_target_axis'}

    def check_flags(mapping):
        for key, value in mapping.items():
            if key in boolean_keys and type(value) is not bool:
                raise ValueError(f'{key} must be a YAML boolean, not a quoted string')
            if isinstance(value, dict):
                check_flags(value)
    check_flags(recipe)
    poses = recipe.get('poses', {})
    place_handler = recipe.get('place_handler', '')
    if not isinstance(place_handler, str):
        raise ValueError('place_handler must be a string')
    if place_handler == 'rack_left':
        finite_vector(poses.get('rack_place_observe_joint_positions'), 6,
                      'rack_place_observe_joint_positions')
        for key, minimum, maximum in (
                ('rack_left_offset_m', 0.001, 0.30),
                ('rack_place_clearance_m', 0.10, 0.30)):
            value = float(recipe.get('path', {}).get(key))
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f'{key} must be within [{minimum}, {maximum}]')
    if 'place_joint_positions' in poses:
        finite_vector(poses['place_joint_positions'], 6, 'place_joint_positions')
    if 'rack_pull' in recipe:
        errors = rack_pull_errors(recipe)
        if errors:
            raise ValueError(errors[0])
    if 'rack_push' in recipe:
        errors = rack_push_errors(recipe)
        if errors:
            raise ValueError(errors[0])
    if 'joint1_position_before_release_rad' in poses:
        value = float(poses['joint1_position_before_release_rad'])
        if not math.isfinite(value):
            raise ValueError('joint1_position_before_release_rad must be finite')
    post_grasp_keys = {
        'post_grasp_joint_positions',
        'post_grasp_joint6_delta_rad',
        'post_grasp_joint6_dwell_s',
    }
    present_post_grasp_keys = post_grasp_keys.intersection(poses)
    if present_post_grasp_keys:
        if present_post_grasp_keys != post_grasp_keys:
            missing = sorted(post_grasp_keys - present_post_grasp_keys)
            raise ValueError(f'post-grasp motion is incomplete; missing {missing}')
        finite_vector(poses['post_grasp_joint_positions'], 6,
                      'post_grasp_joint_positions')
        delta = float(poses['post_grasp_joint6_delta_rad'])
        dwell = float(poses['post_grasp_joint6_dwell_s'])
        if not math.isfinite(delta) or abs(delta) > math.pi:
            raise ValueError('post_grasp_joint6_delta_rad must be within [-pi, pi]')
        if not math.isfinite(dwell) or not 0.0 < dwell <= 10.0:
            raise ValueError('post_grasp_joint6_dwell_s must be within (0, 10]')
    for key in ('observation_gripper_m', 'pregrasp_gripper_m', 'place_gripper_m'):
        if key not in poses:
            continue
        value = float(poses[key])
        if not math.isfinite(value) or not 0.0 <= value <= 0.12:
            raise ValueError(f'{key} must be within [0, 0.12]')


def finite_vector(values, length, label):
    """Convert a sequence to floats and assert exact length and finiteness."""
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f'{label} must contain {length} values')
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f'{label} must be finite')
    return result


def rack_pull_errors(recipe):
    """Return configuration errors for the dedicated Rack Pull action."""
    errors = []
    try:
        pull = recipe.get('rack_pull', {})
        if not isinstance(pull, dict):
            raise ValueError('rack_pull must be a mapping')
        finite_vector(pull.get('overhead_joint_positions'), 6,
                      'rack_pull.overhead_joint_positions')
        finite_vector(pull.get('engage_joint_positions'), 6,
                      'rack_pull.engage_joint_positions')
        finite_vector(pull.get('pull_joint_positions'), 6,
                      'rack_pull.pull_joint_positions')
        finite_vector(pull.get('post_pull_joint_positions'), 6,
                      'rack_pull.post_pull_joint_positions')
        for key, minimum, maximum in (
                ('j6_hold_rad', -math.pi, math.pi),
                ('open_m', 0.0, 0.12),
                ('pull_toward_arm_m', 0.01, 0.20),
                ('joint6_tolerance_rad', 0.001, 0.10)):
            value = float(pull[key])
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(
                    f'rack_pull.{key} must be within [{minimum:.3f}, {maximum:.3f}]')
        j6_from_pose = float(pull['engage_joint_positions'][5])
        j6_hold = float(pull['j6_hold_rad'])
        if abs(math.atan2(math.sin(j6_from_pose - j6_hold),
                           math.cos(j6_from_pose - j6_hold))) > 1e-9:
            raise ValueError('rack_pull.engage_joint_positions joint6 must equal j6_hold_rad')
        pull_positions = pull['pull_joint_positions']
        for index in (0, 4, 5):
            if abs(float(pull_positions[index]) -
                   float(pull['engage_joint_positions'][index])) > 1e-9:
                raise ValueError(
                    'rack_pull.pull_joint_positions may only change joint2, joint3, and joint4')
        post_pull_positions = pull['post_pull_joint_positions']
        for index in (0, 2, 3, 4, 5):
            if abs(float(post_pull_positions[index]) - float(pull_positions[index])) > 1e-9:
                raise ValueError(
                    'rack_pull.post_pull_joint_positions may only change joint2')
        joint2_delta = float(post_pull_positions[1]) - float(pull_positions[1])
        if not math.isfinite(joint2_delta) or not math.radians(-40) <= joint2_delta <= math.radians(-5):
            raise ValueError(
                'rack_pull.post_pull_joint_positions joint2 must decrease by 5 to 40 degrees')
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f'invalid rack pull recipe: {exc}')
    return errors


def rack_push_errors(recipe):
    """Validate recorded-pose and detection-guided Rack Push recipes."""
    errors = []
    try:
        push = recipe.get('rack_push', {})
        if not isinstance(push, dict):
            raise ValueError('rack_push must be a mapping')
        mode = str(push.get('mode', 'recorded')).strip()
        if mode == 'recorded':
            finite_vector(push.get('start_joint_positions'), 6,
                          'rack_push.start_joint_positions')
            finite_vector(push.get('finish_joint_positions'), 6,
                          'rack_push.finish_joint_positions')
        elif mode == 'detection_guided':
            finite_vector(recipe.get('poses', {}).get('preplace_joint_positions'), 6,
                          'preplace_joint_positions')
            axis = finite_vector(push.get('tool_axis_tcp'), 3,
                                 'rack_push.tool_axis_tcp')
            if sum(value * value for value in axis) < 1e-12:
                raise ValueError('rack_push.tool_axis_tcp must be nonzero')
            distance = float(push['push_distance_m'])
            if not math.isfinite(distance) or not 0.01 <= distance <= 0.20:
                raise ValueError('rack_push.push_distance_m must be within [0.01, 0.20]')
        else:
            raise ValueError(f'unsupported rack_push.mode {mode!r}')
        close_m = float(push['gripper_close_m'])
        if not math.isfinite(close_m) or not 0.0 <= close_m <= 0.12:
            raise ValueError('rack_push.gripper_close_m must be within [0, 0.12]')
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f'invalid rack push recipe: {exc}')
    return errors


def observation_pose(observations, name):
    """Return the validated 6-joint radian vector for an enabled observation pose."""
    profile = observations.get(name, {})
    if not isinstance(profile, dict):
        raise ValueError(f'observation {name!r} must be a mapping')
    if profile.get('enabled') is not True or profile.get('calibrated') is not True:
        raise ValueError(f'observation {name!r} is disabled or uncalibrated')
    return finite_vector(profile.get('joint_positions'), 6, f'{name}.joint_positions')


def recipe_aliases(recipes):
    """Build a lowercase alias-to-canonical-name map, rejecting collisions."""
    aliases = {}
    for name, recipe in recipes.items():
        entries = recipe.get('aliases', [])
        if not isinstance(entries, list) or any(not isinstance(a, str) or not a.strip() for a in entries):
            raise ValueError(f'{name}.aliases must be a list of non-empty strings')
        for alias in [name] + entries:
            alias = alias.strip().lower()
            if alias in aliases and aliases[alias] != name:
                raise ValueError(f'ambiguous object alias: {alias}')
            aliases[alias] = name
    return aliases


def perception_classes(recipes):
    """Return deduplicated perception class names across enabled recipes."""
    return list(dict.fromkeys(recipe.get('perception_object', name)
                             for name, recipe in recipes.items()
                             if recipe['perception_enabled']))


def basic_grasp_errors(recipe):
    """Reject incomplete motion values before any strategy starts moving."""
    errors = []
    try:
        validate_recipe_structure(recipe)
        handler = recipe['start_handler']
        finite_vector(recipe.get('poses', {}).get('pregrasp_joint_positions'),
                      6, 'pregrasp_joint_positions')
        gripper_keys = ('open_m', 'grasp_m')
        for key in gripper_keys:
            value = float(recipe['gripper'][key])
            if not math.isfinite(value) or not 0.0 <= value <= 0.12:
                raise ValueError(f'gripper.{key} must be within [0, 0.12]')
        path = recipe['path']
        if 'holding_return_joint2_delta_rad' in path:
            delta = float(path['holding_return_joint2_delta_rad'])
            if not math.isfinite(delta) or not -math.radians(60) <= delta <= math.radians(60):
                raise ValueError(
                    'holding_return_joint2_delta_rad must be within [-60deg, 60deg]')
        if handler == 'center_approach':
            pregrasp_gripper = float(recipe.get('poses', {})['pregrasp_gripper_m'])
            if not math.isfinite(pregrasp_gripper) or not 0.0 <= pregrasp_gripper <= 0.12:
                raise ValueError('pregrasp_gripper_m must be within [0, 0.12]')
            distance = float(path['advance_distance_m'])
            if not math.isfinite(distance) or not 0.005 <= distance <= 0.20:
                raise ValueError('advance_distance_m must be within [0.005, 0.20]')
            return errors
        clearance = float(path['preapproach_clearance_m'])
        top_grasp = (handler == 'fruit_aim' and
                     recipe.get('commissioning', {}).get('mode') == 'top_grasp')
        minimum_clearance = (0.001 if top_grasp else
                             (0.005 if handler == 'fruit_aim' else 0.01))
        if (not math.isfinite(clearance) or
                not minimum_clearance <= clearance <= 0.20):
            raise ValueError(
                'preapproach_clearance_m must be within '
                f'[{minimum_clearance}, 0.20]')
        if handler == 'fruit_aim':
            return errors
        if handler in ('top_down', 'front_diagonal'):
            use_pregrasp_orientation = path.get('use_pregrasp_tcp_orientation', False)
            if type(use_pregrasp_orientation) is not bool:
                raise ValueError('use_pregrasp_tcp_orientation must be a YAML boolean')
            if not use_pregrasp_orientation:
                q = finite_vector(path.get('orientation_xyzw'), 4, 'orientation_xyzw')
                if abs(sum(v*v for v in q) - 1.0) > 0.01:
                    raise ValueError('orientation_xyzw must be a unit quaternion')
            for key in ('grasp_offset_z_m', 'lift_distance_m'):
                value = float(path[key])
                lower = -0.20 if key == 'grasp_offset_z_m' else 0.0
                if not math.isfinite(value) or not lower <= value <= 0.20:
                    raise ValueError(f'{key} must be within [{lower:.2f}, 0.20]')
            if float(path['lift_distance_m']) <= 0.0:
                raise ValueError('lift_distance_m must be positive')
            rim_target_mode = str(path.get('rim_target_mode', '')).strip()
            if handler == 'top_down':
                allowed_rim_modes = ('', 'bbox_image_left')
            else:
                allowed_rim_modes = (
                    '', 'bbox_center', 'bbox_image_left', 'bbox_image_right',
                    'bbox_image_bottom')
            if rim_target_mode not in allowed_rim_modes:
                raise ValueError(
                    f'rim_target_mode must be one of {allowed_rim_modes}')
            if rim_target_mode in (
                    'bbox_image_left', 'bbox_image_right', 'bbox_image_bottom'):
                fraction = float(path.get('rim_bbox_fraction'))
                if not math.isfinite(fraction) or not 0.20 <= fraction <= 0.95:
                    raise ValueError('rim_bbox_fraction must be within [0.20, 0.95]')
            if 'base_x_retract_m' in path:
                retract = float(path['base_x_retract_m'])
                if not math.isfinite(retract) or not 0.0 <= retract <= 0.20:
                    raise ValueError('base_x_retract_m must be within [0.00, 0.20]')
            require_contact = path.get('require_gripper_contact', False)
            if type(require_contact) is not bool:
                raise ValueError('require_gripper_contact must be a YAML boolean')
            if require_contact:
                minimum_excess = float(path.get('grasp_contact_min_excess_m'))
                if (not math.isfinite(minimum_excess) or
                        not 0.0005 <= minimum_excess <= 0.03):
                    raise ValueError(
                        'grasp_contact_min_excess_m must be within [0.0005, 0.03]')
                timeout = float(path.get('grasp_contact_timeout_s'))
                if not math.isfinite(timeout) or not 0.10 <= timeout <= 5.0:
                    raise ValueError('grasp_contact_timeout_s must be within [0.10, 5.0]')
            if 'rim_offset_m' in path:
                rim_offset = float(path['rim_offset_m'])
                if not math.isfinite(rim_offset) or not 0.005 <= rim_offset <= 0.25:
                    raise ValueError('rim_offset_m must be within [0.005, 0.25]')
            if 'rim_direction_camera_xy' in path:
                direction = finite_vector(path['rim_direction_camera_xy'], 2,
                                          'rim_direction_camera_xy')
                if sum(value * value for value in direction) < 1e-12:
                    raise ValueError('rim_direction_camera_xy must be nonzero')
            align_jaws = path.get('align_jaws_to_target_axis', False)
            if type(align_jaws) is not bool:
                raise ValueError('align_jaws_to_target_axis must be a YAML boolean')
            if align_jaws:
                if not str(path.get('target_axis_mode', '')).strip():
                    raise ValueError('align_jaws_to_target_axis requires target_axis_mode')
                if float(recipe.get('camera_right_offset_m', 0.0)) != 0.0:
                    raise ValueError(
                        'align_jaws_to_target_axis requires camera_right_offset_m: 0.0')
                if float(path.get('rim_offset_m', 0.0)) != 0.0:
                    raise ValueError('align_jaws_to_target_axis excludes rim_offset_m')
                jaw_axis = finite_vector(
                    path.get('jaw_axis_tcp', [0.0, 1.0, 0.0]), 3, 'jaw_axis_tcp')
                if sum(value * value for value in jaw_axis) < 1e-12:
                    raise ValueError('jaw_axis_tcp must be nonzero')
            if 'jaw_target_tcp_m' in path:
                jaw_target = float(path['jaw_target_tcp_m'])
                if not math.isfinite(jaw_target) or not 0.0 <= jaw_target <= 0.15:
                    raise ValueError('jaw_target_tcp_m must be within [0.00, 0.15]')
        elif recipe['start_handler'] == 'side_grasp':
            post_final_descent = float(path.get('post_final_descent_m', 0.0))
            if (not math.isfinite(post_final_descent) or
                    not 0.0 <= post_final_descent <= 0.10):
                raise ValueError('post_final_descent_m must be within [0, 0.10]')
            distance = float(path['advance_distance_m'])
            if not math.isfinite(distance) or not 0.0 < distance <= clearance:
                raise ValueError('advance_distance_m must be within (0, clearance]')
            axis = finite_vector(path['tool_axis_tcp'], 3, 'tool_axis_tcp')
            if sum(v*v for v in axis) < 1e-12:
                raise ValueError('tool_axis_tcp must be nonzero')
            for key in ('orientation_tolerance_rad', 'tool_roll_tolerance_rad'):
                value = float(path[key])
                if not math.isfinite(value) or not 0.0 < value <= 0.35:
                    raise ValueError(f'{key} must be within (0, 0.35]')
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f'invalid grasp recipe: {exc}')
    return errors
