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
    """Return the resolved override path, or the packaged config file path."""
    if override:
        return str(Path(override).expanduser().resolve())
    from ament_index_python.packages import get_package_share_directory
    return str(Path(get_package_share_directory('piper_restaurant_manipulation')) / 'config' / filename)


def load_mapping(path, key):
    """Load a YAML file with duplicate-key rejection and return the required mapping."""
    with open(path, encoding='utf-8') as stream:
        data = yaml.load(stream, Loader=UniqueKeyLoader)
    if not isinstance(data, dict) or not isinstance(data.get(key), dict):
        raise ValueError(f'{path} must contain a {key} mapping')
    return data[key]


def load_pick_parameters(path):
    """Load coordinator ROS parameters and reject legacy parameters moved into recipes/observations."""
    node = load_mapping(path, 'agx_restaurant_grab_coordinator')
    parameters = node.get('ros__parameters')
    if not isinstance(parameters, dict):
        raise ValueError(f'{path}: ros__parameters must be a mapping')
    legacy = {'supported_objects', 'watch_arm_positions', 'grabmilk_arm_positions'}
    obsolete = sorted(key for key in parameters if key in legacy or
                      key.startswith('milk_'))
    if obsolete:
        raise ValueError(f'{path}: migrated parameters {obsolete}; put object values in '
                         'restaurant_grasp_recipes.yaml and watch in restaurant_observation.yaml')
    return parameters


def load_recipes(path):
    """Load and validate object grasp recipes, enforcing schema, types, and unique aliases."""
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
    """Verify nested recipe section types, boolean flags, and optional place joint vector."""
    for key in ('poses', 'path', 'gripper', 'alignment', 'view_gate',
                'tcp_alignment', 'commissioning'):
        if key in recipe and not isinstance(recipe[key], dict):
            raise ValueError(f'{key} must be a mapping')
    path = recipe.get('path', {})
    if 'final_approach_distance_m' in path:
        if recipe.get('start_handler') != 'fruit_aim':
                raise ValueError('obsolete final_approach_distance_m; use advance_distance_m '
                                 'for side_grasp or final_standoff_m for fruit_aim')
    boolean_keys = {'enabled', 'calibrated', 'range_calibrated', 'use_final_approach',
                    'require_uncropped_box', 'perception_enabled', 'place_at_pregrasp',
                    'close_gripper_after_place'}

    def check_flags(mapping):
        for key, value in mapping.items():
            if key in boolean_keys and type(value) is not bool:
                raise ValueError(f'{key} must be a YAML boolean, not a quoted string')
            if isinstance(value, dict):
                check_flags(value)
    check_flags(recipe)
    poses = recipe.get('poses', {})
    if 'place_joint_positions' in poses:
        finite_vector(poses['place_joint_positions'], 6, 'place_joint_positions')


def finite_vector(values, length, label):
    """Convert a sequence of exact length to finite floats or raise ValueError."""
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f'{label} must contain {length} values')
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f'{label} must be finite')
    return result


def observation_pose(observations, name):
    """Return the 6-joint vector (rad) for an enabled and calibrated observation pose."""
    profile = observations.get(name, {})
    if not isinstance(profile, dict):
        raise ValueError(f'observation {name!r} must be a mapping')
    if profile.get('enabled') is not True or profile.get('calibrated') is not True:
        raise ValueError(f'observation {name!r} is disabled or uncalibrated')
    return finite_vector(profile.get('joint_positions'), 6, f'{name}.joint_positions')


def recipe_aliases(recipes):
    """Build a case-insensitive alias-to-canonical-name map, rejecting collisions."""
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
    """Return deduplicated perception class names across all perception-enabled recipes."""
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
        if handler == 'top_down':
            q = finite_vector(path.get('orientation_xyzw'), 4, 'orientation_xyzw')
            if abs(sum(v*v for v in q) - 1.0) > 0.01:
                raise ValueError('orientation_xyzw must be a unit quaternion')
            for key in ('grasp_offset_z_m', 'lift_distance_m'):
                value = float(path[key])
                if not math.isfinite(value) or not 0.0 <= value <= 0.20:
                    raise ValueError(f'{key} must be within [0, 0.20]')
            if float(path['lift_distance_m']) <= 0.0:
                raise ValueError('lift_distance_m must be positive')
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
