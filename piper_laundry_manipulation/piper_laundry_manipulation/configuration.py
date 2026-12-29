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
    """Return the resolved override path, or the packaged config/<filename> path."""
    if override:
        return str(Path(override).expanduser().resolve())
    from ament_index_python.packages import get_package_share_directory
    return str(Path(get_package_share_directory('piper_laundry_manipulation')) / 'config' / filename)


def load_mapping(path, key):
    """Load a YAML file with duplicate-key rejection and return its top-level `key` dict."""
    with open(path, encoding='utf-8') as stream:
        data = yaml.load(stream, Loader=UniqueKeyLoader)
    if not isinstance(data, dict) or not isinstance(data.get(key), dict):
        raise ValueError(f'{path} must contain a {key} mapping')
    return data[key]


def load_pick_parameters(path):
    """Extract the `ros__parameters` dict for agx_laundry_grab_coordinator."""
    node = load_mapping(path, 'agx_laundry_grab_coordinator')
    parameters = node.get('ros__parameters')
    if not isinstance(parameters, dict):
        raise ValueError(f'{path}: ros__parameters must be a mapping')
    return parameters


def load_recipes(path):
    """Load and validate object_recipes entries (lowercase names, bool flags)."""
    recipes = load_mapping(path, 'object_recipes')
    if not recipes:
        raise ValueError('object_recipes cannot be empty')
    for name, recipe in recipes.items():
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
            raise ValueError(f'invalid recipe name: {name!r}')
        if not isinstance(recipe, dict):
            raise ValueError(f'{name} recipe must be a mapping')
        if type(recipe.get('perception_enabled')) is not bool:
            raise ValueError(f'{name}.perception_enabled must be a YAML boolean')
        source = recipe.get('perception_object', name)
        if not isinstance(source, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', source):
            raise ValueError(f'{name}.perception_object must be a lowercase topic component')
    return recipes


def finite_vector(values, length, label):
    """Validate that `values` is a sequence of `length` finite floats."""
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f'{label} must contain {length} values')
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f'{label} must be finite')
    return result


def observation_pose(observations, name):
    """Return the 6-joint radian vector for an enabled and calibrated observation pose."""
    profile = observations.get(name, {})
    if not isinstance(profile, dict):
        raise ValueError(f'observation {name!r} must be a mapping')
    if profile.get('enabled') is not True or profile.get('calibrated') is not True:
        raise ValueError(f'observation {name!r} is disabled or uncalibrated')
    return finite_vector(profile.get('joint_positions'), 6, f'{name}.joint_positions')


def perception_classes(recipes):
    """Return deduplicated perception_object names for enabled recipes, preserving order."""
    return list(dict.fromkeys(recipe.get('perception_object', name)
                             for name, recipe in recipes.items()
                             if recipe['perception_enabled']))


