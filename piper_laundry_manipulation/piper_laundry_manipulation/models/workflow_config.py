"""Validated workflow configuration objects, kept independent from ROS nodes."""
from dataclasses import dataclass
import math


def _joint_positions(node, parameter):
    """Read a six-element finite joint vector (radians) from a ROS parameter."""
    try:
        values = tuple(float(value) for value in node.get_parameter(parameter).value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f'{parameter} must contain numeric values') from exc
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        raise RuntimeError(f'{parameter} must contain six finite joint values')
    return values


def _number(node, parameter, lower, upper):
    """Read a finite float ROS parameter validated against [lower, upper]."""
    try:
        value = float(node.get_parameter(parameter).value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f'{parameter} must be numeric') from exc
    if not math.isfinite(value) or not lower <= value <= upper:
        raise RuntimeError(f'{parameter} must be within [{lower}, {upper}]')
    return value


@dataclass(frozen=True)
class PickBasketConfig:
    """Validated parameters for PickBasketWorkflow."""

    observation_joints: tuple[float, ...]
    target_timeout_s: float
    preapproach_m: float
    post_grasp_joints: tuple[float, ...]

    @classmethod
    def from_node(cls, node):
        """Build and validate config from coordinator ROS parameters."""
        return cls(
            _joint_positions(node, 'pick_basket_joint_positions'),
            _number(node, 'pick_basket_target_timeout_s', 0.1, 60.0),
            _number(node, 'pick_basket_preapproach_m', 0.005, 0.20),
            _joint_positions(node, 'pick_basket_post_grasp_joint_positions'),
        )


@dataclass(frozen=True)
class PickWasherConfig:
    """Validated parameters for PickWasherWorkflow."""

    observation_joints: tuple[float, ...]
    target_timeout_s: float
    approach_m: float
    preapproach_m: float

    @classmethod
    def from_node(cls, node):
        """Build and validate config, ensuring preapproach sits closer than approach."""
        config = cls(
            _joint_positions(node, 'pick_washer_joint_positions'),
            _number(node, 'pick_washer_target_timeout_s', 0.1, 60.0),
            _number(node, 'pick_washer_approach_m', 0.02, 0.20),
            _number(node, 'pick_washer_preapproach_m', 0.005, 0.20),
        )
        if config.preapproach_m >= config.approach_m:
            raise RuntimeError(
                'pick_washer_preapproach_m must be smaller than pick_washer_approach_m')
        return config


@dataclass(frozen=True)
class PlaceConfig:
    """Fixed pre-release and release joint poses (radians) for PlaceWorkflow."""

    pre_release_joints: tuple[float, ...] = (
        0.0, 1.0611601852125525, -1.3973804123167402,
        0.0, 0.3347541505325124, 0.0,
    )
    release_joints: tuple[float, ...] = (
        0.0, 1.0081196292444448, -1.026532852852985,
        0.0, 0.2887996313275017, 0.0,
    )
