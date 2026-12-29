"""Depth sampling regression checks for glossy food targets."""
from types import SimpleNamespace as S

from piper_restaurant_manipulation.restaurant_object_pose_node import RestaurantObjectPoseNode as Detector
import numpy as np


class Host:
    detection_depth_m = Detector.detection_depth_m

    values = {
        'depth_window_px': 2,
        'depth_min_valid_pixels': 5,
        'bbox_depth_inner_ratio': 0.50,
        'bbox_depth_min_valid_pixels': 20,
        'min_depth_m': 0.10,
        'max_depth_m': 1.20,
    }

    def get_parameter(self, key):
        return S(value=self.values[key])


DETECTION = (0.97, np.array([10.0, 10.0, 90.0, 90.0]))


def test_red_point_depth_remains_the_first_choice():
    # Verify valid red-point neighborhood depth takes precedence over surrounding pixels.
    depth = np.full((100, 100), 800, dtype=np.uint16)
    depth[48:53, 48:53] = 275
    assert Host().detection_depth_m('lemon', DETECTION, (50, 50), depth, 0.001) == 0.275


def test_empty_red_point_uses_only_central_bbox_depth():
    # Verify a zero-depth hole falls back to the inner bbox median, excluding the table background.
    depth = np.full((100, 100), 850, dtype=np.uint16)  # surrounding table
    depth[30:71, 30:71] = 280                       # central lemon surface
    depth[48:53, 48:53] = 0                         # sensor hole at red point
    assert Host().detection_depth_m('lemon', DETECTION, (50, 50), depth, 0.001) == 0.280


def test_fallback_rejects_too_few_valid_pixels():
    # Verify fallback returns None when valid inner-bbox pixels are below threshold.
    depth = np.zeros((100, 100), dtype=np.uint16)
    depth[35:38, 35:38] = 280
    assert Host().detection_depth_m('lemon', DETECTION, (50, 50), depth, 0.001) is None
