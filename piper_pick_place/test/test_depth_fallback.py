"""Depth sampling regression checks for glossy food targets."""
from types import SimpleNamespace as S

from piper_pick_place.pnp_object_pose_node import PnPObjectPoseNode as Detector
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


class RimHost:
    grasp_target_pixel = Detector.grasp_target_pixel
    recipes = {
        'bowl': {'path': {
            'rim_target_mode': 'bbox_image_left',
            'rim_bbox_fraction': 0.50,
        }},
        'cup': {'path': {}},
    }


def test_red_point_depth_remains_the_first_choice():
    depth = np.full((100, 100), 800, dtype=np.uint16)
    depth[48:53, 48:53] = 275
    assert Host().detection_depth_m('rack', DETECTION, (50, 50), depth, 0.001) == 0.275


def test_empty_red_point_uses_only_central_bbox_depth():
    depth = np.full((100, 100), 850, dtype=np.uint16)  # surrounding table
    depth[30:71, 30:71] = 280                       # central rack surface
    depth[48:53, 48:53] = 0                         # sensor hole at red point
    assert Host().detection_depth_m('rack', DETECTION, (50, 50), depth, 0.001) == 0.280


def test_fallback_rejects_too_few_valid_pixels():
    depth = np.zeros((100, 100), dtype=np.uint16)
    depth[35:38, 35:38] = 280
    assert Host().detection_depth_m('rack', DETECTION, (50, 50), depth, 0.001) is None


def test_bowl_grasp_pixel_tracks_the_current_bbox_left_rim():
    # Centre=(200, 300), width=200 px: 50% of its half width is 50 px.
    detection = (0.97, np.array([100.0, 200.0, 300.0, 400.0]))
    host = RimHost()
    assert host.grasp_target_pixel('bowl', detection, (200, 300)) == (150, 300)
    # All non-bowl targets retain their original centre-point behaviour.
    assert host.grasp_target_pixel('cup', detection, (200, 300)) == (200, 300)
