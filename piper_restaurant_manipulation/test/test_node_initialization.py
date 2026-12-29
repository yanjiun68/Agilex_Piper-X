"""Construct real ROS nodes in an isolated domain with all motion clients replaced."""
import importlib
from types import SimpleNamespace as S

import pytest
import rclpy

from test_refactor import FOOD_CLASSES, ROOT


@pytest.mark.parametrize('module_name,class_name,node_name,config', [
    ('restaurant_grab_coordinator', 'RestaurantGrabCoordinator', 'agx_restaurant_grab_coordinator', 'restaurant_pick.yaml'),
    ('restaurant_object_pose_node', 'RestaurantObjectPoseNode', 'agx_restaurant_object_detector', 'restaurant_perception.yaml'),
])
def test_real_node_initialization_without_hardware(monkeypatch, module_name, class_name, node_name, config):
    # Verify coordinator and detector construct cleanly with mocked clients/models and issue zero motion goals.
    module = importlib.import_module(f'agx_restaurant.{module_name}')
    motion_requests = []

    def forbidden_goal(*args, **kwargs):
        motion_requests.append(args)
        raise AssertionError('node initialization attempted a motion request')

    if hasattr(module, 'ActionClient'):
        monkeypatch.setattr(module, 'ActionClient', lambda *a, **kw: S(
            server_is_ready=lambda: False, wait_for_server=lambda **kw: False,
            send_goal_async=forbidden_goal))
    cls = getattr(module, class_name)
    if module_name == 'restaurant_object_pose_node':
        monkeypatch.setattr(module, 'YOLO', lambda path: S(
            names=dict(enumerate(FOOD_CLASSES if 'food' in path else
                                 ['milk', 'cereal', 'cup', 'tray']))))
    args = ['--ros-args', '-r', f'__node:={node_name}']
    if config:
        args.extend(['--params-file', str(ROOT / 'config' / config)])
    args.extend(['-p', f'grasp_recipes_path:={ROOT / "config/restaurant_grasp_recipes.yaml"}',
                 '-p', f'observation_config_path:={ROOT / "config/restaurant_observation.yaml"}',
                 '-p', 'model_path:=unused_mock_model.pt',
                 '-p', 'food_model_path:=unused_mock_food_model.pt'])
    rclpy.init(args=args, domain_id=217)
    node = None
    try:
        node = cls()
        assert node.get_name() == node_name
        if module_name == 'restaurant_grab_coordinator':
            assert node.objects == ('milk', 'cereal', 'cup', 'tray', 'can', 'apple', 'banana', 'strawberry', 'lemon', 'mustard_sauce', 'chilli_sauce', 'chips', 'pocky', 'sardin')
            assert node.stage == 'IDLE' and not node.running
            assert node.pick_server is not None and node.place_server is not None
            assert node.get_parameter('camera_extrinsics_configured').value is True
            assert node.start_recipe_errors('milk') == []
            assert node.start_recipe_errors('cereal') == []
        if module_name == 'restaurant_object_pose_node':
            assert node.targets == ['milk', 'cereal', 'cup', 'tray'] + FOOD_CLASSES
            assert len(node.models) == 2
            assert 'banana' in node.pose_pubs and 'banana' in node.stable_pubs
            node.on_selected_object(S(data='cereal'))
            assert node.selected_object == 'cereal'
        assert motion_requests == []
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
