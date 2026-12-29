"""Regression checks for independent checkpoint label maps and merged targets."""
from types import SimpleNamespace as S

import numpy as np

from piper_restaurant_manipulation.restaurant_object_pose_node import RestaurantObjectPoseNode as Detector
from test_audit import launch_nodes
from launch_ros.utilities import evaluate_parameters


def box(class_id, score, coords=(10, 10, 50, 50)):
    return S(cls=[class_id], conf=[score],
             xyxy=[S(cpu=lambda: S(numpy=lambda: np.array(coords)))])


def test_two_models_keep_local_class_ids_and_best_valid_detection():
    # Verify merged detections honor each checkpoint's own class map, area limits, and max confidence.
    class Host:
        detect_objects = Detector.detect_objects
        best_detections = Detector.best_detections
        targets = ['milk', 'banana']
        selected_object = ''

        def get_parameter(self, key):
            return S(value={'confidence': 0.2, 'inference_size': 640,
                            'min_bbox_area_ratio': 0.001,
                            'max_bbox_area_ratio': 0.9}[key])

    host = Host()
    images = []

    def model(names, boxes):
        def predict(image, **kwargs):
            images.append(image)
            return [S(boxes=boxes)]
        return S(names=names, predict=predict)

    host.models = [
        model({0: 'milk'}, [box(0, 0.6)]),
        model({0: 'banana', 1: 'milk', 2: 'unconfigured'}, [
            box(0, 0.8), box(0, 0.3), box(1, 0.9), box(2, 0.99),
            box(0, 0.99, (0, 0, 100, 100))]),
    ]
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    found = host.detect_objects(image)
    assert set(found) == {'milk', 'banana'}
    assert found['banana'][0] == 0.8
    assert found['milk'][0] == 0.9
    assert len(images) == 2 and all(item is image for item in images)


def test_selected_food_target_runs_only_its_food_model():
    # Verify selecting a target skips checkpoints that do not contain that class.
    class Host:
        detect_objects = Detector.detect_objects
        best_detections = Detector.best_detections
        targets = ['milk', 'chilli_sauce']
        selected_object = 'chilli_sauce'

        def get_parameter(self, key):
            return S(value={'confidence': 0.2, 'inference_size': 640,
                            'min_bbox_area_ratio': 0.001,
                            'max_bbox_area_ratio': 0.9}[key])

    calls = []
    def model(names, boxes):
        def predict(image, **kwargs):
            calls.append(names)
            return [S(boxes=boxes)]
        return S(names=names, predict=predict)

    host = Host()
    host.models = [model({0: 'milk'}, [box(0, 0.9)]),
                   model({0: 'chilli_sauce'}, [box(0, 0.8)])]
    found = host.detect_objects(np.zeros((100, 100, 3), dtype=np.uint8))
    assert set(found) == {'chilli_sauce'}
    assert calls == [{0: 'chilli_sauce'}]


def test_step2_passes_both_model_overrides():
    # Verify Step 2 forwards both model_path and food_model_path launch arguments to the detector.
    context, nodes = launch_nodes('step2_perception.launch.py', {
        'model_path': '/tmp/service.pt', 'food_model_path': '/tmp/food.pt'})
    parameters = evaluate_parameters(context, nodes[0]._Node__parameters)[-1]
    assert parameters['model_path'] == '/tmp/service.pt'
    assert parameters['food_model_path'] == '/tmp/food.pt'


def test_brief_detection_dropout_keeps_an_acquired_target_stable():
    # Verify stability persists through brief misses and clears once detection_timeout_frames is hit.
    class History(list):
        maxlen = 8

    class Host:
        on_miss = Detector.on_miss

        def get_parameter(self, key):
            return S(value={'detection_timeout_frames': 10}[key])

    host = Host()
    host.misses = {'chilli_sauce': 0}
    host.histories = {'chilli_sauce': History(range(8))}
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    assert host.on_miss('chilli_sauce') is True
    # A sustained ten-frame loss clears the target and publishes unstable.
    assert host.on_miss('chilli_sauce') is False
