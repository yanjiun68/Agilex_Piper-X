"""Regression checks for independent checkpoint label maps and merged targets."""
from types import SimpleNamespace as S

import numpy as np

from piper_pick_place.pnp_object_pose_node import PnPObjectPoseNode as Detector
from test_audit import launch_nodes
from launch_ros.utilities import evaluate_parameters


def box(class_id, score, coords=(10, 10, 50, 50)):
    return S(cls=[class_id], conf=[score],
             xyxy=[S(cpu=lambda: S(numpy=lambda: np.array(coords)))])


def test_two_models_keep_local_class_ids_and_best_valid_detection():
    class Host:
        detect_objects = Detector.detect_objects
        best_detections = Detector.best_detections
        targets = ['milk', 'rack']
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
        model({0: 'rack', 1: 'milk', 2: 'unconfigured'}, [
            box(0, 0.8), box(0, 0.3), box(1, 0.9), box(2, 0.99),
            box(0, 0.99, (0, 0, 100, 100))]),
    ]
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    found = host.detect_objects(image)
    assert set(found) == {'milk', 'rack'}
    assert found['rack'][0] == 0.8
    assert found['milk'][0] == 0.9
    assert len(images) == 2 and all(item is image for item in images)


def test_selected_target_runs_only_its_matching_model():
    class Host:
        detect_objects = Detector.detect_objects
        best_detections = Detector.best_detections
        targets = ['milk', 'rack']
        selected_object = 'rack'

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
                   model({0: 'rack'}, [box(0, 0.8)])]
    found = host.detect_objects(np.zeros((100, 100, 3), dtype=np.uint8))
    assert set(found) == {'rack'}
    assert calls == [{0: 'rack'}]


def test_selected_object_keeps_rack_model_running():
    class Host:
        detect_objects = Detector.detect_objects
        best_detections = Detector.best_detections
        targets = ['cup', 'rack']
        selected_object = 'cup'
        always_detect_objects = {'rack'}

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
    host.models = [model({0: 'cup'}, [box(0, 0.9)]),
                   model({0: 'rack'}, [box(0, 0.8)])]
    found = host.detect_objects(np.zeros((100, 100, 3), dtype=np.uint8))
    assert set(found) == {'cup', 'rack'}
    assert calls == [{0: 'cup'}, {0: 'rack'}]


def test_checkpoint_label_alias_keeps_public_cereal_name():
    class Host:
        best_detections = Detector.best_detections
        canonical_model_label = Detector.canonical_model_label
        model_label_aliases = {'ceral': 'cereal'}
        targets = ['cereal']

        def get_parameter(self, key):
            return S(value={'min_bbox_area_ratio': 0.001,
                            'max_bbox_area_ratio': 0.9}[key])

    found = Host().best_detections(
        [box(0, 0.9)], (100, 100), {0: 'ceral'})
    assert set(found) == {'cereal'}


def test_step2_passes_both_model_overrides():
    context, nodes = launch_nodes('step2_perception.launch.py', {
        'model_path': '/tmp/service.pt', 'food_model_path': '/tmp/food.pt'})
    parameters = evaluate_parameters(context, nodes[0]._Node__parameters)[-1]
    assert parameters['model_path'] == '/tmp/service.pt'
    assert parameters['food_model_path'] == '/tmp/food.pt'


def test_brief_detection_dropout_keeps_an_acquired_target_stable():
    class History(list):
        maxlen = 8

    class Host:
        on_miss = Detector.on_miss

        def get_parameter(self, key):
            return S(value={'detection_timeout_frames': 10}[key])

    host = Host()
    host.misses = {'rack': 0}
    host.histories = {'rack': History(range(8))}
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    assert host.on_miss('rack') is True
    # A sustained ten-frame loss clears the target and publishes unstable.
    assert host.on_miss('rack') is False
