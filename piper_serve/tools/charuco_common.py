"""Shared ChArUco settings and image quality checks for calibration tools."""

from pathlib import Path
import math

import cv2
import numpy as np
import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'charuco_calibration.yaml'


def load_settings(path=DEFAULT_CONFIG):
    """Read the ROS-style parameter file and reject inconsistent geometry."""
    with open(path, encoding='utf-8') as stream:
        params = yaml.safe_load(stream)['charuco_calibration']['ros__parameters']
    sx, sy = int(params['squares_x']), int(params['squares_y'])
    square, marker = float(params['square_length']), float(params['marker_length'])
    if sx < 2 or sy < 2 or not (0.0 < marker < square):
        raise ValueError('Invalid ChArUco dimensions')
    max_corners = (sx - 1) * (sy - 1)
    if not 4 <= int(params['min_detected_corners']) <= int(params['recommended_detected_corners']) <= max_corners:
        raise ValueError('Invalid ChArUco corner thresholds')
    if int(params['intrinsic_samples']) < 3 or int(params['hand_eye_samples']) < 3:
        raise ValueError('At least three samples are required')
    numeric = ('square_length', 'marker_length', 'target_reprojection_error_px',
               'working_distance', 'min_sampling_distance', 'max_sampling_distance',
               'capture_interval_sec', 'settling_time_sec', 'blur_variance_threshold')
    if not all(math.isfinite(float(params[key])) for key in numeric):
        raise ValueError('Calibration parameters must be finite')
    if not 0 < float(params['min_sampling_distance']) <= float(params['working_distance']) <= float(params['max_sampling_distance']):
        raise ValueError('Working distance must lie within the sampling range')
    if min(float(params['capture_interval_sec']), float(params['settling_time_sec']),
           float(params['blur_variance_threshold'])) < 0:
        raise ValueError('Time and blur thresholds must not be negative')
    if int(params['image_width']) <= 0 or int(params['image_height']) <= 0:
        raise ValueError('Image dimensions must be positive')
    if not params['eye_in_hand']:
        raise ValueError('Only eye-in-hand calibration is supported')
    if params['distortion_model'] != 'plumb_bob':
        raise ValueError('Only the plumb_bob camera model is supported')
    if params['hand_eye_method'] != 'PARK':
        raise ValueError('This calibration workflow supports the PARK method')
    return params


def make_board(params):
    """Build one board with the configured dictionary and OpenCV pattern."""
    name = str(params['dictionary'])
    dictionary_id = getattr(cv2.aruco, name, None)
    if dictionary_id is None:
        raise ValueError(f'Unknown ArUco dictionary: {name}')
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (int(params['squares_x']), int(params['squares_y'])),
        float(params['square_length']), float(params['marker_length']), dictionary)
    if hasattr(board, 'setLegacyPattern'):
        board.setLegacyPattern(bool(params['legacy_pattern']))
    elif params['legacy_pattern']:
        raise RuntimeError('This OpenCV version cannot select the legacy pattern')
    return board


def make_detector(board, params):
    """Create an OpenCV 4.7+ CharucoDetector with optional sub-pixel corner refinement."""
    if not hasattr(cv2.aruco, 'CharucoDetector'):
        raise RuntimeError('OpenCV with cv2.aruco.CharucoDetector is required (OpenCV 4.7 or newer)')
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = (
        cv2.aruco.CORNER_REFINE_SUBPIX if params['corner_refinement']
        else cv2.aruco.CORNER_REFINE_NONE)
    return cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), detector_params)


def detect(frame, detector, params):
    """Return detected corners and a quality summary, or raise ValueError."""
    if frame is None or frame.shape[:2] != (int(params['image_height']), int(params['image_width'])):
        raise ValueError('Image resolution does not match calibration settings')
    # Measure focus sharpness via the variance of the image Laplacian.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if params['reject_blurred_images'] and variance < float(params['blur_variance_threshold']):
        raise ValueError(f'Image rejected as blurred (Laplacian variance {variance:.1f})')
    corners, ids, _, _ = detector.detectBoard(gray)
    count = 0 if ids is None else len(ids)
    if count < int(params['min_detected_corners']):
        raise ValueError(f'Only {count} ChArUco corners detected')
    return corners, ids, variance
