"""Principal axis and mid-length grasp point of a thin object such as a fork.

YOLO supplies only an axis-aligned box.  For a diagonal fork that box cannot
tell the two diagonals apart, and its centre is not guaranteed to lie on the
fork.  Inside the box the object is separated from the table by colour
contrast; the major axis of the largest region gives the in-plane direction,
and the point halfway between both ends along that axis is the grasp point.
The region centroid is deliberately not used: the wide tines pull it toward
the head of the fork.

Everything here is ROS-independent so it can be tested on synthetic images.
"""
import math
from collections import namedtuple

import cv2
import numpy as np


AxisEstimate = namedtuple(
    'AxisEstimate', 'grasp_px direction_px length_px elongation source')


def wrap_axis(angle):
    """Wrap an undirected axis angle into [-pi/2, pi/2)."""
    return (float(angle) + math.pi / 2.0) % math.pi - math.pi / 2.0


def axial_mean(angles):
    """Mean of undirected axis angles (theta and theta+pi are identical)."""
    doubled = np.asarray(angles, dtype=float) * 2.0
    return wrap_axis(0.5 * math.atan2(float(np.mean(np.sin(doubled))),
                                      float(np.mean(np.cos(doubled)))))


def _mask_axis(image, bbox, padding_ratio, min_contrast, min_elongation,
               position_fraction, min_pixels):
    """Segment the object in Lab space and compute its PCA major axis and grasp point."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(float, bbox)
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    # Pad the tight YOLO box so its border ring samples only the table.
    pad = padding_ratio * max(x2 - x1, y2 - y1)
    left, top = max(0, int(math.floor(x1 - pad))), max(0, int(math.floor(y1 - pad)))
    right = min(width, int(math.ceil(x2 + pad)))
    bottom = min(height, int(math.ceil(y2 + pad)))
    if right - left < 8 or bottom - top < 8:
        return None
    lab = cv2.cvtColor(image[top:bottom, left:right],
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = max(2, int(round(0.08 * min(lab.shape[:2]))))
    border = np.concatenate([
        lab[:ring].reshape(-1, 3), lab[-ring:].reshape(-1, 3),
        lab[:, :ring].reshape(-1, 3), lab[:, -ring:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    scaled = np.clip(distance, 0.0, 255.0).astype(np.uint8)
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # A thin object is a small pixel minority, so Otsu alone can split inside
    # the table texture.  Never threshold below the table's own noise level.
    noise = float(np.percentile(np.linalg.norm(border - background, axis=1), 99))
    threshold = max(float(otsu), 1.5 * noise, float(min_contrast))
    mask = np.where(distance > threshold, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(mask)
    if count < 2:
        return None
    # Choose the region with the most pixels inside the original box.
    inner = labels[max(0, int(y1) - top):int(math.ceil(y2)) - top,
                   max(0, int(x1) - left):int(math.ceil(x2)) - left]
    votes = np.bincount(inner.ravel(), minlength=count)
    votes[0] = 0
    best = int(np.argmax(votes))
    if votes[best] < min_pixels:
        return None
    ys, xs = np.nonzero(labels == best)
    # The padding is table only; a region reaching it is texture, a shadow or
    # a neighbouring object merged with the fork, so its axis is not trusted.
    if (xs.min() == 0 or ys.min() == 0 or
            xs.max() == right - left - 1 or ys.max() == bottom - top - 1):
        return None
    points = np.column_stack([xs + left, ys + top]).astype(float)
    mean = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov((points - mean).T))
    major = eigenvectors[:, 1]
    elongation = math.sqrt(float(eigenvalues[1]) / max(float(eigenvalues[0]), 1e-6))
    if elongation < min_elongation:
        return None
    # Canonical sign so successive frames report the same direction.
    if major[0] < 0.0 or (abs(major[0]) < 1e-9 and major[1] < 0.0):
        major = -major
    normal = np.array([-major[1], major[0]])
    along = (points - mean) @ major
    start, end = float(along.min()), float(along.max())
    target = start + position_fraction * (end - start)
    # Centre the point across the object's width at that axial position.
    band = max(1.5, 0.03 * (end - start))
    across = ((points - mean) @ normal)[np.abs(along - target) <= band]
    offset = float(np.median(across)) if across.size else 0.0
    grasp = mean + target * major + offset * normal
    return AxisEstimate((float(grasp[0]), float(grasp[1])),
                        (float(major[0]), float(major[1])),
                        end - start, elongation, 'mask')


def _bbox_axis(bbox, min_aspect):
    """Fallback for a nearly image-aligned object whose box is unambiguous."""
    x1, y1, x2, y2 = map(float, bbox)
    box_width, box_height = x2 - x1, y2 - y1
    aspect = max(box_width, box_height) / max(min(box_width, box_height), 1e-6)
    if aspect < min_aspect:
        return None
    direction = (1.0, 0.0) if box_width >= box_height else (0.0, 1.0)
    return AxisEstimate(((x1 + x2) / 2.0, (y1 + y2) / 2.0), direction,
                        max(box_width, box_height), aspect, 'bbox')


def estimate_elongated_axis(image, bbox, *, padding_ratio=0.15, min_contrast=12.0,
                            min_elongation=3.0, position_fraction=0.5,
                            min_pixels=30, bbox_min_aspect=2.5):
    """Return an AxisEstimate in full-image pixels, or None when ambiguous."""
    estimate = _mask_axis(image, bbox, padding_ratio, min_contrast,
                          min_elongation, position_fraction, min_pixels)
    return estimate if estimate is not None else _bbox_axis(bbox, bbox_min_aspect)


def _rotation_matrix(quaternion):
    """Convert a unit quaternion in [x, y, z, w] order to a 3x3 rotation matrix."""
    x, y, z, w = (float(value) for value in quaternion)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('invalid camera rotation')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pixel_on_plane(u, v, k, rotation_xyzw, translation_xyz, plane_z):
    """Intersect the optical ray through pixel (u, v) with base-frame z=plane_z."""
    ray = _rotation_matrix(rotation_xyzw) @ np.array(
        [(u - k[2]) / k[0], (v - k[5]) / k[4], 1.0])
    origin = np.asarray(translation_xyz, dtype=float)
    if ray[2] > -1e-6:
        return None
    scale = (float(plane_z) - origin[2]) / ray[2]
    return origin + scale * ray if scale > 0.0 else None


def axis_yaw_in_base(estimate, k, rotation_xyzw, translation_xyz, plane_z):
    """Return the object's horizontal axis angle in the base frame, or None.

    Both ends are projected onto the table plane through their own camera
    rays, so an oblique view does not distort the measured direction.
    """
    half = max(10.0, 0.5 * float(estimate.length_px))
    u, v = estimate.grasp_px
    du, dv = estimate.direction_px
    ends = [pixel_on_plane(u + sign * half * du, v + sign * half * dv, k,
                           rotation_xyzw, translation_xyz, plane_z)
            for sign in (-1.0, 1.0)]
    if ends[0] is None or ends[1] is None:
        return None
    dx, dy = ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]
    if math.hypot(dx, dy) < 1e-4:
        return None
    return wrap_axis(math.atan2(dy, dx))
