"""Runtime compatibility helpers for ROS binary Python extensions."""

import importlib
import site
import sys


def preload_ros_numpy():
    """Load the distro NumPy ABI used to build cv_bridge and ROS OpenCV."""
    if 'numpy' in sys.modules:
        return
    original_path = list(sys.path)
    user_site = site.getusersitepackages()
    try:
        sys.path[:] = [path for path in sys.path if path != user_site]
        importlib.import_module('numpy')
    finally:
        sys.path[:] = original_path
