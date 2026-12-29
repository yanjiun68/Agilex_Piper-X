"""Setuptools packaging for the piper_pick_place ROS 2 Python package."""
from glob import glob
from setuptools import find_packages, setup

package_name = 'piper_pick_place'
setup(
    name=package_name, version='0.1.0', packages=find_packages(),
    # Install ament index marker, manifest, launch/config assets, models,
    # printable calibration targets, and standalone calibration helper scripts.
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/models', glob('models/*.pt')),
        ('share/' + package_name + '/calibration', glob('calibration/*')),
        ('share/' + package_name + '/tools', glob('tools/*.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='agx', maintainer_email='agilexrobotics@gmail.com', license='Apache-2.0',
    # ROS 2 executable entry points exposed via `ros2 run piper_pick_place <name>`.
    entry_points={'console_scripts': [
        'pnp_object_pose_node = piper_pick_place.pnp_object_pose_node:main',
        'rack_corners_detector = piper_pick_place.rack_corners_detector:main',
        'rack_corners_tf_bridge = piper_pick_place.rack_corners_tf_bridge:main',
        'rack_place_targets = piper_pick_place.rack_place_targets:main',
        'pnp_grab_coordinator = piper_pick_place.pnp_grab_coordinator:main',
        'gpsr_manipulation_adapter = piper_pick_place.gpsr_manipulation_adapter:main',
    ]},
)
