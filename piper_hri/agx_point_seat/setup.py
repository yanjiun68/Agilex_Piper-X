"""Package setup for agx_point_seat perception, coordination, and calibration tools."""
from glob import glob
from setuptools import find_packages, setup

package_name = 'agx_point_seat'
setup(
    name=package_name, version='0.1.0', packages=find_packages(),
    data_files=[
        # Register package in the ament index and ship manifest.
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch entry points and ROS parameter YAML files.
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        # Pretrained YOLO weights, printable ChArUco boards, and calibration scripts.
        ('share/' + package_name + '/models', glob('models/*.pt')),
        ('share/' + package_name + '/calibration', glob('calibration/*')),
        ('share/' + package_name + '/tools', glob('tools/*.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='agx', maintainer_email='agilexrobotics@gmail.com', license='Apache-2.0',
    # ROS 2 executable node entry points.
    entry_points={'console_scripts': [
        'seat_pose_node = agx_point_seat.seat_pose_node:main',
        'hric_coordinator = agx_point_seat.hric_coordinator:main',
        'perception_mode_manager = agx_point_seat.perception_mode_manager:main',
    ]},
)
