from glob import glob
from setuptools import find_packages, setup

package_name = 'piper_serve'
setup(
    name=package_name, version='0.1.0', packages=find_packages(),
    data_files=[
        # Register package in the ament index and install package metadata
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch entry points and YAML parameter/calibration files
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        # YOLO weights, printable ChArUco board assets, and standalone calibration scripts
        ('share/' + package_name + '/models', glob('models/*.pt')),
        ('share/' + package_name + '/calibration', glob('calibration/*')),
        ('share/' + package_name + '/tools', glob('tools/*.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='agx', maintainer_email='agilexrobotics@gmail.com', license='Apache-2.0',
    # ROS 2 executables exposed to `ros2 run` and launch files
    entry_points={'console_scripts': [
        'towel_pose_node = piper_serve.towel_pose_node:main',
        'wipe_coordinator = piper_serve.wipe_coordinator:main',
        'wipe_ready_node = piper_serve.wipe_ready_node:main',
        'cancel_wipe_action = piper_serve.action_tools:main',
    ]},
)
