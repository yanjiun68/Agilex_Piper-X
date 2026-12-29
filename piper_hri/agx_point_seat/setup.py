from glob import glob
from setuptools import find_packages, setup

package_name = 'agx_point_seat'
setup(
    name=package_name, version='0.1.0', packages=find_packages(),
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
    entry_points={'console_scripts': [
        'seat_pose_node = agx_point_seat.seat_pose_node:main',
        'hric_coordinator = agx_point_seat.hric_coordinator:main',
        'perception_mode_manager = agx_point_seat.perception_mode_manager:main',
    ]},
)
