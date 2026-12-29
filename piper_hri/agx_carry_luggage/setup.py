"""Package setup for agx_carry_luggage bag-handle perception."""
from glob import glob
from setuptools import find_packages, setup

package_name = 'agx_carry_luggage'
setup(
    name=package_name, version='0.1.0', packages=find_packages(),
    data_files=[
        # Register package in the ament index and ship manifest + YAML configs.
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='agx', maintainer_email='agilexrobotics@gmail.com', license='Apache-2.0',
    # ROS 2 executable node entry points.
    entry_points={'console_scripts': [
        'bag_pose_node = agx_carry_luggage.bag_pose_node:main',
    ]},
)
