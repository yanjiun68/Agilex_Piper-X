from glob import glob
from setuptools import find_packages, setup

package_name = 'piper_restaurant_manipulation'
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
        'restaurant_object_pose_node = piper_restaurant_manipulation.restaurant_object_pose_node:main',
        'restaurant_grab_coordinator = piper_restaurant_manipulation.restaurant_grab_coordinator:main',
        'restaurant_object_selector = piper_restaurant_manipulation.restaurant_object_selector:main',
    ]},
)
