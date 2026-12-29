from glob import glob
from setuptools import find_packages, setup

package_name = 'piper_serve'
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
        'towel_pose_node = piper_serve.towel_pose_node:main',
        'wipe_coordinator = piper_serve.wipe_coordinator:main',
        'wipe_ready_node = piper_serve.wipe_ready_node:main',
        'cancel_wipe_action = piper_serve.action_tools:main',
    ]},
)
