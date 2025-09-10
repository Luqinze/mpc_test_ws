from setuptools import setup, find_packages
from pathlib import Path

package_name = 'mpc_test'
share_files = [
    ('share/' + package_name + '/launch', ['launch/simulate_mpc.launch.py']),
    ('share/' + package_name + '/rviz', ['rviz/mpc_test.rviz']),
]

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(include=[package_name, package_name + '.*']),
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        *share_files
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    maintainer_email='you@example.com',
    description='MPC path tracking sim (rear-wheel steering) in ROS2 + RViz',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'path_generator = mpc_test.path_generator:main',
            'mpc_sim_node = mpc_test.mpc_sim_node:main',
        ],
    },
)

