import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'outdoor_nav_tools'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.py'))),
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml'))),        
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gmsanchez',
    maintainer_email='sanchez.guido@gmail.com',
    description='Vibe-coded packages to estimate heading using only GPS measurements and maybe, gyroscope.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'gps_gyro_heading_node = outdoor_nav_tools.gps_gyro_heading_node:main',
            'gps_only_heading_node = outdoor_nav_tools.gps_only_heading_node:main',              
        ],
    },
)
