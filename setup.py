from setuptools import find_packages, setup

package_name = 'pingpong_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={
        package_name: [
            'models/*',
            'outputs/vision_calib/*.json',
            'training/*.sh',
            'tools/rl_sim/*.xml',
            'tools/rl_sim/*.yaml',
            'tools/rl_sim/meshes/*',
        ],
    },
    include_package_data=True,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='jacky',
    maintainer_email='yjk2261123518@163.com',
    description='Moz1 ping-pong perception, simulation training and robot control',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pingpong_node = pingpong_controller.pingpong_node:main',
        ],
    },
)
