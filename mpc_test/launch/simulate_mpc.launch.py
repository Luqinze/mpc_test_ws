
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    target_speed_kmh = LaunchConfiguration('target_speed_kmh', default='9.0')
    dt = LaunchConfiguration('dt', default='0.2')
    T  = LaunchConfiguration('T', default='10')
    brake_zone_pct = LaunchConfiguration('brake_zone_pct', default='0.10')

    # ✅ 用 Python 拼出 rviz 配置文件的绝对路径
    rviz_config = os.path.join(
        get_package_share_directory('mpc_test'),
        'rviz', 'mpc_test.rviz'
    )

    return LaunchDescription([
        DeclareLaunchArgument('target_speed_kmh', default_value='9.0'),
        DeclareLaunchArgument('dt', default_value='0.2'),
        DeclareLaunchArgument('T', default_value='10'),
        DeclareLaunchArgument('brake_zone_pct', default_value='0.10'),

        Node(
            package='mpc_test',
            executable='path_generator',
            name='path_generator',
            output='screen',
            parameters=[{
                'line_length': 60.0,
                'turn_radius': 20.0,
                'resolution': 1.0,
                'wheelbase': 4.318,
            }]
        ),
        Node(
            package='mpc_test',
            executable='mpc_sim_node',
            name='mpc_sim_node',
            output='screen',
            parameters=[{
                'target_speed_kmh': target_speed_kmh,
                'dt': dt,
                'T': T,
                'brake_zone_pct': brake_zone_pct,
            }]
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config]   # ✅ 正确传入配置路径
        ),
    ])

