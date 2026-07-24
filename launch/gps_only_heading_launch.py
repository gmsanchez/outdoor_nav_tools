import launch
import launch_ros.actions


def generate_launch_description():

    gps_gyro_heading_node = launch_ros.actions.Node(
        package='outdoor_nav_tools',
        executable='gps_gyro_heading_node',
        name='gps_gyro_heading_node',
        output='screen',
        parameters=[{
            'gps_topic': 'ardusimple/fix',
            'imu_topic': '/phidgets_373223/imu/data',
            'min_gps_distance': 0.3,
            'complementary_alpha': 0.95,
            'frame_id' : 'phidgets_imu_link'
        }],
    )
        
    gps_only_heading_node = launch_ros.actions.Node(
        package='outdoor_nav_tools',
        executable='gps_only_heading_node',
        name='gps_only_heading_node',
        output='screen',
        parameters=[{
            'gps_topic': 'ardusimple/fix',
            'min_gps_distance': 0.3,
            'frame_id' : 'phidgets_imu_link'
        }],
    )


    return launch.LaunchDescription(
        [
            # gps_gyro_heading_node,
            gps_only_heading_node,
        ]
    )
