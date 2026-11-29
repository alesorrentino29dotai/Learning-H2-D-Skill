"""Simulated H2-D + slam_toolbox (mapping) + Nav2 + RViz.

    ros2 launch /opt/h2d/ros/launch/h2d_nav.launch.py seed:=3 rviz:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_launch_description():
    seed = LaunchConfiguration("seed")
    rviz = LaunchConfiguration("rviz")
    nav2_dir = get_package_share_directory("nav2_bringup")

    sim = ExecuteProcess(
        cmd=["python3", os.path.join(HERE, "h2d_sim_node.py"), "--ros-args", "-p", ["seed:=", seed]],
        output="screen",
    )
    # slam_toolbox is a lifecycle node in Jazzy: its own launch file configures and activates it.
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")),
        launch_arguments={
            "use_sim_time": "true",
            "slam_params_file": os.path.join(HERE, "config", "slam_toolbox.yaml"),
            "autostart": "true",
        }.items(),
    )
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_dir, "launch", "navigation_launch.py")),
        launch_arguments={
            "use_sim_time": "true",
            "params_file": os.path.join(HERE, "config", "nav2.yaml"),
            "autostart": "true",
        }.items(),
    )
    rviz_node = Node(
        package="rviz2", executable="rviz2", condition=IfCondition(rviz),
        arguments=["-d", os.path.join(nav2_dir, "rviz", "nav2_default_view.rviz")],
        parameters=[{"use_sim_time": True}], output="log",
    )
    return LaunchDescription([
        DeclareLaunchArgument("seed", default_value="0", description="random room layout"),
        DeclareLaunchArgument("rviz", default_value="true"),
        sim,
        # SLAM and Nav2 start once the simulation publishes clock, odometry and scans.
        TimerAction(period=3.0, actions=[slam]),
        TimerAction(period=6.0, actions=[nav2]),
        rviz_node,
    ])
