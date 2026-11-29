"""Sends one navigation goal to Nav2 and waits for the result.

    python3 ros/send_goal.py --x 2.0 --y 0.5 --yaw 0.0      # pose in the map frame
"""

import argparse
import math
import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.parameter import Parameter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0, help="simulated seconds")
    args = parser.parse_args()

    rclpy.init()
    nav = BasicNavigator()
    nav.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nav.waitUntilNav2Active(localizer="slam_toolbox")
    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.header.stamp = nav.get_clock().now().to_msg()
    goal.pose.position.x, goal.pose.position.y = args.x, args.y
    goal.pose.orientation.z, goal.pose.orientation.w = math.sin(args.yaw / 2), math.cos(args.yaw / 2)
    nav.goToPose(goal)
    start = nav.get_clock().now()
    while not nav.isTaskComplete():
        feedback = nav.getFeedback()
        if feedback and (nav.get_clock().now() - start).nanoseconds / 1e9 > args.timeout:
            nav.cancelTask()
            print("timeout: goal cancelled")
            break
    result = nav.getResult()
    print(f"result: {result.name}")
    rclpy.shutdown()
    sys.exit(0 if result == TaskResult.SUCCEEDED else 1)


if __name__ == "__main__":
    main()
