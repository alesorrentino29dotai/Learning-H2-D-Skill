"""ROS 2 node that runs the H2-D MuJoCo simulation and talks like the robot to Nav2 and SLAM.

Publishes /clock, /odom with the odom -> base_link transform, the static transforms of the
sensors, and the H2-D Flagship sensors (see h2d_skill.sensors): chassis lidar (LaserScan),
chassis depth camera (depth image and point cloud), two ultrasonic sensors (Range), the
collision sensors (Bool), an IMU and the head camera. Subscribes to /cmd_vel.
Arms stay in their home pose; only the base moves.

    python3 ros/h2d_sim_node.py --ros-args -p seed:=3
"""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan, PointCloud2, PointField, Range
from std_msgs.msg import Bool
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from h2d_skill.sim import constants as C
from h2d_skill.sim import sensors as S
from h2d_skill.training.envs import H2DNavigateEnv

CMD_TIMEOUT = 0.3  # s without /cmd_vel before the base stops (Unitree's base does the same)


def _stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int((t - sec) * 1e9))


def _quat_yaw(yaw: float) -> tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)  # x, y, z, w


def _mat_to_quat(mat: np.ndarray) -> tuple[float, float, float, float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.reshape(-1))
    return float(q[1]), float(q[2]), float(q[3]), float(q[0])  # x, y, z, w


def _cloud(points: np.ndarray, frame: str, stamp: Time) -> PointCloud2:
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    msg.is_bigendian, msg.point_step = False, 12
    msg.row_step, msg.is_dense = 12 * len(points), True
    msg.data = points.astype(np.float32).tobytes()
    return msg


def _camera_info(camera: S.DepthCamera, header) -> CameraInfo:
    h, w = camera.spec.resolution
    info = CameraInfo(height=h, width=w, distortion_model="plumb_bob")
    info.header = header
    info.d = [0.0] * 5
    info.k = [camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [camera.fx, 0.0, camera.cx, 0.0, 0.0, camera.fy, camera.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


class SimNode(Node):
    def __init__(self):
        super().__init__("h2d_sim")
        self.declare_parameter("seed", 0)
        self.declare_parameter("realtime", True)
        self.declare_parameter("camera_rate", 10.0)
        self.declare_parameter("ultrasonic_rate", 10.0)
        self.env = H2DNavigateEnv(image_size=(48, 64))
        self.env.reset(seed=self.get_parameter("seed").value)
        self.realtime = self.get_parameter("realtime").value
        m, d = self.env.model, self.env.data
        self.lidar = S.Lidar2D(m, d)
        self.chassis_camera = S.DepthCamera(m, S.CHASSIS_DEPTH_CAMERA)
        self.head_camera = S.DepthCamera(m, S.HEAD_CAMERA)
        self.periods = {
            "lidar": 1.0 / S.LIDAR.rate,
            "camera": 1.0 / self.get_parameter("camera_rate").value,
            "ultrasonic": 1.0 / self.get_parameter("ultrasonic_rate").value,
        }
        self.next_time = dict.fromkeys(self.periods, 0.0)
        self.command = np.zeros(2)
        self.last_command = -math.inf
        self.prev_velocity = np.zeros(2)

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        T = S.TOPICS
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.create_publisher(Odometry, T["odom"], 10)
        self.pub_scan = self.create_publisher(LaserScan, T["scan"], sensor_qos)
        self.pub_imu = self.create_publisher(Imu, T["imu"], sensor_qos)
        self.pub_depth = self.create_publisher(Image, T["chassis_depth_image"], sensor_qos)
        self.pub_depth_info = self.create_publisher(CameraInfo, T["chassis_depth_info"], sensor_qos)
        self.pub_points = self.create_publisher(PointCloud2, T["chassis_depth_points"], sensor_qos)
        self.pub_head = self.create_publisher(Image, T["head_image"], sensor_qos)
        self.pub_head_info = self.create_publisher(CameraInfo, T["head_info"], sensor_qos)
        self.pub_range = {side: self.create_publisher(Range, T[f"ultrasonic_{side}"], sensor_qos) for side in C.SIDES}
        self.pub_bumper = self.create_publisher(Bool, T["bumper"], 10)
        self.create_subscription(Twist, T["cmd_vel"], self.on_cmd_vel, 10)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.publish_static_transforms()
        self.get_logger().info(f"room seed {self.get_parameter('seed').value}, table goal (x, y, yaw) {np.round(self.env.goal, 2)}")

    # ------------------------------------------------------------- inputs
    def on_cmd_vel(self, msg: Twist) -> None:
        self.command = np.array([msg.linear.x, msg.angular.z])
        self.last_command = self.env.data.time

    # ------------------------------------------------------------ outputs
    def publish_static_transforms(self) -> None:
        """base_link -> sensor frames, from the sites and cameras of the MuJoCo model."""
        m, d = self.env.model, self.env.data
        base = m.body("base_link").id
        base_pos, base_rot = d.xpos[base], d.xmat[base].reshape(3, 3)
        transforms = []
        for frame, pos, rot in S.sensor_poses(m, d):
            t = TransformStamped()
            t.header.frame_id, t.child_frame_id = S.FRAMES["base"], frame
            rel = base_rot.T @ (pos - base_pos)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, rel)
            q = _mat_to_quat(base_rot.T @ rot)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            transforms.append(t)
        # base_footprint on the floor under base_link (REP 105).
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = S.FRAMES["base"], S.FRAMES["footprint"]
        t.transform.translation.z = float(S.FLOOR_Z_IN_BASE)
        t.transform.rotation.w = 1.0
        transforms.append(t)
        self.static_tf.sendTransform(transforms)

    def publish_state(self, stamp: Time) -> None:
        env = self.env
        x, y, yaw = env.base_pose()
        v, w = env.base_velocity()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, S.FRAMES["odom"], S.FRAMES["base"]
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(x), float(y)
        q = _quat_yaw(yaw)
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = float(v), float(w)
        self.pub_odom.publish(odom)

        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, S.FRAMES["odom"], S.FRAMES["base"]
        t.transform.translation.x, t.transform.translation.y = float(x), float(y)
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf.sendTransform(t)

        dt = 1.0 / C.FPS
        accel = (np.array([v, w]) - self.prev_velocity) / dt
        self.prev_velocity = np.array([v, w])
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, S.FRAMES["imu"]
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = q
        imu.angular_velocity.z = float(w)
        imu.linear_acceleration.x = float(accel[0])
        imu.linear_acceleration.y = float(v * w)
        imu.linear_acceleration.z = 9.81
        self.pub_imu.publish(imu)

    def publish_lidar(self, stamp: Time) -> None:
        spec = self.lidar.spec
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, S.FRAMES["lidar"]
        scan.angle_min, scan.angle_max = spec.angle_min, spec.angle_max
        scan.angle_increment = (spec.angle_max - spec.angle_min) / (spec.samples - 1)
        scan.scan_time = 1.0 / spec.rate
        scan.range_min, scan.range_max = spec.range_min, spec.range_max
        scan.ranges = self.lidar.scan().astype(np.float32).tolist()
        self.pub_scan.publish(scan)

    def publish_cameras(self, stamp: Time) -> None:
        d = self.env.data
        _, depth = self.chassis_camera.render(d, rgb=False)
        h, w = depth.shape
        msg = Image(height=h, width=w, encoding="32FC1", is_bigendian=0, step=4 * w, data=depth.tobytes())
        msg.header.stamp, msg.header.frame_id = stamp, S.FRAMES["chassis_depth"]
        self.pub_depth.publish(msg)
        self.pub_depth_info.publish(_camera_info(self.chassis_camera, msg.header))
        self.pub_points.publish(_cloud(self.chassis_camera.points(depth), S.FRAMES["chassis_depth"], stamp))

        rgb, _ = self.head_camera.render(d, depth=False)
        h, w = rgb.shape[:2]
        msg = Image(height=h, width=w, encoding="rgb8", is_bigendian=0, step=3 * w, data=rgb.tobytes())
        msg.header.stamp, msg.header.frame_id = stamp, S.FRAMES["head_camera"]
        self.pub_head.publish(msg)
        self.pub_head_info.publish(_camera_info(self.head_camera, msg.header))

    def publish_contact_sensors(self, stamp: Time) -> None:
        m, d = self.env.model, self.env.data
        for side in C.SIDES:
            msg = Range(radiation_type=Range.ULTRASOUND, field_of_view=S.ULTRASONIC.field_of_view,
                        min_range=S.ULTRASONIC.range_min, max_range=S.ULTRASONIC.range_max)
            msg.header.stamp, msg.header.frame_id = stamp, S.FRAMES[f"ultrasonic_{side}"]
            msg.range = float(S.ultrasonic_range(m, d, side))
            self.pub_range[side].publish(msg)
        self.pub_bumper.publish(Bool(data=self.env.robot_collisions() > 0))

    # --------------------------------------------------------------- loop
    def run(self) -> None:
        env = self.env
        period = 1.0 / C.FPS
        next_tick = time.perf_counter()
        report_wall, report_sim = time.perf_counter(), env.data.time
        while rclpy.ok():
            if time.perf_counter() - report_wall > 10.0:
                factor = (env.data.time - report_sim) / (time.perf_counter() - report_wall)
                if factor < 0.9:
                    self.get_logger().warn(f"simulation at {factor:.2f}x real time")
                report_wall, report_sim = time.perf_counter(), env.data.time
            rclpy.spin_once(self, timeout_sec=0.0)
            if env.data.time - self.last_command > CMD_TIMEOUT:
                self.command = np.zeros(2)
            action = env.home_action()
            action[C.BASE_SLICE] = self.command
            env.simulate(action)
            now = env.data.time
            stamp = _stamp(now)
            self.pub_clock.publish(Clock(clock=stamp))
            self.publish_state(stamp)
            for sensor, publish in (("lidar", self.publish_lidar), ("camera", self.publish_cameras),
                                    ("ultrasonic", self.publish_contact_sensors)):
                if now >= self.next_time[sensor]:
                    publish(stamp)
                    self.next_time[sensor] = now + self.periods[sensor]
            if self.realtime:
                next_tick += period
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.perf_counter()


def main() -> None:
    rclpy.init()
    node = SimNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.chassis_camera.close()
        node.head_camera.close()
        node.env.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
