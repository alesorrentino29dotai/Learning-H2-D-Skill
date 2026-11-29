"""Derives ros/config/nav2.yaml and slam_toolbox.yaml from the defaults of the installed packages."""
import sys, yaml
out = sys.argv[1]
nav = yaml.safe_load(open("/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml"))
print("top-level:", list(nav))
FOOTPRINT = "[[0.30, 0.29], [0.30, -0.29], [-0.34, -0.29], [-0.34, 0.29]]"  # base mesh outline, m
depth = {"topic": "/chassis_depth/points", "data_type": "PointCloud2", "marking": True, "clearing": True,
         "min_obstacle_height": 0.02, "max_obstacle_height": 1.25, "obstacle_max_range": 3.5, "obstacle_min_range": 0.0,
         "raytrace_max_range": 4.0, "raytrace_min_range": 0.0}
for name in ("local_costmap", "global_costmap"):
    p = nav[name][name]["ros__parameters"]
    p.pop("robot_radius", None)
    p["footprint"] = FOOTPRINT
    p["robot_base_frame"] = "base_footprint"
    for layer_name in p["plugins"]:
        layer = p[layer_name]
        if "observation_sources" in layer:
            layer["observation_sources"] = "scan chassis_depth"
            layer["chassis_depth"] = dict(depth)
            layer["scan"]["topic"] = "/scan"
            if "z_voxels" in layer:  # voxel grid from the floor up to 1.28 m, to hold the table top
                layer.update(origin_z=0.0, z_resolution=0.08, z_voxels=16, max_obstacle_height=1.3)
        if layer.get("plugin", "").endswith("InflationLayer"):
            layer.update(inflation_radius=0.55, cost_scaling_factor=4.0)
nav["global_costmap"]["global_costmap"]["ros__parameters"]["track_unknown_space"] = True

ctrl = nav["controller_server"]["ros__parameters"]
ctrl["controller_frequency"] = 20.0
fp = ctrl["FollowPath"]
print("controller:", fp["plugin"])
# Speed limits of the base. MPPI keeps loose acceleration limits: with the real ones (0.35 m/s^2)
# it commanded almost nothing; the velocity smoother below and the base itself enforce them.
fp.update(vx_max=0.5, vx_min=-0.2, vy_max=0.0, wz_max=1.0, ax_max=2.5, ax_min=-2.5, az_max=3.0, motion_model="DiffDrive")
for critic in fp.get("critics", []):
    if isinstance(fp.get(critic), dict) and "consider_footprint" in fp[critic]:
        fp[critic]["consider_footprint"] = True
gc = ctrl.get("general_goal_checker") or ctrl.get("goal_checker") or {}
gc.update(xy_goal_tolerance=0.15, yaw_goal_tolerance=0.2)

vs = nav["velocity_smoother"]["ros__parameters"]
vs.update(max_velocity=[0.5, 0.0, 1.0], min_velocity=[-0.2, 0.0, -1.0], max_accel=[0.3, 0.0, 1.5], max_decel=[-1.0, 0.0, -3.0])
bt = nav["bt_navigator"]["ros__parameters"]
bt["robot_base_frame"] = "base_footprint"
nav["behavior_server"]["ros__parameters"].update(robot_base_frame="base_footprint", max_rotational_vel=1.0, rotational_acc_lim=1.5)
if "collision_monitor" in nav:
    nav["collision_monitor"]["ros__parameters"]["base_frame_id"] = "base_footprint"
for unused in ("amcl", "map_server", "map_saver", "loopback_simulator"):
    nav.pop(unused, None)
for node in nav.values():
    if "ros__parameters" in node:
        node["ros__parameters"]["use_sim_time"] = True
for name in ("local_costmap", "global_costmap"):
    nav[name][name]["ros__parameters"]["use_sim_time"] = True
header = ("# Nav2 parameters for the simulated H2-D. Generated from the nav2_bringup defaults of ROS 2 Jazzy\n"
          "# and adapted: footprint of the base mesh, DiffDrive MPPI with the base limits, chassis lidar and\n"
          "# depth camera in the costmaps. No AMCL or map server: slam_toolbox provides map -> odom.\n")
open(f"{out}/nav2.yaml", "w").write(header + yaml.safe_dump(nav, sort_keys=False, default_flow_style=None, width=120))

slam = yaml.safe_load(open("/opt/ros/jazzy/share/slam_toolbox/config/mapper_params_online_async.yaml"))
sp = slam["slam_toolbox"]["ros__parameters"]
sp.update(use_sim_time=True, odom_frame="odom", map_frame="map", base_frame="base_footprint", scan_topic="/scan",
          mode="mapping", resolution=0.05, max_laser_range=20.0, minimum_travel_distance=0.2, minimum_travel_heading=0.2)
open(f"{out}/slam_toolbox.yaml", "w").write(
    "# slam_toolbox (online, asynchronous mapping) for the simulated H2-D chassis lidar.\n" + yaml.safe_dump(slam, sort_keys=False))
print("written")
