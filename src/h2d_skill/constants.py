"""Joint layout shared by the model, the environment, the expert and the dataset."""

SIDES = ("left", "right")

ARM_JOINT_SUFFIXES = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)
# Dex3-1 motor order on the real hands, as in Unitree's xr_teleoperate
# (Dex3_1_Left_JointIndex / Dex3_1_Right_JointIndex): the two hands differ.
HAND_JOINT_SUFFIXES = {
    "left": (
        "hand_thumb_0_joint", "hand_thumb_1_joint", "hand_thumb_2_joint",
        "hand_middle_0_joint", "hand_middle_1_joint",
        "hand_index_0_joint", "hand_index_1_joint",
    ),
    "right": (
        "hand_thumb_0_joint", "hand_thumb_1_joint", "hand_thumb_2_joint",
        "hand_index_0_joint", "hand_index_1_joint",
        "hand_middle_0_joint", "hand_middle_1_joint",
    ),
}


def arm_joints(side: str) -> list[str]:
    return [f"{side}_{s}" for s in ARM_JOINT_SUFFIXES]


def hand_joints(side: str) -> list[str]:
    return [f"{side}_{s}" for s in HAND_JOINT_SUFFIXES[side]]


# Hand postures used by the scripted expert, by joint. Found by trial in simulation; the left
# hand mirrors the right one (the z-axis joints change sign).
_RIGHT_HAND_OPEN = {"thumb_0": 0.0, "thumb_1": 0.6, "thumb_2": 0.0, "middle_0": 0.0, "middle_1": 0.0, "index_0": 0.0, "index_1": 0.0}
_RIGHT_HAND_CLOSED = {"thumb_0": 0.0, "thumb_1": 0.0, "thumb_2": -1.6, "middle_0": 1.3, "middle_1": 1.5, "index_0": 1.3, "index_1": 1.5}


def _hand_posture(right_posture: dict[str, float], side: str) -> tuple[float, ...]:
    values = []
    for suffix in HAND_JOINT_SUFFIXES[side]:
        key = suffix.removeprefix("hand_").removesuffix("_joint")
        q = right_posture[key]
        values.append(q if side == "right" or key == "thumb_0" else -q)
    return tuple(values)


HAND_OPEN = {side: _hand_posture(_RIGHT_HAND_OPEN, side) for side in SIDES}
HAND_CLOSED = {side: _hand_posture(_RIGHT_HAND_CLOSED, side) for side in SIDES}

# Joints that the policy does not command: held at a fixed target.
HELD_JOINTS = {
    "waist_heave_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "head_pitch_joint": 0.45,  # look down at the table
    "head_yaw_joint": 0.0,
}

# Mobile base: planar joints driven as a differential drive (forward speed, turn rate).
BASE_JOINTS = ("base_x_joint", "base_y_joint", "base_yaw_joint")
WHEEL_JOINTS = ("left_wheel_roll_joint", "right_wheel_roll_joint")
WHEEL_RADIUS = 0.082  # from the wheel mesh
WHEEL_HALF_TRACK = 0.246  # from the URDF wheel joints
# Speed limits.
BASE_MAX_SPEED = 1.5  # m/s, from the Unitree H2-D product page
BASE_MAX_TURN = 1.5  # rad/s, not published by Unitree: a choice of this prototype

# State and action vectors, 30-dim:
# [left arm (7), right arm (7), left hand (7), right hand (7), base forward speed, base turn rate].
# Arm and hand entries are joint positions in rad (hands in motor order, above); the base
# entries are velocities in the robot frame (m/s, rad/s): commanded in the action, measured
# in the state.
JOINT_NAMES = [*arm_joints("left"), *arm_joints("right"), *hand_joints("left"), *hand_joints("right")]
STATE_NAMES = [*JOINT_NAMES, "base_linear_velocity", "base_angular_velocity"]
ACTION_DIM = len(STATE_NAMES)
ARM_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}
HAND_SLICE = {"left": slice(14, 21), "right": slice(21, 28)}
JOINT_SLICE = slice(0, 28)
BASE_SLICE = slice(28, 30)

CAMERAS = ("head", "wrist_left", "wrist_right")
FPS = 30
TASK = "pick up the red can and place it on the green target"
NAV_TASK = "drive to the table and stop in front of it"
