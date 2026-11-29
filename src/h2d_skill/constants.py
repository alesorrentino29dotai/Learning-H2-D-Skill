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
# Dex3-1 joint order, as in the Unitree URDF.
HAND_JOINT_SUFFIXES = (
    "hand_thumb_0_joint",
    "hand_thumb_1_joint",
    "hand_thumb_2_joint",
    "hand_middle_0_joint",
    "hand_middle_1_joint",
    "hand_index_0_joint",
    "hand_index_1_joint",
)


def arm_joints(side: str) -> list[str]:
    return [f"{side}_{s}" for s in ARM_JOINT_SUFFIXES]


def hand_joints(side: str) -> list[str]:
    return [f"{side}_{s}" for s in HAND_JOINT_SUFFIXES]


# Hand postures used by the scripted expert, in the joint order above. Found by trial in
# simulation; the left hand mirrors the right one (the z-axis joints change sign).
_RIGHT_HAND_OPEN = (0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0)
_RIGHT_HAND_CLOSED = (0.0, 0.0, -1.6, 1.3, 1.5, 1.3, 1.5)
_MIRROR = (1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0)
HAND_OPEN = {"right": _RIGHT_HAND_OPEN, "left": tuple(m * q for m, q in zip(_MIRROR, _RIGHT_HAND_OPEN))}
HAND_CLOSED = {"right": _RIGHT_HAND_CLOSED, "left": tuple(m * q for m, q in zip(_MIRROR, _RIGHT_HAND_CLOSED))}

# Joints that the policy does not command in this first task: they are held at a fixed target.
HELD_JOINTS = {
    "waist_heave_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "head_pitch_joint": 0.45,  # look down at the table
    "head_yaw_joint": 0.0,
}

# State and action vectors, 28-dim, joint positions in rad:
# [left arm (7), right arm (7), left hand (7), right hand (7)].
STATE_NAMES = [*arm_joints("left"), *arm_joints("right"), *hand_joints("left"), *hand_joints("right")]
ACTION_DIM = len(STATE_NAMES)
ARM_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}
HAND_SLICE = {"left": slice(14, 21), "right": slice(21, 28)}

CAMERAS = ("head", "wrist_left", "wrist_right")
FPS = 30
TASK = "pick up the red can and place it on the green target"
