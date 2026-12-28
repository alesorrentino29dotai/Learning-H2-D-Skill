"""GR00T modality config of the H2-D rack task (gr00t_convert.py's dataset), registered as
NEW_EMBODIMENT: the three cameras, state = arm, gripper and touch, a 16-step action chunk with the
arm relative to the current joints and the gripper absolute (pi0.5's `delta` variant: the same split).

    python gr00t/experiment/launch_finetune.py --modality-config-path /work/isaac/gr00t_h2d_config.py ...
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

h2d_rack_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["exterior", "wrist", "rack"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arm", "gripper", "tactile"]),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=["arm", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(h2d_rack_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
