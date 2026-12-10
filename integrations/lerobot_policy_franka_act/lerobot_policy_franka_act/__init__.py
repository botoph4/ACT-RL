"""LeRobot plugin: ACT policy with a bounded deviation from a frozen reference.

The ACT-RL Franka experiment post-trains the ACT decoder with chunk-level PPO
but evaluates the mean clamped to the frozen BC mean: ``ref + clip(raw - ref,
-max_deviation, max_deviation)``.  Standard ``lerobot-eval`` cannot express
that, so this plugin registers a policy type that can.

Install it for a CLI run with::

    uv run --project /path/to/lerobot-v0.7 --with ./integrations/lerobot_policy_franka_act ...

LeRobot's plugin discovery imports any installed distribution whose name
starts with ``lerobot_policy_``; ``pyproject.toml`` uses that name.
"""

from .configuration_franka_act import FrankaActConfig
from .modeling_franka_act import FrankaActPolicy
from .processor_franka_act import make_franka_act_pre_post_processors

__all__ = ["FrankaActConfig", "FrankaActPolicy", "make_franka_act_pre_post_processors"]
