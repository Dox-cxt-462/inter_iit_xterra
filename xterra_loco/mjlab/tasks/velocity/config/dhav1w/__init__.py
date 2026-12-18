"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: env in ``env_cfg.py``,
reward weights in ``rewards_cfg.py``, PPO + network in ``rl_cfg.py``. The
performance-gated forward speed curriculum ramps 0.8 -> 7.0 m/s. Pure rolling
tops out at 40 rad/s x 0.086 m = 3.44 m/s; past that the legs have to propel
the robot. Research-plan Stages 2-7 and the old-file mapping are documented in
``docs/config_migration.md``.
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import dhav1w_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_highspeed_env_cfg(),
    play_env_cfg=dhav1w_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
