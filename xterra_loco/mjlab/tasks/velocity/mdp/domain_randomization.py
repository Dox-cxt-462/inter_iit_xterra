"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration: every band applies in full from step 0.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from xterra_loco.mjlab.terrains.long_slope import DOWNHILL_START, RAMP_RUN_UP, SLOPE_DEGREES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ZERO_RANGE = (0.0, 0.0)


def reset_root_for_lateral_stairs(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] | None,
    column: int | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    include_reverse: bool = False,
) -> None:
    """Reset the stair lane facing sideways into the first riser.
    ``column=None`` (cl 67: no sideways-stairs lane) resets every env normally."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if column is None:
        if env_ids.numel():
            reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg)
        return
    on_stairs = env.scene.terrain.terrain_types[env_ids] == column
    ordinary = env_ids[~on_stairs]
    if ordinary.numel():
        reset_root_state_uniform(env, ordinary, pose_range, velocity_range, asset_cfg)
    if include_reverse:
        reverse = env_ids % 5 == 0
        selected = env_ids[on_stairs & reverse]
        if selected.numel():
            reset_root_state_uniform(env, selected, {"yaw": (math.pi, math.pi)}, {}, asset_cfg)
        on_stairs &= ~reverse
    for parity, yaw in enumerate((-math.pi / 2, math.pi / 2)):
        selected = env_ids[on_stairs & (env_ids % 2 == parity)]
        if selected.numel():
            reset_root_state_uniform(env, selected, {"yaw": (yaw, yaw)}, {}, asset_cfg)


def reset_root_for_long_slopes(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] | None,
    column: int,
    stairs_column: int | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    include_steep_maneuvers: bool = False,
    include_reverse_stairs: bool = False,
) -> None:
    """Reset ramp lanes at the toe or partway uphill for downhill braking."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    terrain = env.scene.terrain
    on_ramp = terrain.terrain_types[env_ids] == column
    reset_root_for_lateral_stairs(
        env, env_ids[~on_ramp], pose_range, velocity_range, stairs_column, asset_cfg,
        include_reverse=include_reverse_stairs,
    )
    modes = getattr(env, "_xt_long_slope_mode", None)
    if modes is None:
        modes = env._xt_long_slope_mode = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._xt_long_slope_speed = torch.zeros(env.num_envs, device=env.device)
    ids = env_ids[on_ramp]
    if ids.numel() == 0:
        return
    # Two straight +5 lanes, one nearby speed, +9.5, reverse uphill, turn and descent.
    mode = modes[ids] = torch.randint(10 if include_steep_maneuvers else 7,
                                     (ids.numel(),), device=env.device)
    sample = torch.rand(ids.numel(), device=env.device)
    env._xt_long_slope_speed[ids] = torch.where(mode == 7, 6.0 + 3.0 * sample, 4.5 + sample)
    levels = torch.randint(terrain.max_terrain_level, (ids.numel(),), device=env.device)
    if include_steep_maneuvers:
        # Reverse and yaw start on 20–25° rows, while sprints span all grades.
        levels = torch.where(mode >= 8, levels // 2 + terrain.max_terrain_level // 2, levels)
    terrain.terrain_levels[ids] = levels
    terrain.env_origins[ids] = terrain.terrain_origins[levels, column]
    grades = (levels * len(SLOPE_DEGREES) // terrain.max_terrain_level).clamp_max(
        len(SLOPE_DEGREES) - 1
    )

    def reset(selected, yaw, **offset):
        if selected.numel():
            pose = {"yaw": (yaw - 0.08, yaw + 0.08), **offset}
            reset_root_state_uniform(env, selected, pose, {}, asset_cfg)

    reset(ids[(mode != 4) & (mode != 6) & (mode < 8)], math.pi / 2)
    reset(ids[mode == 4], -math.pi / 2)
    spawn_height = env.scene[asset_cfg.name].cfg.init_state.pos[2]
    for grade, degrees in enumerate(SLOPE_DEGREES):
        angle = math.radians(degrees)
        # Offset along the plane normal so pitching the stance onto the ramp
        # preserves wheel clearance. Leave room for the small spawn yaw jitter.
        clearance = spawn_height * (1.0 / math.cos(angle) - 1.0) + 0.015
        height = DOWNHILL_START * math.tan(angle) + clearance
        y = DOWNHILL_START + RAMP_RUN_UP
        reset(ids[(mode == 6) & (grades == grade)], -math.pi / 2,
              y=(y, y), z=(height, height), pitch=(angle, angle))
        if include_steep_maneuvers:
            mid_ramp = 10.0
            y = mid_ramp + RAMP_RUN_UP
            height = mid_ramp * math.tan(angle) + clearance
            reset(ids[(mode >= 8) & (grades == grade)], math.pi / 2,
                  y=(y, y), z=(height, height), pitch=(-angle, -angle))


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def pseudo_inertia_with_zero_frac(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    t1_range: tuple[float, float] = (0.0, 0.0),
    t2_range: tuple[float, float] = (0.0, 0.0),
    t3_range: tuple[float, float] = (0.0, 0.0),
    zero_frac: float = 0.0,
    fixed_zero: bool = False,
    distribution: Distribution | str = "uniform",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """``pseudo_inertia``, with ``zero_frac`` of ``env_ids`` pinned at nominal inertia.

    A "zero payload" env gets alpha=0 and t1=t2=t3=0 -- the unperturbed trunk,
    not a small draw from the low end of the range -- since a payload is what
    shifts the COM in the first place. The remaining envs are randomized over
    ``alpha_range``/``t*_range`` exactly as
    :func:`mjlab.envs.mdp.dr.pseudo_inertia` would do alone.

    ``fixed_zero=False``: the split is a fresh random permutation each call — one
    draw per run under ``mode="startup"``, but the zero set CHURNS every firing
    under ``mode="interval"``/``"reset"``. ``fixed_zero=True``: the FIRST
    ``round(n * zero_frac)`` of ``env_ids`` are the zero set — deterministic and
    stable across re-fires (the interval event always passes the full fleet in
    the same order), so those envs train nominal-only for the whole run.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    if fixed_zero:
        zero_ids = env_ids[:n_zero]
        payload_ids = env_ids[n_zero:]
    else:
        perm = torch.randperm(n, device=env_ids.device)
        zero_ids = env_ids[perm[:n_zero]]
        payload_ids = env_ids[perm[n_zero:]]
    if zero_ids.numel() > 0:
        pseudo_inertia(
            env,
            zero_ids,
            alpha_range=_ZERO_RANGE,
            t1_range=_ZERO_RANGE,
            t2_range=_ZERO_RANGE,
            t3_range=_ZERO_RANGE,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )
    if payload_ids.numel() > 0:
        pseudo_inertia(
            env,
            payload_ids,
            alpha_range=alpha_range,
            t1_range=t1_range,
            t2_range=t2_range,
            t3_range=t3_range,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )


