"""Reward functions for the DHAV-1W (wheeled) velocity task.

Every term the registered task uses lives here (weights in
``config/dhav1w/rewards_cfg.py``), plus one reserve term,
``feet_nominal_position``, that the research plan may enable later.

Sections:

1. Velocity & command tracking
2. World-frame progress
3. Attitude, height & support polygon
4. Actuator effort, smoothness & reserves
5. Wheel contact, failure & standstill posture
6. Leg clearance & high-speed bounding (above the wheel ceiling)
7. Straight-line goal point & the 2-3 m/s speed seam

mjlab accessor names: ``root_link_lin_vel_b`` / ``root_link_ang_vel_b`` for
body-frame twist, ``qfrc_actuator`` for applied joint torque, contact-sensor
``force_history`` as ``[B, N, H, 3]`` (index 0 = newest).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import quad_brake_clip

try:  # ground-normal helper (used by mjlab's own `upright` reward)
    from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
except Exception:  # pragma: no cover
    terrain_normal_from_sensors = None  # type: ignore

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ===========================================================================
# 1. Velocity & command tracking
# ===========================================================================


def _band_std_k_lin(env, cmd_xy: torch.Tensor, k_default: float):
    """Band-adaptive std coefficient for the 2-D linear kernel.

    ``mdp.curriculums.speed_levels`` publishes a per-axis coefficient
    ``k_a = kappa * rel_err_a``. The linear kernel scores ``||cmd_xy - v_xy||``
    and is NOT separable into x and y, so it takes ONE std, blended per env by
    that env's own command composition (a forward command judged by the x band's
    difficulty, a lateral one by the y band's). The blend is continuous in
    ``cmd``: a piecewise-constant std would hand near-identical commands
    different rewards for identical tracking quality.

    Falls back to the static ``k_default`` when no speed curriculum is running
    or before its first call.
    """
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        return k_default
    ax, ay = cmd_xy[:, 0].abs(), cmd_xy[:, 1].abs()
    kx = _axis_band_k(env, "x", ax)
    ky = _axis_band_k(env, "y", ay)
    return (ax * kx + ay * ky) / (ax + ay + 1e-6)


def _axis_band_k(env, axis: str, mag: torch.Tensor):
    """Blend an axis's LOW- and HIGH-band std coefficients by command magnitude.

    Each band learns its own coefficient from its own tracking error; this
    interpolates linearly between the two band centres so std stays CONTINUOUS
    in ``||cmd||`` (a hard switch would reward identical tracking differently
    for two near-identical commands).
    """
    k_lo = float(getattr(env, f"_xt_speed_stdk_lo_{axis}", 0.4))
    k_hi = float(getattr(env, f"_xt_speed_stdk_{axis}", 0.4))
    c_lo = float(getattr(env, f"_xt_speed_c_lo_{axis}", 0.35))
    c_hi = float(getattr(env, f"_xt_speed_c_hi_{axis}", 1.0))
    u = ((mag - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return (1.0 - u) * k_lo + u * k_hi


def _percmd_err2(
    env: "ManagerBasedRlEnv",
    cmd: torch.Tensor,
    v: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
) -> torch.Tensor:
    """Normalised squared 2-D tracking error for the per-command-std kernels.

    One std from ``||cmd_xy||`` applied to the 2-D error, ``||e||^2 / std^2``,
    with ``std = clip(k*|cmd|, std_min, std_max)``. A too-small ``std_max``
    makes the gradient VANISH at high command.
    """
    k_eff = _band_std_k_lin(env, cmd, k)
    std = torch.clamp(k_eff * torch.norm(cmd, dim=1), std_min, std_max)
    return torch.sum(torch.square(cmd - v), dim=1) / (std * std)


def _fast_std_floor(
    env: "ManagerBasedRlEnv",
    command_name: str,
    std_min: float,
    fast_std_gain: float,
    fast_start: float,
) -> torch.Tensor | None:
    """Lower bound on a cross-axis kernel's std that grows with the forward
    command above ``fast_start``: ``std_min + gain * (|c_x| - fast_start)+``.

    The lateral and yaw kernels judge the INSTANTANEOUS body velocity against
    a zero command with ``std_min`` (0.1 m/s, 0.1 rad/s). A leg gait at 3-4 Hz
    wobbles the body by more than that on every stride, so at a 7 m/s command
    the two kernels paid 0.48 and 0.77 of 1.0 (measured, changelog 17): a tax
    of 0.75 per second on having a gait at all, larger than any explicit
    penalty, and it grows with how hard the legs work. Drift is still priced
    by ``straight_line_goal``, ``off_direction`` and the linear kernels, which
    do not saturate. ``None`` (gain 0) keeps the kernel unchanged; so does any
    command at or below ``fast_start``.
    """
    if fast_std_gain <= 0.0:
        return None
    cx = env.command_manager.get_command(command_name)[:, 0].abs()
    return std_min + fast_std_gain * (cx - fast_start).clamp(min=0.0)


def _percmd_axis_err2(
    env: "ManagerBasedRlEnv",
    axis: str,
    cmd_a: torch.Tensor,
    v_a: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
    std_floor: torch.Tensor | None = None,
) -> torch.Tensor:
    """``((cmd_a − v_a) / std_a)²`` with ``std_a = clip(k_a·|cmd_a|, min, max)``.

    Single-axis counterpart of :func:`_percmd_err2`: each split kernel takes its
    std from its OWN command component and its OWN band coefficient, with no
    blending across axes. ``k`` is the fallback used when no speed curriculum is
    running. ``std_floor`` (per env) is applied last, see
    :func:`_fast_std_floor`.
    """
    mag = cmd_a.abs()
    if getattr(env, f"_xt_speed_stdk_{axis}", None) is None:
        k_eff = torch.full_like(mag, float(k))
    else:
        k_eff = _axis_band_k(env, axis, mag)
    std = torch.clamp(k_eff * mag, std_min, std_max)
    if std_floor is not None:
        std = torch.maximum(std, std_floor)
    return torch.square((cmd_a - v_a) / std)


def track_lin_vel_x_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_x_exp` (forward axis).

    ``exp(−(cmd_x − v_x_b)² / std_x²)`` with ``std_x = clip(k|cmd_x|, min, max)``.

    Required when a :func:`~..curriculums.speed_levels` curriculum ramps the x
    cap: a fixed-``std`` kernel is FLAT once the error exceeds ``std``, so a 0.25
    std that is correct at cap 1 m/s underflows to exactly zero gradient at cap
    5. ``k`` is replaced per env by the x band's adaptive coefficient once the
    curriculum publishes one.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(
        -_percmd_axis_err2(
            env, "x", cmd_x, asset.data.root_link_lin_vel_b[:, 0],
            k, std_min, std_max,
        )
    )


def track_lin_vel_y_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.0,
    fast_std_gain: float = 0.0,
    fast_start: float = 3.3,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_y_exp` (lateral axis).

    Same construction as :func:`track_lin_vel_x_percmd_exp` on the y axis, with
    its own band coefficient (``_xt_speed_stdk_y``). ``std_max`` defaults TIGHTER
    than the x kernel's: the lateral envelope is much narrower, and a y std
    allowed to grow to 1.5 makes lateral drift during a fast straight run
    essentially free.

    ``fast_std_gain`` [m/s per m/s] widens the std with the forward command
    above ``fast_start`` (:func:`_fast_std_floor`); 0 = off.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    return torch.exp(
        -_percmd_axis_err2(
            env, "y", cmd_y, asset.data.root_link_lin_vel_b[:, 1],
            k, std_min, std_max,
            _fast_std_floor(env, command_name, std_min, fast_std_gain, fast_start),
        )
    )


def _new_command_leg(
    env: "ManagerBasedRlEnv", command_name: str, key: str, cmd: torch.Tensor
) -> torch.Tensor:
    """Per env: did a NEW command leg start since this caller last looked?

    Reads the command term's ``leg_id`` counter (:class:`XTerraVelocityCommand`
    bumps it on every resample, reset included, and on a gear-shift step), so
    Adaptive Command Scheduling's per-step rewrite of the delivered command is
    NOT a new leg. Before changelog 22 the callers tested ``cmd != prev_cmd``
    on the float command, which under ACS is true on almost every step: it
    zeroed ``directional_progress`` (5.69/s -> 0 at a 9 m/s target, measured on
    param6) and with it ``off_direction``. Falls back to that comparison for a
    command term without ``leg_id``. ``key`` names the caller's private state
    on ``env``; the first call reports no change.
    """
    term = env.command_manager.get_term(command_name)
    leg = getattr(term, "leg_id", None)
    cur = cmd.detach().clone() if leg is None else leg.clone()
    prev = getattr(env, key, None)
    setattr(env, key, cur)
    if prev is None or prev.shape != cur.shape:
        return torch.zeros(cur.shape[0], dtype=torch.bool, device=cur.device)
    diff = prev != cur
    return diff if diff.dim() == 1 else torch.any(diff, dim=1)


def track_avg_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    window_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of the averaged-velocity tracking term.

    Scores a 1 s EMA of base xy velocity (state on ``env._xt_avgvel_{ema,cmd}``)
    against the command, with std coupled per env to ``||cmd_xy||`` as in
    :func:`_percmd_err2`.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    new_leg = _new_command_leg(env, command_name, "_xt_avgvel_leg", cmd)
    if ema is None or ema.shape != v.shape:
        ema = v.clone()
    else:
        new_leg = new_leg | (env.episode_length_buf <= 1)
        smoothed = (1.0 - alpha) * ema + alpha * v
        ema = torch.where(new_leg.unsqueeze(1), v, smoothed)
    env._xt_avgvel_ema = ema.detach()
    return torch.exp(-_percmd_err2(env, cmd, ema, k, std_min, std_max))


def track_ang_vel_z_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 2.0,
    fast_std_gain: float = 0.0,
    fast_start: float = 3.3,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z)^2 / std_i^2), std_i = clip(k|cmd_yaw|, min, max).

    Yaw is in rad/s, so it runs its OWN per-command std on the yaw command
    (feeding a linear m/s std into the angular kernel is a units bug), with its
    own band-adaptive coefficient ``_xt_speed_stdk_yaw``.

    ``fast_std_gain`` [rad/s per m/s] widens the std with the forward command
    above ``fast_start`` (:func:`_fast_std_floor`); 0 = off.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err2 = torch.square(cmd_yaw - asset.data.root_link_ang_vel_b[:, 2])
    k_eff = (
        k
        if getattr(env, "_xt_speed_stdk_yaw", None) is None
        else _axis_band_k(env, "yaw", cmd_yaw.abs())
    )
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    floor = _fast_std_floor(env, command_name, std_min, fast_std_gain, fast_start)
    if floor is not None:
        std = torch.maximum(std, floor)
    return torch.exp(-err2 / (std * std))


def track_lin_vel_x_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_x − v_x_b| / scale, 0, 1)``. Forward (base-x) axis only.

    Linear-kernel alternative to :func:`track_lin_vel_x_exp` for when the exp
    kernel's vanishing tail is the problem (at std 0.25 an error of 3 m/s
    underflows fp32 to EXACTLY zero, so a command far outside the policy's
    current ability teaches nothing). Constant gradient ``1/scale`` everywhere
    inside its support, so a 4 m/s error pulls exactly as hard as a 0.4 m/s one.
    Output is ``[0, 1]``, matching the exp kernel's range — weights transfer.

    ``scale`` sets the support, not the sharpness: pick it >= the widest
    commanded ``|v_x|`` (e.g. 5.0 for a ``lin_vel_x`` envelope of (−2, 5)) for
    gradient across the WHOLE envelope with no dead zone. The tradeoff is no
    extra pull toward precision as the error shrinks, so this tracks a command
    band uniformly; pair it with a tight exp term to get both.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_lin_vel_y_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_y − v_y_b| / scale, 0, 1)``. Lateral (base-y) axis only.

    Lateral counterpart of :func:`track_lin_vel_x_lin` — see it for the full
    rationale.

    ``scale`` must be sized to the LATERAL envelope, typically a third of the
    forward one. Reusing x's scale makes the term nearly flat over the entire y
    range (at scale 5.0 the worst reachable y error costs a fraction of the
    reward and lateral drift becomes almost free) — the same defect an over-wide
    ``std_max`` produces in the exp kernels.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)



def track_ang_vel_z_lin(
    env: ManagerBasedRlEnv,
    command_name: str,
    scale: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 - |cmd_wz - w_z| / scale, 0, 1)``: linear yaw kernel.

    The yaw counterpart of :func:`track_lin_vel_x_lin`. The exp yaw kernel at
    ``std_max`` 0.25 pays ``exp(-16) ~ 1e-7`` to a robot that ignores a
    1 rad/s yaw command, so a policy that never turns gets no gradient towards
    turning. Measured on run 22-11-53 (iter 1600): a 1.0 rad/s spin command
    gave 0.00 rad/s, wheels at 0.01 rad/s. This term pulls with a constant
    ``1/scale`` across the whole yaw range.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = torch.abs(cmd - asset.data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


# ===========================================================================
# 2. World-frame progress
# ===========================================================================


def _cmd_norm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    return torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])


def _dirw_from(psi: torch.Tensor, cmd_xy: torch.Tensor) -> torch.Tensor:
    """World-frame unit vector of ``cmd_xy`` expressed at heading ``psi``."""
    c, s = torch.cos(psi), torch.sin(psi)
    d = torch.stack(
        [c * cmd_xy[:, 0] - s * cmd_xy[:, 1],
         s * cmd_xy[:, 0] + c * cmd_xy[:, 1]],
        dim=1,
    )
    return d / torch.norm(d, dim=1, keepdim=True).clamp(min=1e-6)


def directional_progress(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    max_progress_rate: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    cmd_cap: float | None = None,
) -> torch.Tensor:
    """Dense reward for NEW base displacement along the commanded direction.

    ``cmd_cap`` (cl 65b): if set, the paid rate is also capped at
    ``cmd_cap * |c_xy|``, so running faster than the command earns nothing
    extra. Without it the rate is capped only by the curriculum's speed cap
    (7.9 m/s): under the param7 command-rate limiter every episode starts at a
    low observed command that ramps toward a mostly fast target, and the policy
    learned to outrun any small command (+1 -> 2.5 m/s, -1 -> 0, sideways ->
    forward drift; measured on local D, iterations 150-1200).

    HIGH-WATER-MARK form: a ``clamp(rate, min=0)`` pays full rate on every
    approach while retreat is free, so oscillating against an obstacle re-earns
    the same metre of ground indefinitely (measured: progress farmed at 0.30/s
    while the stall carrots idled, and the robot pushed back and retried instead
    of stepping over). A per-leg cumulative projection is tracked with its
    maximum, and only increments BEYOND that maximum pay. True climbers earn
    identical totals; an oscillator earns nothing until it passes its old
    frontier; backing off to re-angle stays free rather than penalized.

    ANCHORED TO THE COMMANDED HEADING, not to a frozen one. Freezing
    ``R(heading_at_leg_start)`` for a whole leg diverges from
    ``XTerraVelocityCommand``, which integrates the INSTANTANEOUS yaw
    (``expected_net_dx += (cos(yaw_t)*vx - sin(yaw_t)*vy)*dt``): legs last 10 s
    and a commanded yaw of up to 1.0 rad/s rotates the robot several radians
    within one. Measured mismatch between the frozen anchor and where the command
    actually pointed: p50 60.9 deg, p90 142.8, with 32.0% of moving samples beyond
    90 deg -- the anchor pointed BEHIND the command a third of the time. Harmless
    while progress merely clamped at zero, but ``off_direction_penalty`` is
    signed, so it charged the robot for obeying its own yaw command.

    The anchor instead evolves by the COMMANDED yaw rate from the leg's starting
    heading. Actual yaw is never read after the leg anchor, so an UNCOMMANDED
    turn-around cannot re-aim the reward.

    WORLD-ANCHORED per command leg: projecting onto the commanded direction in
    the CURRENT body frame lets yaw re-orientation re-aim the reward, and the
    policy learned to TURN AROUND at stair faces and harvest full progress income
    walking away across flat ground (a one-off ~1 reward turn cost bought a
    permanent ~+0.8/s flat subsidy). The commanded direction is frozen in the
    WORLD frame when the leg starts (``dir_w = R(heading_at_sample) @ cmd_xy``,
    the ``expected_net`` construction of :class:`XTerraVelocityCommand`) and the
    cum/high-water ledger resets per leg, so motion away from where the command
    pointed is negative cumulative progress. A resample (the command term's
    ``leg_id``, see :func:`_new_command_leg`; resets resample too) starts a
    fresh leg, so reversed legs still
    accumulate fresh ground in their own direction. The leg-boundary step's delta
    (respawn teleport / mixed-command motion) is dropped rather than attributed.
    """
    asset: Entity = env.scene[asset_cfg.name]
    root_xy = asset.data.root_link_pos_w[:, :2]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    prev = getattr(env, "_xt_dirprog_prev", None)
    if prev is None or prev.shape[0] != root_xy.shape[0]:
        env._xt_dirprog_prev = root_xy.clone()
        env._xt_dirprog_cum = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_hwm = torch.zeros(env.num_envs, device=env.device)
        _new_command_leg(env, command_name, "_xt_dirprog_leg", cmd_xy)  # seed
        # Anchor NOW: the seeded leg matches next step's, so the leg-change
        # branch won't fire — a zero anchor here would never be replaced
        # and the term would silently pay 0 forever.
        env._xt_dirprog_psides = asset.data.heading_w.clone()
        env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
        return torch.zeros(env.num_envs, device=env.device)
    delta_w = root_xy - prev
    env._xt_dirprog_prev = root_xy.clone()

    new_leg = (
        _new_command_leg(env, command_name, "_xt_dirprog_leg", cmd_xy)
        | (env.episode_length_buf <= 1)
    )
    if torch.any(new_leg):
        keep = ~new_leg
        # A new leg re-anchors the COMMANDED heading to the actual one; from
        # there it evolves by the commanded yaw rate alone.
        env._xt_dirprog_psides = torch.where(
            keep, env._xt_dirprog_psides, asset.data.heading_w
        )
        env._xt_dirprog_cum = env._xt_dirprog_cum * keep.float()
        env._xt_dirprog_hwm = env._xt_dirprog_hwm * keep.float()

    # Direction is rebuilt EVERY step from the commanded heading, not held
    # frozen for the whole 10 s leg (see the note above the function).
    env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
    proj = torch.sum(delta_w * env._xt_dirprog_dirw, dim=1)
    proj = torch.where(new_leg, torch.zeros_like(proj), proj)
    env._xt_dirprog_cum = env._xt_dirprog_cum + proj
    new_ground = torch.clamp(env._xt_dirprog_cum - env._xt_dirprog_hwm, min=0.0)
    env._xt_dirprog_hwm = torch.maximum(env._xt_dirprog_hwm, env._xt_dirprog_cum)

    # Integrate the COMMANDED yaw rate for the next step. Actual yaw is never
    # used after the leg anchor, which is what keeps the turn-around exploit shut.
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    env._xt_dirprog_psides = env._xt_dirprog_psides + wz_cmd * env.step_dt

    rate = torch.clamp(new_ground / env.step_dt, min=0.0, max=max_progress_rate)
    if cmd_cap is not None:
        rate = torch.minimum(rate, float(cmd_cap) * cmd_norm)
    moving = (cmd_norm > command_threshold).float()
    return rate * moving


def off_direction_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    lateral_scale: float = 0.5,
    dead_zone: float = 0.1,
    max_rate: float = 1.5,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalise world-frame motion that is NOT along the commanded direction.

    ``directional_progress`` clamps at zero, so retreating is merely unrewarded,
    never punished -- deliberate, to leave backing-off-to-re-angle free. Measured
    consequence: runs sit at 0.91-0.97 body-frame tracking while travelling -2.0
    to -2.6 m in WORLD frame, i.e. turning around and walking away is free.

    HORIZONTAL only: ``d_hat`` comes from ``cmd_xy``, so vertical velocity never
    enters and descending a staircase is never mistaken for going the wrong way.

    The dead zone preserves the re-angling allowance. Reuses
    ``directional_progress``'s world anchor, so both terms agree on which way
    "forward" is; returns 0 before that anchor exists.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dirw = getattr(env, "_xt_dirprog_dirw", None)
    if dirw is None:
        return torch.zeros(env.num_envs, device=env.device)

    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    along = torch.sum(v_xy * dirw, dim=1)
    perp = torch.norm(v_xy - along.unsqueeze(1) * dirw, dim=1)

    back = torch.clamp(-along - dead_zone, min=0.0)
    side = torch.clamp(perp - dead_zone, min=0.0)
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    )
    pen = torch.clamp(back + lateral_scale * side, max=max_rate)
    return pen * (cmd_norm > command_threshold).float()


# ===========================================================================
# 3. Attitude, height & support polygon
# ===========================================================================


def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_vel: float | None = None,
) -> torch.Tensor:
    """v_z^2, optionally with |v_z| clamped first.

    Unclamped this is a squared velocity with no ceiling: measured mean -0.041
    but WORST -3.678 (89x the mean), with Loss/value spiking to 20.7.
    ``max_vel`` bounds the term at ``max_vel^2`` while leaving the gradient
    untouched below the cap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v = asset.data.root_link_lin_vel_b[:, 2]
    if max_vel is not None:
        v = torch.clamp(v, -max_vel, max_vel)
    return torch.square(v)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_rate: float | None = None,
) -> torch.Tensor:
    """sum(w_xy^2), optionally with each component clamped.

    After capping action_rate / smoothness / lin_vel_z / soft_landing this was
    the largest remaining UNBOUNDED penalty: worst -3.004 against a -0.042 mean
    (71x).
    """
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.root_link_ang_vel_b[:, :2]
    if max_rate is not None:
        w = torch.clamp(w, -max_rate, max_rate)
    return torch.sum(torch.square(w), dim=1)


def _ground_normal(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor | None:
    if terrain_normal_from_sensors is None:
        return None
    try:
        return terrain_normal_from_sensors(env, sensor_names)
    except Exception:
        return None


def orientation_command_terrain_relative(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
    speed_pitch_allow: float = 0.0,
    speed_start: float = 2.0,
    speed_full: float = 3.0,
    terrain_column: int | None = None,
    terrain_weight: float = 1.0,
) -> torch.Tensor:
    """Pose-attitude penalty with the commanded pitch/roll interpreted as an
    offset from the LOCAL TERRAIN PLANE instead of from gravity.

    ``speed_pitch_allow`` [rad] (research plan Stage 7): a one-sided NOSE-DOWN
    dead band that opens with forward speed. With
    ``s = clamp((|c_x| - speed_start) / (speed_full - speed_start), 0, 1)``,
    nose-down error up to ``sin(speed_pitch_allow) * s`` is free, so a fast,
    payload-laden robot may lean into its acceleration instead of fighting the
    pitching moment. Nose-up is never relaxed. Needs ``twist_command_name``;
    0.0 (default) reproduces the previous shape exactly.

    Mechanism: substitute the (tilt-clamped) local ground normal for gravity --
    ``g_rel_b = R_base^T · (−n̂)`` -- and evaluate the ordinary
    :func:`orientation_command` target formula on it. With the trunk parallel to
    the terrain plane ``g_rel_b = (0,0,−1)`` regardless of yaw, so a
    level-commanded robot is rewarded for slope-parallel posture; on flat ground
    ``n̂ = ẑ`` and the term reduces EXACTLY to :func:`orientation_command`. The
    normal's tilt is clamped to ``max_slope_deg`` so a stair riser or scan
    discontinuity cannot demand a near-vertical trunk.

    Notes:

    * The COMMAND term still samples and observes raw offsets -- composing the
      slope into the command would leak privileged terrain into the blind actor's
      obs. Only this (privileged, train-time) reward reads the terrain.
    * ``sensor_names=()`` (or a missing/failed normal) falls back to projected
      gravity, identical to the plain term. The registered task uses ``()``.
    * The command term's ``error_orientation`` metric stays gravity-referenced
      (monitoring only; approximate on steep tiles).
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        g_rel = asset.data.projected_gravity_b
    else:
        # Clamp the normal's tilt to max_slope_deg: limit the horizontal gradient.
        tan_max = math.tan(math.radians(max_slope_deg))
        nz = normal[:, 2].clamp(min=1e-3)
        grad = normal[:, :2] / nz.unsqueeze(1)
        gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
        grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
        clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
        clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
        g_rel = quat_apply_inverse(asset.data.root_link_quat_w, -clamped)
        if terrain_column is not None:
            on_ramp = env.scene.terrain.terrain_types == terrain_column
            g_rel = torch.where(on_ramp[:, None], g_rel, asset.data.projected_gravity_b)

    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    err_x = g_rel[:, 0] - g_target_x
    if speed_pitch_allow > 0.0 and twist_command_name is not None:
        band = math.sin(speed_pitch_allow) * _speed_ramp(
            env, twist_command_name, speed_start, speed_full
        )
        # err_x > 0 is nose-down past the target: free up to `band`.
        err_x = torch.where(err_x > 0.0, (err_x - band).clamp(min=0.0), err_x)
    cost = (torch.square(err_x) + torch.square(g_rel[:, 1] - g_target_y)) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )
    if terrain_column is not None and terrain_weight != 1.0:
        on_terrain = env.scene.terrain.terrain_types == terrain_column
        cost = cost * torch.where(on_terrain, terrain_weight, 1.0)
    return cost


def long_slope_progress(
    env: ManagerBasedRlEnv,
    terrain_column: int,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep moving along the ramp on straight runs, including reverse uphill."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("twist")
    mode = env._xt_long_slope_mode
    direction = torch.where((mode == 6) | (mode == 9), -1.0, 1.0)
    target_vx = command[:, 0]
    on_ramp = env.scene.terrain.terrain_types == terrain_column
    straight = on_ramp & (target_vx.abs() > 0.5) & (command[:, 2].abs() < 0.05)
    progress = (direction * asset.data.root_link_lin_vel_w[:, 1] / target_vx.abs().clamp_min(1.0))
    heading = direction * target_vx.sign() * asset.data.heading_w.sin()
    return progress.clamp(-1.0, 1.0) * (0.5 + 0.5 * heading.clamp(0.0, 1.0)) * straight


def _intent_cx(env, twist_command_name):
    """|forward command| the env is ASKED for (changelog 23).

    Plain envs: the delivered command. ACS envs: ``max(|delivered|, |target|)``.
    ACS holds the delivered command within ``acs_delta_v`` of the current
    speed, so during a sprint from standstill to a 9 m/s target it sits at
    1, 2, 3 ... m/s and every fast-command ramp keyed on it stayed below
    ``fast_full`` (3.8 m/s) for the whole acceleration: the leg reserve /
    stroke penalties stayed ON exactly while the gait had to be built up.
    Keying on the target restores what non-ACS training (param6) saw.
    """
    cx = env.command_manager.get_command(twist_command_name)[:, 0].abs()
    term = env.command_manager.get_term(twist_command_name)
    target = getattr(term, "acs_target_x", None)
    is_acs = getattr(term, "is_acs_env", None)
    if target is None or is_acs is None:
        return cx
    return torch.where(is_acs, torch.maximum(cx, target.abs()), cx)


def _speed_ramp(env, twist_command_name, start, full):
    """``clamp((|c_x| - start) / (full - start), 0, 1)``: 0 below ``start``
    m/s forward command, 1 from ``full`` up. ``|c_x|`` is the intended command
    (:func:`_intent_cx`: the ACS target, not the throttled delivered one)."""
    cx = _intent_cx(env, twist_command_name)
    return ((cx - start) / max(full - start, 1e-6)).clamp(0.0, 1.0)


def _stand_scale(env, twist_command_name, threshold, scale):
    """Multiplier that raises a posture penalty when the robot is commanded to
    STAND. 1.0 while moving, ``scale`` at standstill.

    Posture terms are deliberately weak on stairs (climbing needs vertical
    excursion and body pitch), but that only holds WHILE MOVING: at zero command
    there is nothing to climb and the weak weight reopens the crouch a stronger
    weight was derived to close. Measured at zero command on flat: the robot
    stands at 0.283 m against a 0.3987 m nominal with mean |q - q_default| =
    0.307 rad, while base_height charges only -0.014 against
    joint_pos_penalty's -0.376.
    """
    if scale == 1.0 or twist_command_name is None:
        return 1.0
    cmd = torch.norm(env.command_manager.get_command(twist_command_name), dim=1)
    return torch.where(
        cmd <= threshold,
        torch.full_like(cmd, float(scale)),
        torch.ones_like(cmd),
    )


def _base_clearance(env: ManagerBasedRlEnv, sensor_name: str, asset: Entity) -> torch.Tensor:
    """Base height above the LOCAL terrain, from a downward scan under the base.

    Accepts either a ``TerrainHeightSensor`` (``data.heights``, already
    ``frame_z - hit_z``) or a plain ``RayCastSensor`` such as ``terrain_scan``
    (``data.hit_pos_w``; misses have ``distances < 0``). For the raycast case the
    ground level is the MEDIAN hit z, so a scan straddling a drop-platform edge
    reads the side the base is mostly over instead of averaging the cliff in.
    Envs with no hit at all fall back to absolute world z (exact on flat).

    Absolute world z is wrong on the training grid: pedestals, pits and pyramid
    tiles put the base metres away from ``nominal`` while it stands perfectly,
    and the squared error made standing still on those tiles cost ~-15/s.
    """
    root_z = asset.data.root_link_pos_w[:, 2]
    data = env.scene[sensor_name].data
    if hasattr(data, "heights"):
        return data.heights.reshape(root_z.shape[0], -1).mean(dim=1)
    hit_z = data.hit_pos_w[..., 2]
    hit = data.distances >= 0
    ground = torch.where(hit, hit_z, torch.full_like(hit_z, float("nan"))).nanmedian(dim=1).values
    return torch.where(torch.isnan(ground), root_z, root_z - ground)


def base_height_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
    max_error: float | None = None,
    speed_crouch_dh: float = 0.0,
    speed_start: float = 2.0,
    speed_full: float = 3.0,
) -> torch.Tensor:
    """Penalize height error against the COMMANDED base height, upright-gated.

    ``speed_crouch_dh`` [m] (research plan Stage 7): lowers the target by up to
    this much as the forward command rises from ``speed_start`` to
    ``speed_full`` (linear ramp), so a top-loaded robot rides lower -- a smaller
    pitching moment under acceleration and a wider effective support margin.
    Applied ONLY where the height command is the nominal 0 deviation (the
    deploy case), so explicit height commands keep their exact targets, and
    never at standstill (``|c_x| < speed_start``), where the calibrated stance
    must hold. Needs ``twist_command_name``; 0.0 (default) disables it.

    The per-env target is ``command[:, 0]`` of a ``UniformBasePoseCommand``.
    Terrain-relative clearance comes from a ``TerrainHeightSensor`` framed on the
    base (``frame_z − hit_z``, mean over rays); ``height_sensor_name=None`` uses
    absolute world z, exact on flat ground.

    ``max_error`` clamps |height - target| before squaring, bounding the term at
    ``max_error^2``. Unclamped this is an unbounded square and was the
    second-worst tail in the set: mean -0.0245 against a -6.3765 worst single
    step, a 260x ratio. A -6.38 step implies a 1.13 m height error -- the base in
    a pit or inverted, not a tracking error the policy can act on. Below the cap
    the gradient is untouched, the same shape as ``lin_vel_z_l2(max_vel=...)``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # The base-pose command is a DEVIATION from the nominal height: target =
    # nominal + command, with the nominal on the command term's cfg
    # (default_height). A 0-centered deviation command is robot-agnostic and
    # deploy-intuitive.
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    dh_cmd = env.command_manager.get_command(command_name)[:, 0]
    target_height = nominal + dh_cmd
    if speed_crouch_dh != 0.0 and twist_command_name is not None:
        ramp = _speed_ramp(env, twist_command_name, speed_start, speed_full)
        nominal_cmd = (dh_cmd.abs() < 1e-3).float()
        target_height = target_height - speed_crouch_dh * ramp * nominal_cmd
    if height_sensor_name is not None:
        height = _base_clearance(env, height_sensor_name, asset)
    else:
        height = asset.data.root_link_pos_w[:, 2]
    err = height - target_height
    if max_error is not None:
        err = torch.clamp(err, -max_error, max_error)
    reward = torch.square(err) * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return reward * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


_SUPPORT_BIG = 1.0e6


def support_polygon_margin(
    points_xy: torch.Tensor,
    active: torch.Tensor,
    query_xy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Signed distance from ``query_xy`` to the convex hull of the active points.

    Returns ``[B]``: **positive** = the query lies OUTSIDE the hull by that many
    metres, **negative** = it lies inside with that much clearance to the nearest
    hull edge, ``0`` = exactly on the boundary. EXACT, to float precision.

    NO CONVEX HULL IS BUILT, and none needs to be: an ordered hull would require
    a sort whose ORDER depends on which wheels happen to be in contact, i.e.
    data-dependent control flow on GPU, for a 4-point polygon. Instead both
    branches are taken over ALL index pairs and selected at the end, which is
    branch-free and batches over envs.

    * **Sign and inside clearance.** For each ordered pair ``(i, j)`` of active
      points, the directed line ``i -> j`` with right-normal ``n`` is a SUPPORTING
      line of the hull exactly when ``n.(p_k - p_i) <= 0`` for every active ``k``
      (the gift-wrapping condition), and then ``n`` is an outward normal. The
      signed distance to that supporting half-plane is ``s = n.(q - p_i)``, and
      ``max s`` over supporting pairs is the exact signed distance whenever it is
      ``<= 0`` -- for an interior point of a convex polygon the nearest boundary
      point is the perpendicular foot on some edge line.

    * **Outside distance.** Once ``max s > 0`` the half-plane maximum only bounds
      the distance from below (a query past a CORNER is nearer the vertex than
      either adjacent edge line). There the exact answer is ``min`` of the
      point-to-SEGMENT distance over all index pairs, including ``i == j``. Every
      hull edge is one of those pairs, and every other pair is a chord lying
      INSIDE the hull that can only score further away, so the min over all pairs
      equals the min over hull edges exactly.

    It degrades correctly as contacts drop out, with no special case in the code:
    two active points give the true point-to-segment distance, one gives the
    point-to-point distance. Both are physically right -- a robot on two wheels is
    stable only if the COM projects onto the line between them.

    Everything is recentred on ``query_xy`` before the geometry, which matters in
    float32: contact points arrive in WORLD coordinates that can be tens of
    metres from the origin, where these differences would otherwise lose most of
    their significant digits.

    Args:
      points_xy: ``[B, N, 2]`` candidate contact points, ground plane.
      active: ``[B, N]`` bool, which points are actually load-bearing.
      query_xy: ``[B, 2]`` the point to test.
      eps: degeneracy floor [m] -- edges shorter than this are skipped, and the
        supporting-line test admits points up to this far on the wrong side.

    With NO active points there is no geometry at all and the return is the
    ``_SUPPORT_BIG`` sentinel; callers are expected to gate that case off.
    """
    p = points_xy - query_xy.unsqueeze(1)  # [B, N, 2], query at the origin
    pair_ok = active.unsqueeze(2) & active.unsqueeze(1)  # [B, N, N]

    p_i = p.unsqueeze(2)  # [B, N, 1, 2]
    edge = p.unsqueeze(1) - p_i  # [B, N, N, 2]  p_j - p_i
    edge_len = torch.norm(edge, dim=-1)  # [B, N, N]

    # --- sign / inside clearance: supporting half-planes ---------------------
    normal = torch.stack([edge[..., 1], -edge[..., 0]], dim=-1) / edge_len.clamp(
        min=eps
    ).unsqueeze(-1)
    # side[b, i, j, k] = n_ij . (p_k - p_i)
    side = (normal.unsqueeze(3) * (p[:, None, None] - p_i.unsqueeze(3))).sum(dim=-1)
    supports = (side <= eps) | ~active[:, None, None, :]
    supporting = supports.all(dim=-1) & pair_ok & (edge_len > eps)  # [B, N, N]
    # q sits at the origin after recentring, so n.(q - p_i) = -n.p_i.
    signed = -(normal * p_i).sum(dim=-1)  # [B, N, N]
    signed = torch.where(supporting, signed, signed.new_full((), -_SUPPORT_BIG))
    inside_margin = signed.flatten(1).max(dim=1).values  # [B]

    # --- outside distance: nearest point on any pair segment -----------------
    length_sq = edge_len * edge_len
    t = (-(p_i * edge).sum(dim=-1) / length_sq.clamp(min=eps * eps)).clamp(0.0, 1.0)
    t = torch.where(length_sq > eps * eps, t, torch.zeros_like(t))
    nearest = p_i + t.unsqueeze(-1) * edge  # [B, N, N, 2]
    pair_dist = torch.norm(nearest, dim=-1)  # [B, N, N]  (query is the origin)
    pair_dist = torch.where(pair_ok, pair_dist, pair_dist.new_full((), _SUPPORT_BIG))
    outside_dist = pair_dist.flatten(1).min(dim=1).values  # [B]

    is_inside = supporting.flatten(1).any(dim=1) & (inside_margin <= 0.0)
    return torch.where(is_inside, inside_margin, outside_dist)


def _whole_body_com_state(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
    """``(com_pos_w [B, 3], com_lin_vel_w [B, 3])`` for the WHOLE robot.

    Not ``root_com_*``: those are the BASE LINK's inertial frame, which on a
    quadruped moves several centimetres from the true whole-body COM as the legs
    fold, and which by construction cannot see the leg configuration the policy
    is being asked to fix. Position comes from MuJoCo's ``subtree_com`` at the
    root body (the exact mass-weighted mean over the robot's subtree); velocity
    is the matching mass-weighted mean of the per-body COM velocities, i.e. total
    linear momentum over total mass.

    ``model.body_mass`` may or may not carry a leading world dimension depending
    on whether an event randomizes it, so both layouts are handled.
    """
    data = asset.data
    com_pos_w = data.data.subtree_com[:, data.indexing.root_body_id]  # [B, 3]

    body_mass = data.model.body_mass
    if body_mass.ndim == 1:
        mass = body_mass[data.indexing.body_ids].unsqueeze(0)  # [1, nb]
    else:
        mass = body_mass[:, data.indexing.body_ids]  # [B or 1, nb]
    mass = mass.unsqueeze(-1)  # [., nb, 1]
    body_vel = data.body_com_lin_vel_w  # [B, nb, 3]
    com_vel_w = (body_vel * mass).sum(dim=1) / mass.sum(dim=1).clamp(min=1e-6)
    return com_pos_w, com_vel_w


def com_outside_support_polygon(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    alpha: float = 0.10,
    contact_force_threshold: float = 1.0,
    safety_margin: float = 0.0,
    min_contacts: int = 3,
    max_distance: float | None = None,
) -> torch.Tensor:
    """Penalize the look-ahead COM leaving the support polygon.

    ``penalty = clamp(d(com_xy + alpha * v_com_xy, hull) + safety_margin, 0)^2``

    where ``hull`` is the convex hull of the ground-plane positions of the
    LOAD-BEARING contact sites and ``d`` is the signed distance of
    :func:`support_polygon_margin` (positive outside). Squared, so the term is
    ``C1`` at the boundary rather than kinked and a small excursion is cheap while
    a real tip-over is not; units are m^2.

    THE PROJECTION IS WORLD ``xy``, NOT TERRAIN-RELATIVE, and that is exact
    rather than an approximation that breaks on slopes: both the COM and the
    contact points are projected along GRAVITY, and the tipping moment about a
    hull edge is generated by gravity alone. The horizontal projection
    foreshortens correctly as the terrain tilts (an up-slope contact point
    projects closer to the COM), so a robot parked across a 45 deg tile reads a
    genuinely smaller margin. Sliding is NOT modelled -- that is a friction-cone
    question and a different term.

    CONTACT POINTS ARE THE AXLE SITES, not the true contact patches, which the
    ``netforce``-reduced sensor does not report. For a wheel rolling on a surface
    the patch sits directly below the axle, so the two agree exactly in this
    ground-plane projection; they diverge only when a wheel is loaded on its
    shoulder against a riser FACE, where the patch moves outward by up to the
    wheel radius and this term is therefore CONSERVATIVE (it under-reports the
    available support). ``asset_cfg.site_ids`` must be ordered to match the
    sensor's slots -- both are built from ``LEG_ORDER`` -- and the lengths are
    asserted equal.

    ALPHA IS A LOOK-AHEAD, NOT A CAPTURE POINT. The extrapolation
    ``com + alpha * v`` is the classical extrapolated-COM / capture-point form,
    whose physical constant is ``alpha = sqrt(h / g)`` -- 0.20 s at dhav1w's
    measured 0.379 m COM height (0.293 m above the axles at the default stance,
    plus the 0.086 m wheel radius). That value answers "can this robot come to a
    stop without moving a foot", the right question for a LEGGED robot mid-step
    and the wrong one for a WHEELED one: steady rolling has no tipping moment at
    all, yet at 2 m/s the physical alpha puts the extrapolated point 0.39 m ahead
    of the COM -- past the 0.2235 m front axle -- and would price ordinary fast
    driving as a fall. (The strictly correct wheeled criterion uses ACCELERATION,
    the ZMP ``com + (h/g) * a_com``, which is NOT what is implemented here.)

    What IS implemented is a predictive margin: where the COM will be in
    ``alpha`` seconds relative to the wheels it is standing on. Genuinely useful
    on stairs, where a wheel takes finite time to reposition, but it charges
    steady high-speed driving too, so ``alpha`` should be SMALL (default 0.10 s,
    half the physical value) and the weight set so the residual charge is a
    nudge. At 0.10 s the penalty stays exactly 0 up to 2.2 m/s of pure forward
    motion on a nominal four-wheel stance.

    Args:
      sensor_name: contact sensor whose slots are the candidate contacts.
      asset_cfg: must carry ``site_names`` for the per-contact sites, in sensor
        slot order.
      alpha: velocity look-ahead [s]. ``0`` reduces this to the static condition.
      contact_force_threshold: ``|F| > this`` counts as load-bearing [N].
      safety_margin: shrink the polygon inward by this before measuring [m], so
        the term bites before the true boundary. ``0`` prices only real exits.
      min_contacts: below this many load-bearing contacts the term returns 0.
        Default 3, the smallest count for which the hull is a 2-D REGION rather
        than a segment. Not a computational limit -- the margin degrades correctly
        at 1 and 2 contacts, see :func:`support_polygon_margin` -- but a
        deliberate one: a wheeled base crossing a 0.25 m riser passes through
        two-wheel states routinely, and there the segment distance is ~0.22 m (the
        COM is a half-wheelbase behind the front axle) on essentially every climb,
        so the term would saturate on normal stair behaviour instead of pricing
        tipping. Those transients are already priced by ``wheel_air_dwell`` and by
        base-contact termination. At 3 contacts the signal is the one worth
        having: a diagonal tripod puts the COM ON the long edge, margin ~0, so the
        term is silent until the robot moves TOWARD the lifted corner.
      max_distance: clamp the excess before squaring [m].
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]

    force = sensor.data.force  # [B, N, 3]
    assert force is not None
    site_ids = asset_cfg.site_ids
    assert len(site_ids) == force.shape[1], (
        f"{sensor_name} has {force.shape[1]} slots but asset_cfg lists "
        f"{len(site_ids)} sites; the two must be in the same order"
    )
    active = torch.norm(force, dim=-1) > contact_force_threshold  # [B, N]

    points_xy = asset.data.site_pos_w[:, site_ids, :2]  # [B, N, 2]
    com_pos_w, com_vel_w = _whole_body_com_state(asset)
    query_xy = com_pos_w[:, :2] + alpha * com_vel_w[:, :2]

    margin = support_polygon_margin(points_xy, active, query_xy)
    excess = (margin + safety_margin).clamp(min=0.0)
    if max_distance is not None:
        excess = excess.clamp(max=max_distance)
    penalty = torch.square(excess)
    defined = active.sum(dim=1) >= min_contacts
    return torch.where(defined, penalty, torch.zeros_like(penalty))


# ===========================================================================
# 4. Actuator effort, smoothness & reserves
# ===========================================================================


def joint_torques_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """sum(tau^2) over the selected joints (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def mechanical_power_pos(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """sum(max(0, tau * joint_vel)) over joints -- positive mechanical work."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.clamp(tau * w, min=0.0).sum(dim=1)


def cost_of_transport(
    env: "ManagerBasedRlEnv",
    v_min: float = 0.5,
    max_cot: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Mechanical cost of transport (changelog 23, research note P7):
    ``sum(max(0, tau * qdot)) / (m g max(|v_xy|, v_min))``, dimensionless.

    Replaces the per-second ``mechanical_power_pos``. Measured on param6 in
    the evaluator (flat, steady state) positive power grows almost linearly
    with speed, P+ ~ 110 W per m/s (121 W at 1.6 m/s, 278 at 3.0, 440 at 4.6,
    689 at 6.2), so the per-second price is a speed tax (0.011/s per m/s at
    weight 1e-4) while CoT is flat (0.33 / 0.42 / 0.43 / 0.49). CoT prices
    energy per metre: speed-neutral for an efficient gait, and it still
    punishes wasted work (e.g. large swing folds) at any speed. It is the
    scorecard's own efficiency metric. ``v_min`` keeps standing finite;
    ``max_cot`` bounds the term while the robot is stopped and spending.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    p_pos = torch.clamp(tau * w, min=0.0).sum(dim=1)
    mg = getattr(env, "_xt_cot_mg", None)
    if mg is None:
        mass = env.sim.mj_model.body_mass.sum() if hasattr(env, "sim") else 22.914
        mg = env._xt_cot_mg = float(mass) * 9.81
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    v = torch.nan_to_num(v, nan=0.0).clamp(min=v_min)
    return (p_pos / (mg * v)).clamp(max=max_cot)


def _reserve_bounds(env, asset, joint_ids):
    """Per-joint (velocity_limit, effort_limit) [static, cached] for the DcMotor
    torque-speed curve, mapped to ``joint_ids`` order. Returns (v_nl[J], eff[J])."""
    # One entry per joint set: the leg and wheel halves of the reserve terms
    # ask for different sets every step.
    cache = getattr(env, "_xt_reserve_bounds", None)
    if cache is None:
        cache = env._xt_reserve_bounds = {}
    key = tuple(joint_ids) if not isinstance(joint_ids, slice) else "all"
    if key in cache:
        return cache[key]
    n = asset.data.qfrc_actuator.shape[1]
    vnl = torch.zeros(n, device=env.device)
    eff = torch.ones(n, device=env.device)
    for a in asset.actuators:  # each DcMotorActuator group
        for jid in a.target_ids:
            vnl[jid] = float(a.cfg.velocity_limit)
            eff[jid] = float(a.cfg.effort_limit)
    idx = torch.arange(n, device=env.device) if key == "all" else torch.tensor(
        joint_ids, device=env.device
    )
    vnl, eff = vnl[idx], eff[idx]
    cache[key] = (vnl, eff)
    return vnl, eff


def torque_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.90,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bounded per-joint directional torque-utilization shoulder.

    u_i = clip(|tau_i| / B_i, 0, 1) with the DIRECTIONAL bound matching mjlab's
    ``dc_motor_clip``: MOTORING (tau,w same sign) -> B = sat*(1-|w|/w_nl) capped
    at effort_limit; BRAKING (opposite sign) -> B = effort_limit (the clip lets
    braking torque reach the full limit). Shoulder b_i = (max(u_i-u0,0)/(1-u0))^2
    summed over joints -> 0 below u0, 1 at saturation. Bounded (not a barrier) so
    legitimate high-effort bursts (u~0.95-1.0, e.g. an 18 cm step) stay available.
    Reads runtime (DR'd) saturation from the actuators.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    vnl, eff = _reserve_bounds(env, asset, jids)
    # runtime saturation per joint (DR'd), mapped to jids order
    n = asset.data.qfrc_actuator.shape[1]
    sat = torch.empty(tau.shape[0], n, device=env.device)
    for a in asset.actuators:
        sat[:, list(a.target_ids)] = a.saturation_effort
    sat = sat if (isinstance(jids, slice)) else sat[:, jids]
    motoring = (tau * w) > 0
    b_motor = torch.minimum(sat * (1.0 - w.abs() / vnl), eff).clamp(min=1e-3)
    bound = torch.where(motoring, b_motor, eff)
    u = (tau.abs() / (bound + 1e-6)).clamp(0.0, 1.0)
    shoulder = ((u - u0).clamp(min=0.0) / (1.0 - u0)) ** 2
    return shoulder.sum(dim=1)


def motor_ceiling_hit(
    env, asset_cfg: SceneEntityCfg, u_hit: float = 0.90, measured_curve: bool = False,
) -> torch.Tensor:
    """1.0 per joint where the motor is DRIVING (tau, w same sign) at >= u_hit
    of what the DC torque-speed curve allows at its current speed, else 0.
    Near the no-load speed the curve allows ~0, so a joint spinning that fast
    counts too: it is on its SPEED ceiling. Braking torque does not count."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    vnl, eff = _reserve_bounds(env, asset, jids)
    n = asset.data.qfrc_actuator.shape[1]
    sat = torch.empty(tau.shape[0], n, device=env.device)
    quad = getattr(env, "_xt_measured_curve_joints", None)
    if measured_curve and quad is None:
        uses_quad = [False] * n
        for a in asset.actuators:
            for jid in a.target_ids:
                uses_quad[jid] = getattr(a.cfg, "brake_law", "") in ("flipq", "quadlin")
        quad = env._xt_measured_curve_joints = torch.tensor(uses_quad, device=tau.device)
    for a in asset.actuators:
        sat[:, list(a.target_ids)] = a.saturation_effort
    sat = sat if isinstance(jids, slice) else sat[:, jids]
    bound = torch.minimum(sat * (1.0 - w.abs() / vnl), eff).clamp(min=1e-3)
    if measured_curve:
        quad = quad[jids]
        linear = torch.minimum(sat * (1.0 - w.abs() / vnl), eff).clamp_min(0.0)
        quadratic = quad_brake_clip(eff.expand_as(w), sat, vnl, eff, w)
        bound = torch.where(quad, quadratic, linear)
        return ((bound > 1e-3) & (tau * w > 0) & (tau.abs() >= u_hit * bound)).float()
    return (((tau * w) > 0) & (tau.abs() >= u_hit * bound)).float()


def motor_ceiling_stance(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    band_lo: float = 0.50,
    band_hi: float = 0.60,
    u_hit: float = 0.90,
    tau_s: float = 1.0,
    fast_start: float = 5.0,
    fast_full: float = 7.0,
    load_threshold: float = 30.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sprint_use: bool = False,
    key: str = "",
    terrain_columns: tuple[int, ...] = (),
    require_traction: bool = True,
) -> torch.Tensor:
    """Changelog 58: motors on their torque-speed ceiling DURING STANCE
    (penalty, negative weight).

    Like :func:`motor_ceiling_band`, but the per-joint share f only counts
    the time the joint's own wheel is loaded (> ``load_threshold`` N), i.e.
    the stance push that makes the speed. Run A (cl 56) drives its front
    knees on the ceiling 48 % of all the time but only 2-4 % of stance, and
    its rear thighs 0-2 % of stance, so the whole-stride ceiling term was
    satisfied by swing work. Penalty per joint
    (max(lo - f, 0) + max(f - hi, 0)) / lo, mean over joints, times the
    forward-command ramp. Joints map to wheels by name prefix (FL/FR/RL/RR).
    Sprint mode uses positive reward that caps at the target share, and only
    counts motoring with positive forward ground reaction on that wheel.
    """
    asset: Entity = env.scene[asset_cfg.name]
    hit = motor_ceiling_hit(env, asset_cfg, u_hit, measured_curve=sprint_use)
    legs_name = f"_xt_stance_ceil_legs{key}"
    ema_name = f"_xt_stance_ceil_ema{key}"
    leg_idx = getattr(env, legs_name, None)
    if leg_idx is None or leg_idx.numel() != hit.shape[1]:
        jids = asset_cfg.joint_ids
        names = (asset.joint_names if isinstance(jids, slice)
                 else [asset.joint_names[j] for j in jids])
        order = {"FL": 0, "FR": 1, "RL": 2, "RR": 3}
        leg_idx = torch.tensor([order[n[:2]] for n in names], device=hit.device)
        setattr(env, legs_name, leg_idx)
    if sprint_use:
        force = env.scene[sensor_name].data.force
        loaded = (-force[..., 2] > load_threshold).float()
        if require_traction:
            heading = asset.data.heading_w
            forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
            traction = -(force[..., :2] * forward[:, None, :]).sum(dim=-1)
            hit = hit * (traction[:, leg_idx] > 0)
    else:
        loaded = (_wheel_contact_force_mag(env, sensor_name) > float(load_threshold)).float()
    on = loaded[:, leg_idx]                                              # [B, J]
    initial = 0.0 if sprint_use else 0.5 * (band_lo + band_hi)
    ema = getattr(env, ema_name, None)
    if ema is None or ema.shape != hit.shape:
        ema = torch.full_like(hit, initial)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    ema = torch.where(fresh, torch.full_like(ema, initial), ema)
    alpha = min(float(env.step_dt) / max(float(tau_s), 1e-6), 1.0)
    ema = ema + alpha * on * (hit - ema)          # updates only while in stance
    setattr(env, ema_name, ema)
    dist = (band_lo - ema).clamp(min=0.0) + (ema - band_hi).clamp(min=0.0)
    pen = (dist / max(band_lo, 1e-6)).mean(dim=1)
    if sprint_use:
        command = env.command_manager.get_command(command_name)
        straight = (command[:, 1:].abs() < 0.05).all(dim=1)
        if terrain_columns:
            terrain_type = env.scene.terrain.terrain_types
            allowed = torch.zeros_like(straight)
            for column in terrain_columns:
                allowed |= terrain_type == column
            straight &= allowed
        moving = (asset.data.root_link_lin_vel_b[:, 0] - 4.5).clamp(0.0, 1.0)
        return (1.0 - pen) * straight * moving * _speed_ramp(env, command_name, fast_start, fast_full)
    return pen * _speed_ramp(env, command_name, fast_start, fast_full)


def motor_ceiling_band(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    band_lo: float = 0.70,
    band_hi: float = 0.80,
    u_hit: float = 0.90,
    tau_s: float = 1.0,
    fast_start: float = 5.0,
    fast_full: float = 7.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    key: str = "",
    cap_start: float = 0.0,
    cap_full: float = 0.0,
) -> torch.Tensor:
    """Changelog 37: keep each leg motor ON ITS CEILING band_lo..band_hi of the
    time at fast commands (penalty, use a negative weight).

    Per joint, f = exponential moving average (time constant ``tau_s``) of
    :func:`motor_ceiling_hit`, i.e. the share of the last ~1 s the motor spent
    driving at its torque-speed limit. Penalty per joint =
    (max(band_lo - f, 0) + max(f - band_hi, 0)) / band_lo: 0 inside the band,
    1 when the motor never reaches its ceiling. Mean over joints, times the
    forward-command ramp (0 below ``fast_start``, 1 from ``fast_full``), so
    rolling and slow running are untouched.

    Why: DYN (cl 36, 7.79 m/s) drives its thigh at the ceiling only 3-19 % of
    stance and the knee 21-63 %; the wheel is already at its ceiling 100 %.
    The speed above the wheel ceiling comes from the legs, and a leg motor
    below its ceiling is leaving torque unused. ``u_hit`` 0.9 because the
    clip itself sits at 1.0 and exploration noise straddles it.
    """
    hit = motor_ceiling_hit(env, asset_cfg, u_hit)
    mid = 0.5 * (band_lo + band_hi)
    name = f"_xt_ceiling_ema{key}"   # cl 38: one state per term (thigh / knee)
    ema = getattr(env, name, None)
    if ema is None or ema.shape != hit.shape:
        ema = torch.full_like(hit, mid)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    ema = torch.where(fresh, torch.full_like(ema, mid), ema)
    alpha = min(float(env.step_dt) / max(float(tau_s), 1e-6), 1.0)
    ema = ema + alpha * (hit - ema)
    setattr(env, name, ema)
    dist = (band_lo - ema).clamp(min=0.0) + (ema - band_hi).clamp(min=0.0)
    pen = (dist / max(band_lo, 1e-6)).mean(dim=1)
    # Changelog 43: optional FLEET gate on the speed curriculum's cap
    # (env._xt_speed_cap_x): 0 below cap_start, 1 from cap_full. rl13 had this
    # penalty on at every >= 5 m/s command before the policy could run that
    # fast. A fleet-level gate cannot be dodged by one env staying slow.
    gate = 1.0
    if cap_full > 0.0:
        cap = float(getattr(env, "_xt_speed_cap_x", 0.0) or 0.0)
        gate = min(max((cap - cap_start) / max(cap_full - cap_start, 1e-6), 0.0), 1.0)
    return pen * _speed_ramp(env, command_name, fast_start, fast_full) * gate


def motor_ceiling_share(
    env: "ManagerBasedRlEnv",
    key: str,
    command_name: str = "twist",
    min_cmd: float = 7.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """METRIC (use with reduce="last"): fleet-wide share of the recent steps
    (exponential window ~100 policy steps = ~4 PPO iterations), over the envs
    whose forward command is >= ``min_cmd``, in which the motors of
    ``asset_cfg`` were on their ceiling (:func:`motor_ceiling_hit`, mean over
    the joints). Slow envs are left out, so the number reads directly as
    "time on the ceiling at speed". Same value returned for every env."""
    hit = motor_ceiling_hit(env, asset_cfg).mean(dim=1)
    fast = (_intent_cx(env, command_name) >= float(min_cmd)).float()
    name = f"_xt_ceilshare_{key}"
    st = getattr(env, name, None)
    if st is None:
        st = torch.zeros(2, device=env.device)
    st = 0.99 * st + torch.stack([(hit * fast).sum(), fast.sum()])
    setattr(env, name, st)
    return (st[0] / st[1].clamp(min=1e-6)).expand(hit.shape[0])


def hip_wobble(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    yaw_gain: float = 4.0,
    fast_start: float = 5.0,
    fast_full: float = 7.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 38: sideways leg swing and the yaw wobble it causes, at fast
    commands only (penalty, use a negative weight).

        r = mean_hips(dq_hip^2) + yaw_gain * (w_z - cmd_wz)^2,   x fast ramp

    FREE (cl 37) at a 9 m/s command: hip |dq| in the air 2.2-2.5 rad/s and
    yaw-rate rms 0.48 rad/s (r ~ 5.4); DYN 1.1-1.4 rad/s and 0.17 (r ~ 1.7).
    The yaw/lateral tracking kernels widen with speed (CROSS_STD_FAST_GAIN),
    so nothing priced this wobble at 7+ m/s.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dq = asset.data.joint_vel[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    yaw_err = cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2]
    r = torch.square(dq).mean(dim=1) + float(yaw_gain) * torch.square(yaw_err)
    return r * _speed_ramp(env, command_name, fast_start, fast_full)




# --------------------------------------------------------------------------- #
# Changelog 48: Manish's four penalties (teammate's original code) + start nose-dive.
#
# Manish (FREE, it 11100, 7.97 m/s) was trained by a teammate whose code had
# four terms this repo never had: nose_down_limit (-1.0),
# lateral_wheel_spacing (-1.0), cross_axis_velocity (-2.0), cross_axis_yaw
# (-0.5). Only their NAMES and PARAMETERS survive (Manish's params/env.yaml);
# The four functions below are now the teammate's ORIGINAL code, copied
# verbatim from xterra_train_transfer.tar.gz (the code Manish was trained
# with); an earlier rebuild from parameter names is gone. Warm-starting Manish
# without them would silently drop four pressures it was trained under.
# --------------------------------------------------------------------------- #
def _terrain_rel_gravity(env, asset, sensor_names, max_slope_deg: float = 40.0) -> torch.Tensor:
    """Gravity in the body frame, measured against the LOCAL ground plane
    (same construction as :func:`orientation_command_terrain_relative`):
    on a slope a slope-parallel trunk reads level."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    normal = _ground_normal(env, tuple(sensor_names)) if sensor_names else None
    if normal is None:
        return asset.data.projected_gravity_b
    tan_max = math.tan(math.radians(max_slope_deg))
    nz = normal[:, 2].clamp(min=1e-3)
    grad = normal[:, :2] / nz.unsqueeze(1)
    gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
    grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
    n = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
    n = n / torch.norm(n, dim=1, keepdim=True)
    return quat_apply_inverse(asset.data.root_link_quat_w, -n)


def _nose_down_excess(env, asset, pose_command_name, sensor_names, allow, scale, max_excess):
    """(nose-down pitch past the commanded pitch - allow) / scale, clipped to
    [0, max_excess]; sin-units, terrain-relative. g_b,x > 0 is nose DOWN."""
    g = _terrain_rel_gravity(env, asset, sensor_names)
    try:
        pitch_cmd = env.command_manager.get_command(pose_command_name)[:, 1]
    except (KeyError, AttributeError):
        pitch_cmd = torch.zeros_like(g[:, 0])
    e = g[:, 0] - torch.sin(pitch_cmd)
    return ((e - math.sin(float(allow))) / max(float(scale), 1e-6)).clamp(0.0, float(max_excess))


def nose_down_limit(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    allow: float = 0.12,
    scale: float = 0.10,
    max_excess: float = 3.0,
    max_slope_deg: float = 40.0,
    gain: float = 1.0,
    speed_share: float | None = None,
    speed_floor: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """[Teammate code, verbatim from xterra_train_transfer.tar.gz -- the code Manish
    (FREE it 11100) was trained with; cl 48.]

    One-sided hinge on NOSE-DOWN pitch (the "nose dive").

    SPEED-PROTECTED (``speed_share``): the returned value is ALREADY in reward
    units (register with weight -1.0 and put the strength in ``gain``). It is
    soft-capped by ``cap = speed_share * max(vx_body, speed_floor)``, i.e. a
    share of the forward-speed income (about +1 per m/s through
    ``directional_progress`` and the tracking terms):
    ``cap * tanh(gain * hinge / cap)``. So the dive cost per second stays
    below ``speed_share * vx`` and ``speed income - dive cost`` stays positive
    while the robot is moving forward -- learning speed is never made a net
    loss -- yet the slope never goes flat the way a hard ``min`` would, so a
    bigger dive still always costs more. ``speed_share=None`` disables the cap
    (plain ``gain * hinge``). ``speed_floor`` keeps a small cap at standstill;
    ``flat_orientation`` still prices posture at rest.

    ``flat_orientation`` is a plain square of the gravity error, so a 0.2 rad
    dive costs only ~0.1/s and a fast or sideways command easily outbids it;
    it is also relaxed at speed. This term does nothing until nose-down pitch
    passes ``allow`` rad past the commanded pitch, then grows quadratically
    to ``max_excess^2``. Nose-up is never penalised here.

    Pitch is measured against the local terrain plane when ``terrain_scan``
    gives a normal (so a downhill slope is not a "dive"), falling back to
    gravity otherwise, exactly like
    :func:`orientation_command_terrain_relative`. ``g_rel_x > 0`` is
    nose-down, so ``sin(pitch) = g_rel_x``.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        g_rel = asset.data.projected_gravity_b
    else:
        tan_max = math.tan(math.radians(max_slope_deg))
        nz = normal[:, 2].clamp(min=1e-3)
        grad = normal[:, :2] / nz.unsqueeze(1)
        gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
        grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
        clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
        clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
        g_rel = quat_apply_inverse(asset.data.root_link_quat_w, -clamped)
    pitch_cmd = env.command_manager.get_command(command_name)[:, 1]
    err_x = g_rel[:, 0] - torch.sin(pitch_cmd)
    over = torch.clamp(err_x - math.sin(allow), min=0.0)
    raw = gain * torch.square((over / max(scale, 1e-6)).clamp(max=max_excess))
    if speed_share is None:
        return raw
    vx = asset.data.root_link_lin_vel_b[:, 0].clamp(min=speed_floor)
    cap = speed_share * vx
    return cap * torch.tanh(raw / cap)


def start_nose_dive(
    env: "ManagerBasedRlEnv",
    twist_command_name: str = "twist",
    pose_command_name: str = "base_pose",
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    allow: float = 0.05,
    scale: float = 0.05,
    max_excess: float = 4.0,
    rate_gain: float = 0.5,
    gap_start: float = 0.5,
    gap_full: float = 2.0,
    ratio_off: float = 0.85,
    ratio_full: float = 0.6,
    age_on: float = 0.0,
    age_off: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 48 (user): no NOSE-DIVE while getting up to speed. Penalty.

    Changelog 50: optional TIME gate. With ``age_off > 0`` the penalty is also
    multiplied by ``clamp((age_off - age) / (age_off - age_on), 0, 1)``, where
    ``age`` is the seconds since this env's forward target last changed (the
    command term's ``probe_age``: reset on resample, reset and upshift). In
    training the robot sprints at only ~77 % of the 9.1 m/s at-cap target
    (domain randomisation), so the speed gates alone left the penalty 35-55 %
    on during STEADY sprinting and the 2 deg allowance charged the normal
    +2.4 deg running pitch. The time gate keeps it to the actual start.

        gate = clamp((target_vx - v_x - gap_start) / (gap_full - gap_start), 0, 1)
             * clamp((ratio_off - v_x / target_vx) / (ratio_off - ratio_full), 0, 1)
        x    = clamp((nose_down - pitch_cmd - sin(allow)) / scale, 0, max_excess)
        r    = (x^2 + rate_gain * relu(w_y)^2) * gate

    Only while the robot is well BELOW its forward target (a start from
    standstill, an upshift: target from the ACS-aware intent, see
    :func:`_intent_cx`) -- both an absolute gap AND below 85 % of the target,
    so a 9.5 m/s command the robot tops out under (~8 m/s) does not keep the
    "start" penalty on forever at top speed -- and tighter than nose_down_limit: 3 deg free, then
    each further 3 deg costs like one more unit. Manish's 9 m/s start
    (evaluator, cl 48): nose UP 5-8 deg for 1.2 s while squatting, then nose
    DOWN to +6.3 deg at 1.6 s (5.8 m/s, ~3 m/s below target) while it
    shifts into the running gait; steady running +2.4 deg mean.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cx = _intent_cx(env, twist_command_name)
    vx = torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 0], nan=0.0)
    gate = ((cx - vx - float(gap_start)) / max(float(gap_full) - float(gap_start), 1e-6)).clamp(0.0, 1.0)
    ratio = vx / cx.clamp(min=1.0)
    gate = gate * ((float(ratio_off) - ratio) / max(float(ratio_off) - float(ratio_full), 1e-6)).clamp(0.0, 1.0)
    gate = torch.where(cx > 1.0, gate, torch.zeros_like(gate))
    if float(age_off) > 0.0:
        age = _launch_age(env, twist_command_name)
        if age is not None:
            span = max(float(age_off) - float(age_on), 1e-6)
            gate = gate * ((float(age_off) - age) / span).clamp(0.0, 1.0)
    x = _nose_down_excess(env, asset, pose_command_name, sensor_names, allow, scale, max_excess)
    rate = asset.data.root_link_ang_vel_b[:, 1].clamp(min=0.0)
    return torch.nan_to_num((torch.square(x) + float(rate_gain) * torch.square(rate)) * gate, nan=0.0)


def _launch_age(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor | None:
    term = env.command_manager.get_term(command_name)
    age = getattr(term, "probe_age", None)
    ramp_column = getattr(getattr(term, "cfg", None), "long_slope_column", None)
    if age is not None and ramp_column is not None:
        # Fixed ramp targets survive the periodic command resampling.
        on_ramp = env.scene.terrain.terrain_types == ramp_column
        age = torch.where(on_ramp, env.episode_length_buf * env.step_dt, age)
    return age


def launch_rear_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    pose_command_name: str = "base_pose",
    sensor_name: str = "terrain_scan",
    nominal_height: float = 0.44049,
    rear_hip_offset: float = 0.2235,
    free_drop: float = 0.045,
) -> torch.Tensor:
    """Price excessive rear hip clearance loss early in a forward launch."""
    asset: Entity = env.scene[asset_cfg.name]
    base_height = _base_clearance(env, sensor_name, asset)
    hip_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1)
    rear_height = base_height + hip_z - asset.data.root_link_pos_w[:, 2]
    pose = env.command_manager.get_command(pose_command_name)
    target = nominal_height + pose[:, 0] + rear_hip_offset * pose[:, 1].sin()
    deficit = ((target - free_drop - rear_height) / 0.035).clamp(0.0, 3.0)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    target_vx = _intent_cx(env, command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    age = _launch_age(env, command_name)
    launch = ((target_vx - 4.0) / 2.0).clamp(0.0, 1.0) * (cmd > 0.0)
    launch *= ((5.5 - vx) / 2.0).clamp(0.0, 1.0)
    launch *= ((target_vx - vx - 0.5) / 1.5).clamp(0.0, 1.0)
    if age is not None:
        launch *= ((1.8 - age) / 0.4).clamp(0.0, 1.0)
    return torch.nan_to_num(deficit.square() * launch, nan=0.0)


def lateral_wheel_spacing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    min_gap: float = 0.30,
    scale: float = 0.10,
    max_excess: float = 3.0,
    vy_gain: float = 2.0,
    vy_ref: float = 1.5,
) -> torch.Tensor:
    """[Teammate code, verbatim from xterra_train_transfer.tar.gz -- the code Manish
    (FREE it 11100) was trained with; cl 48.]

    Penalty for the left and right wheels of a pair closing on each other.

    Covers BOTH pairs (FL-FR and RL-RR), where :func:`leg_safe_distance` only
    pays for the front pair and :func:`leg_clearance` only starts at 0.16 m.
    ``d`` is the signed left-minus-right base-frame y distance of the axles
    (default stance ~0.39 m). Cost per pair is
    ``(clamp(min_gap - d, 0) / scale)^2`` capped at ``max_excess^2``, averaged
    over the two pairs, so standing and rolling at the default stance cost 0.

    The cost is multiplied by ``1 + vy_gain * min(|cmd_vy| / vy_ref, 1)``: the
    legs only get pulled together when the policy is asked to go sideways, so
    the gradient is steepest exactly there. Crossed legs read negative ``d``
    and take the full cap. ``asset_cfg.site_ids`` must be the axle sites in
    (FL, FR, RL, RR) order.
    """
    ax = _axle_pos_b(env, asset_cfg)
    d = torch.stack([ax[:, 0, 1] - ax[:, 1, 1], ax[:, 2, 1] - ax[:, 3, 1]], dim=1)
    excess = (torch.clamp(min_gap - d, min=0.0) / max(scale, 1e-6)).clamp(max=max_excess)
    cost = torch.square(excess).mean(dim=1)
    vy = env.command_manager.get_command(command_name)[:, 1].abs()
    return cost * (1.0 + vy_gain * (vy / max(vy_ref, 1e-6)).clamp(max=1.0))


def cross_axis_velocity_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    dead_zone: float = 0.05,
    dead_zone_gain: float = 0.10,
    max_excess: float = 1.0,
    command_threshold: float = 0.1,
    back_scale: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """[Teammate code, verbatim from xterra_train_transfer.tar.gz -- the code Manish
    (FREE it 11100) was trained with; cl 48.]

    Penalise base velocity that is NOT in the commanded direction.

    Body frame (no world anchor, so it cannot be gamed by yawing). With the
    commanded planar direction ``c_hat = cmd_xy / |cmd_xy|``:

    * ``perp``  = |v_xy - (v_xy . c_hat) c_hat|, the sideways leak;
    * ``back``  = max(-(v_xy . c_hat), 0), moving against the command.

    Command forward -> sideways drift is charged; command sideways -> forward
    creep is charged; a diagonal command charges whatever is off the diagonal.
    Cost is ``max(perp - dz, 0)^2 + back_scale * max(back - dz, 0)^2`` with
    ``dz = dead_zone + dead_zone_gain * |cmd_xy|`` (a faster command may
    wobble more), each excess capped at ``max_excess``. Zero when the planar
    command is below ``command_threshold`` (standing is ``no_command_motion``'s
    job). ``back_scale`` is small on purpose: after a command reversal the
    robot's momentum is briefly against the new command, and braking must not
    be taxed like a leak. Complements ``off_direction``, which is world-anchored and has a
    0.5 lateral scale.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    c_norm = torch.norm(cmd_xy, dim=1)
    c_hat = cmd_xy / c_norm.unsqueeze(1).clamp(min=1e-6)
    v = asset.data.root_link_lin_vel_b[:, :2]
    along = torch.sum(v * c_hat, dim=1)
    perp = torch.norm(v - along.unsqueeze(1) * c_hat, dim=1)
    dz = dead_zone + dead_zone_gain * c_norm
    leak = torch.clamp(perp - dz, min=0.0, max=max_excess)
    back = torch.clamp(-along - dz, min=0.0, max=max_excess)
    return (torch.square(leak) + back_scale * torch.square(back)) * (c_norm > command_threshold).float()


def cross_axis_yaw_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    dead_zone: float = 0.10,
    free_cmd: float = 0.30,
    max_excess: float = 1.0,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """[Teammate code, verbatim from xterra_train_transfer.tar.gz -- the code Manish
    (FREE it 11100) was trained with; cl 48.]

    Penalise turning that was not asked for while the robot is translating.

    ``gate = 1 - min(|cmd_wz| / free_cmd, 1)``: full when no yaw is commanded,
    fading to 0 once yaw is commanded past ``free_cmd`` rad/s (then
    ``track_ang_vel_z`` owns it). Cost is ``gate * max(|wz| - dead_zone, 0)^2``
    (excess capped at ``max_excess``), only while the planar command is above
    ``command_threshold``. The yaw sibling of
    :func:`cross_axis_velocity_penalty`.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    gate = (1.0 - cmd[:, 2].abs() / max(free_cmd, 1e-6)).clamp(0.0, 1.0)
    wz = asset.data.root_link_ang_vel_b[:, 2].abs()
    excess = torch.clamp(wz - dead_zone, min=0.0, max=max_excess)
    moving = (torch.norm(cmd[:, :2], dim=1) > command_threshold).float()
    return gate * torch.square(excess) * moving

def _turn_gate(env, command_name: str, a_start: float, a_full: float) -> torch.Tensor:
    """0 -> 1 as the COMMANDED lateral acceleration |v_x * w_z| goes
    ``a_start`` -> ``a_full`` [m/s^2] (cl 47): only real turns at speed."""
    cmd = env.command_manager.get_command(command_name)
    a = (cmd[:, 0] * cmd[:, 2]).abs()
    return ((a - float(a_start)) / max(float(a_full) - float(a_start), 1e-6)).clamp(0.0, 1.0)


def turn_posture(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    pose_command_name: str = "base_pose",
    a_start: float = 0.5,
    a_full: float = 1.5,
    roll_deadband: float = 0.07,
    roll_rate_gain: float = 0.1,
    hip_deadband: float = 0.15,
    max_penalty: float = 10.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 47: no odd posture while turning at speed (penalty, use a
    negative weight). Active only on real turns (:func:`_turn_gate`).

        r = (relu(|roll - roll_cmd| - db_roll) / db_roll)^2       lean
          + roll_rate_gain * w_x^2                                 roll wobble
          + mean_hips (relu(|q_hip - q0| - db_hip) / db_hip)^2     splayed hips

    Manish (cl 44) at 7-9.5 m/s with the scorecard's turn commands leaned
    6 deg on average, 9 deg peak, slid sideways 0.17 m/s, and turned at only
    35-45 % of the asked rate. The ordinary tilt penalties (flat_orientation,
    ang_vel_xy) are relaxed at speed (FAST_RELAX, TILT_RELAX 0.9 for the
    gallop), so nothing priced the lean in a fast turn. This term is NOT in
    the relax table. Deadbands: 4 deg of lean (the base_pose roll command is
    subtracted, so a commanded roll is not punished) and 0.15 rad of hip
    abduction. Clipped at ``max_penalty`` so a fall is priced by the
    termination penalty, not here.
    """
    asset: Entity = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    try:
        roll_cmd = env.command_manager.get_command(pose_command_name)[:, 2]
    except (KeyError, AttributeError):
        roll_cmd = torch.zeros_like(roll)
    db = max(float(roll_deadband), 1e-6)
    p_lean = torch.square(((roll - roll_cmd).abs() - db).clamp(min=0.0) / db)
    p_rate = float(roll_rate_gain) * torch.square(asset.data.root_link_ang_vel_b[:, 0])
    dq = (asset.data.joint_pos[:, asset_cfg.joint_ids]
          - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    hdb = max(float(hip_deadband), 1e-6)
    p_hip = torch.square((dq.abs() - hdb).clamp(min=0.0) / hdb).mean(dim=1)
    r = (p_lean + p_rate + p_hip).clamp(max=float(max_penalty))
    return torch.nan_to_num(r, nan=0.0) * _turn_gate(env, command_name, a_start, a_full)


def turn_yaw_tracking(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    a_start: float = 0.5,
    a_full: float = 1.5,
    rel_sigma: float = 0.3,
    abs_sigma: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 47: actually turn at the asked rate while running fast
    (reward, positive weight). ``exp(-(e / s)^2)``, e = w_z - cmd_wz,
    s = rel_sigma |cmd_wz| + abs_sigma: a RELATIVE kernel, because at 9 m/s
    the whole yaw command is only ~0.3 rad/s and the general yaw kernel
    (std 0.1-0.5) pays almost the same for 0.11 as for 0.31 rad/s (Manish
    turned 0.11 for 0.31). Active only on real turns (:func:`_turn_gate`)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
    sig = float(rel_sigma) * cmd[:, 2].abs() + float(abs_sigma)
    r = torch.exp(-torch.square(err / sig))
    return torch.nan_to_num(r, nan=0.0) * _turn_gate(env, command_name, a_start, a_full)


def joint_velocity_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.85,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_excess: float | None = None,
    width: float | None = None,
) -> torch.Tensor:
    """Soft per-joint speed-limit shoulder against each actuator's OWN no-load
    speed. The velocity twin of :func:`torque_reserve`, sharing its
    ``_reserve_bounds`` cache and its shoulder shape.

    ``u_i = |w_i| / w_nl,i`` then ``s_i = (max(0, u_i - u0) / (1 - u0))^2``,
    summed over joints: exactly 0 below ``u0``, exactly 1 at the no-load speed.

    PER-JOINT, not a scalar bar. dhav1w's three actuator groups span 9.516
    (calf), 19.03 (hip/thigh) and 45.0 rad/s (wheel), so a single ``vel_limit``
    would be wrong by up to 4.7x. The limits come from ``a.cfg.velocity_limit``
    on each ``DcMotorActuatorCfg``, so the term follows an actuator retune
    without a config edit.

    NORMALISED on purpose: ``u`` is dimensionless, so every joint enters the sum
    on the same scale. A raw-rad/s form would let the wheel dominate by unit
    magnitude alone and never reach the CALF -- the tightest joint, at half motor
    speed through its 2:1 reduction.

    ``u0`` is where the ACTUATOR runs out, not a style knob: under the DcMotor
    law ``tau_max(w) = sat * (1 - |w| / w_nl)``, at ``u = 0.85`` only 15% of
    stall torque is still deliverable. The priced quantity is torque AUTHORITY
    headroom, not speed for its own sake.

    Quadratic in the excess, so the gradient is zero AT the knee and grows
    smoothly past it (a term whose gradient jumps to a constant at its threshold
    chatters there).

    ``max_excess`` clamps the normalised excess before squaring (the same
    excess-before-squaring shape as ``max_error``/``max_excess`` elsewhere).
    Required in practice: ``|w|`` is NOT bounded by ``w_nl`` -- a back-driven
    joint can be pushed past it -- so the raw shoulder is an unbounded square.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    w = asset.data.joint_vel[:, jids]
    vnl, _ = _reserve_bounds(env, asset, jids)
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import LEG_SPEED_CAP
    if LEG_SPEED_CAP > 0.0:
        # cl 66e: leg joints are limited at 19.03 / 9.52 rad/s, below the curve's
        # zero-torque speed (24.3 / 12.17): measure against the limit.
        vnl = torch.where(vnl < 30.0, vnl * (LEG_SPEED_CAP / 24.3353), vnl)
    u = w.abs() / vnl.clamp(min=1e-6)
    # cl 66w: the shoulder width used to be (1 - u0) only. With u0 >= 1 (a guard
    # ABOVE the no-load speed) that width is <= 0 and the term INVERTS: every
    # slow knee pays the max_excess penalty and overspeed pays nothing (the
    # 2026-12-02 runs 17693/17694/17696 learned to fall early to stop paying).
    # A guard at or above the no-load speed needs an explicit positive width.
    span = (1.0 - u0) if width is None else float(width)
    if span <= 0.0:
        raise ValueError(f"joint_velocity_reserve: u0={u0} needs width > 0 (got {span})")
    excess = ((u - u0) / span).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.square(excess).sum(dim=1)


def _action_term_cols(
    env: ManagerBasedRlEnv,
    term_names: tuple[str, ...],
    local_index: int | tuple[int, ...] | list[int] | None = None,
) -> list[int]:
    """Column indices of ``term_names`` inside the flat action vector.

    The ActionManager concatenates term slices in registration order; offsets are
    rebuilt here from ``active_terms`` / ``action_term_dim`` (cheap: a few ints)
    so the mapping can never drift from the manager's own routing.

    ``local_index``, if given, selects a SINGLE column within each named term
    (``offset + local_index``) instead of the term's whole range -- for scoping a
    penalty to one joint inside a multi-joint action term, e.g. the thigh column
    of a hip/thigh/calf ``Pos_{leg}`` term is local index 1, per the
    ``actuator_names=(hip, thigh, calf)`` order. Still derived from the manager's
    own offsets, so it cannot drift out of sync with a reordering the way a
    hardcoded flat index (e.g. ``[1, 5, 9, 13]``) could. A tuple selects
    several columns per term, e.g. ``(0, 2)`` = hip and knee.
    """
    am = env.action_manager
    offsets: dict[str, tuple[int, int]] = {}
    idx = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        offsets[name] = (idx, idx + dim)
        idx += dim
    cols: list[int] = []
    for name in term_names:
        assert name in offsets, f"unknown action term {name!r}; have {list(offsets)}"
        start, end = offsets[name]
        if local_index is None:
            cols.extend(range(start, end))
            continue
        for li in ((local_index,) if isinstance(local_index, int) else tuple(local_index)):
            assert 0 <= li < end - start, (
                f"local_index {li} out of range for term {name!r} "
                f"(dim {end - start})"
            )
            cols.append(start + li)
    return cols


def action_rate_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
    local_index: int | tuple[int, ...] | list[int] | None = None,
) -> torch.Tensor:
    """``sum((a_t − a_{t−1})²)`` over the named action terms only.

    Lets the wheel-velocity slice carry a much lighter rate penalty than the
    leg-position slice (arXiv:2506.05516 §4.2: a leg-weight rate penalty spanning
    the wheels fights wheel-velocity tracking, while a fully unconstrained wheel
    slice lets the action std run away).

    ``max_delta`` clamps the per-action delta before squaring, bounding the term
    at ``len(cols) * max_delta^2``. ``local_index`` scopes it to some columns of
    each term (see :func:`_action_term_cols`), e.g. the thighs alone.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names), local_index=local_index)
    diff = am.action[:, cols] - am.prev_action[:, cols]
    if max_delta is not None:
        diff = torch.clamp(diff, -max_delta, max_delta)
    return torch.sum(torch.square(diff), dim=1)


def smoothness_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
    local_index: int | tuple[int, ...] | list[int] | None = None,
) -> torch.Tensor:
    """``sum((a_t − 2a_{t−1} + a_{t−2})²)`` over the named action terms only.

    ``max_delta`` clamps the per-action jerk before squaring (bounding the term
    at ``len(cols) * max_delta^2``); see :func:`action_rate_l2_term`.

    ``local_index`` scopes this to ONE column inside each named term (see
    :func:`_action_term_cols`) — e.g. ``action_term_names=POS_ACTION_TERMS,
    local_index=1`` is jerk on just the four thigh joints, not the full
    hip/thigh/calf slice each ``Pos_{leg}`` term carries. Jerk (not rate) is
    the right instrument for JITTER specifically: a steady ramp has constant
    ``a_t − a_{t−1}`` but zero second difference, while back-and-forth
    buzzing has near-zero mean rate and large jerk.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names), local_index=local_index)
    jerk = am.action[:, cols] - 2.0 * am.prev_action[:, cols] + am.prev_prev_action[:, cols]
    if max_delta is not None:
        jerk = torch.clamp(jerk, -max_delta, max_delta)
    return torch.sum(torch.square(jerk), dim=1)


def action_saturation_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    threshold: float,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``sum(max(0, |a| - threshold)^2)`` over the named action terms.

    A DEADZONE penalty on action MAGNITUDE, not on its differences: zero value
    and zero gradient inside ``|a| <= threshold``, quadratic outside.

    The wheel action terms are ``scale 5.0`` into a
    ``(-DHAV1W_WHEEL_VEL_LIMIT, +DHAV1W_WHEEL_VEL_LIMIT)`` velocity-target clip,
    so once ``|a| > VEL_LIMIT/scale`` NOTHING downstream -- physics, obs, or any
    reward reading the robot -- can distinguish ``a=13`` from ``a=84``. Every such
    term's gradient is identically zero out there while ``entropy_coef`` keeps
    paying to grow the action std, which is what let wheel std run 1.18 -> 84.

    ``action_rate_l2_term`` / ``smoothness_term`` DO see past the clip (they read
    the raw action) and, since ``E[(a_t - a_{t-1})^2] = (dmu)^2 + 2 s^2``, they
    are the instrument that opposes the STD. What they cannot see is a mean parked
    at a large constant: a wheel action pinned at 90 has delta 0 and jerk 0 while
    sitting 7.5x past the point where the command stops meaning anything. This
    term reads the LEVEL, not the change; the two are complements, use both.

    ``threshold`` should be the saturation point of the action's own pipeline
    (``VEL_LIMIT / scale``), NOT a tuning knob: below it the term must be exactly
    inert so it never taxes a legitimate full-speed command.

    ``max_excess`` clamps the excess before squaring, bounding the term at
    ``len(cols) * max_excess^2``. Required, not optional in practice: the raw
    action is bounded only by ``clip_actions`` (100), so an unclamped excess would
    square to ~7.7e3 per wheel -- exactly the unbounded-quadratic shape that took
    ``Loss/value`` to 388.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    excess = (am.action[:, cols].abs() - threshold).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.sum(torch.square(excess), dim=1)


# ===========================================================================
# 5. Wheel contact & standstill posture
# ===========================================================================


def wheel_air_dwell(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    grace: float = 0.01,
    ramp: float = 0.04,
    command_name: str | None = None,
    relax_max: float = 0.0,
    vy_ref: float = 0.7,
    wz_ref: float = 2.0,
    fast_relax: float = 0.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
) -> torch.Tensor:
    """Bounded per-wheel airborne-dwell penalty (mean over wheels, 0..1).

    ``fast_relax`` (research plan Stage 8): above the wheel ceiling the legs
    must stride, which lifts wheels. The penalty is scaled by
    ``1 - fast_relax * clamp((|c_x| - fast_start) / (fast_full - fast_start))``
    so all four wheels stay glued below ``fast_start`` and a swing phase is
    allowed at the top of the dash.

    ``clamp((current_air_time − grace)/ramp, 0, 1)`` per wheel: zero during a
    short grace window, saturating at 1 once the wheel has been airborne for
    ``grace + ramp`` seconds. Catches both a wheel held 1 mm off the ground and
    one lifted permanently. Deliberately never fully command-gated: four-wheel
    support is desired while standing and coasting too.

    With ``command_name`` set and ``relax_max > 0`` the penalty is attenuated by
    up to ``relax_max`` in proportion to the LATERAL/YAW command magnitude
    (``|vy|/vy_ref + |wz|/wz_ref``, clamped to 1) -- dynamic skid-steer
    maneuvers legitimately unload wheels. Forward speed does not relax it.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    dwell = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    if command_name is not None and relax_max > 0.0:
        cmd = env.command_manager.get_command(command_name)
        agility = torch.clamp(
            cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0
        )
        dwell = dwell * (1.0 - relax_max * agility)
    if command_name is not None and fast_relax > 0.0:
        dwell = dwell * (1.0 - fast_relax * _speed_ramp(env, command_name, fast_start, fast_full))
    return dwell


def wheel_touchdown_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str | None = None,
    fast_relax: float = 0.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
) -> torch.Tensor:
    """Touchdown events per second, summed over wheels.

    The ``/step_dt`` makes the configured weight approximately a cost per
    touchdown event (the reward manager multiplies by ``step_dt``). Pairs
    with :func:`wheel_air_dwell`: the dwell term alone can be gamed by rapid
    micro-hops that keep ``current_air_time`` under the grace window; pricing
    each contact cycle closes that loophole.

    ``fast_relax`` (same ramp as :func:`wheel_air_dwell`): a bounding stride
    above the wheel ceiling touches down every cycle by design, so the price
    per touchdown fades as the forward command passes ``fast_start``.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    rate = sensor.compute_first_contact(env.step_dt).float().sum(dim=1) / env.step_dt
    if command_name is not None and fast_relax > 0.0:
        rate = rate * (1.0 - fast_relax * _speed_ramp(env, command_name, fast_start, fast_full))
    return rate


def soft_landing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force: float | None = None,
) -> torch.Tensor:
    """Penalise peak impact force at first contact (gated on a moving command)."""
    sensor: ContactSensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    fh = sensor.data.force_history
    assert fh is not None
    force_mag = torch.max(fh.norm(dim=-1), dim=-1)[0]  # [B, N] peak over history
    if max_force is not None:
        # Raw contact force is genuinely unbounded -- measured up to 2777 N on a
        # single landing, giving a -6.234 single-step term against a -0.040 mean.
        # Clamping per foot bounds it while keeping the gradient below the cap.
        force_mag = torch.clamp(force_mag, max=max_force)
    penalty = torch.sum(force_mag * first_contact, dim=1)
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def front_touchdown_braking(
    env: ManagerBasedRlEnv,
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    load_threshold: float = 30.0,
    min_air_time: float = 0.04,
    touchdown_time: float = 0.02,
    force_ref: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Price backward reaction over the first 20 ms of a front-wheel landing.

    Scan the physics-rate force history in time order. Carry the unloaded
    counter and touchdown window across policy ticks so a landing at the end
    of a tick gets the same treatment as one at the beginning.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force_history
    assert force is not None
    force = force[:, :2]
    asset: Entity = env.scene[asset_cfg.name]
    heading = asset.data.heading_w
    forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
    # The sensor reports force applied by the wheel. Positive along heading
    # is a backward reaction on the wheel.
    braking = (force[..., :2] * forward[:, None, None, :]).sum(dim=-1).clamp(0, 4 * force_ref)
    loaded = -force[..., 2] > load_threshold
    physics_dt = env.step_dt / force.shape[2]
    min_air_steps = math.ceil(min_air_time / physics_dt - 1e-8)
    window_steps = math.ceil(touchdown_time / physics_dt - 1e-8)
    air = getattr(env, "_xt_front_air_steps", None)
    left = getattr(env, "_xt_front_landing_steps", None)
    if air is None:
        air = torch.zeros_like(loaded[:, :, 0], dtype=torch.long)
        left = torch.zeros_like(air)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    air = torch.where(fresh, 0, air)
    left = torch.where(fresh, 0, left)
    total = torch.zeros_like(braking[:, 0, 0])
    for substep in range(force.shape[2] - 1, -1, -1):
        contact = loaded[:, :, substep]
        left = torch.where(contact & (air >= min_air_steps), window_steps, left)
        total += (braking[:, :, substep] * (left > 0) * contact).sum(dim=1)
        left = (left - 1).clamp_min(0)
        air = torch.where(contact, 0, (air + 1).clamp_max(min_air_steps))
    env._xt_front_air_steps = air
    env._xt_front_landing_steps = left
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    sprint = ((cmd_x - 5.0) / 2.0).clamp(0.0, 1.0)
    return total / (force.shape[2] * force_ref) * sprint


def _wheel_contact_force_mag(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Per-wheel net contact-force magnitude ``|F_i|`` [B, N], current step.

    The sensor is built ``reduce="netforce"``/``num_slots=1`` against the
    terrain body, so each slot is ONE wheel's net force against the ground and
    a wheel out of contact reads exactly 0.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force  # [B, N, 3] world, current step
    assert force is not None
    return torch.norm(force, dim=-1)  # [B, N]


def ground_reaction_force_when_moving(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    reference_force: float = 0.0,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``moving * sum(max(0, |F_i| - reference_force)^2)`` -- price OVERLOAD, not load.

    EXCESS, not level. The four wheels must together carry ``mg``, and for a fixed
    total the sum of raw ``|F_i|^2`` is already minimised by even four-wheel
    contact, so that form evaluated to a near-constant ``(mg)^2/4`` -- measured
    ~-0.28/step unloaded and ~-0.62/step at the +10 kg payload ceiling, against
    ``base_height``'s -0.025 mean. That is a survival tax on being supported at
    all, worst for exactly the heavy-payload envs the term was added to help, and
    its only real gradient was "unload the wheels".

    Subtracting a per-wheel ``reference_force`` makes ordinary supported rolling
    score exactly 0, so only genuine overload registers: sustained hard loading
    after a touchdown, a wheel wedged against a riser face, or a wheel pressed
    hard under a heavier payload while climbing. That makes this a companion to
    :func:`soft_landing` (the touchdown SPIKE) rather than a
    tax on the stance phase between touchdowns.

    Gated to ``||cmd|| > command_threshold`` -- the same MOVING envelope
    ``soft_landing`` uses.

    ``reference_force`` should be the per-wheel STATIC share at the payload
    CEILING, not at the nominal mass, so no env pays merely for standing up; a
    lighter env then gets extra headroom before the term bites, which is the
    conservative direction. FLAGGED, not fixed: the payload-invariant form would
    derive it per env from that env's randomized total mass.

    ``max_excess`` clamps the excess before squaring.
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    excess = (force_mag - reference_force).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    penalty = torch.sum(torch.square(excess), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm > command_threshold).float() * penalty


def termination_penalty(
    env: ManagerBasedRlEnv,
    command_name: str | None = None,
    fast_gain: float = 0.0,
    fast_start: float = 3.3,
    fast_full: float = 9.5,
    by_reached_speed: bool = False,
    reached_lead: float = 0.0,
    speed_window_s: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """1 on a FAILURE termination (tilt, trunk contact, self-collision,
    divergence), 0 on time-out. Weight it negative.

    ``by_reached_speed`` (changelog 23-24, research note P6): the ramp reads
    ``min(intended |c_x|, v_avg + reached_lead)`` instead of the command
    alone, ``v_avg`` a ``speed_window_s`` running average of the forward body
    speed, reset at the start of each episode. A robot commanded 9.5 but
    cruising at 5.8 pays a fall at the 5.8 price, not the 9.5 one: the income
    a fall forfeits scales with the speed actually reached, and pricing it by
    the command over-priced exactly the gait exploration top speed needs.
    The average (not the speed at the terminating step) because a tumbling
    body reads nonsense speeds. This function runs every step, so it keeps
    the average current; the reset happens after the reward is taken.

    Without it a termination only costs the return the robot would have earned
    afterwards, so in any state whose expected future return is negative,
    falling over is the optimal action. That is exactly what the zero-command
    flip exploited.

    ``fast_gain``: the penalty is multiplied by ``1 + fast_gain * ramp`` with
    ``ramp`` the forward command going from ``fast_start`` to ``fast_full``.
    A fixed penalty shrinks relative to the income as the speed terms grow: 6
    is 0.9 s of income at a 1 m/s command and 0.3 s at 8 m/s, so with the 2 s
    discount horizon one more m/s was worth a fall every 13 s (changelog 17).
    The ranked table needs zero falls, so a fall at speed has to cost more
    than a fall at walking pace. Unchanged at or below ``fast_start``.
    """
    term = env.termination_manager.terminated.float()
    if command_name is None or fast_gain == 0.0:
        return term
    if not by_reached_speed:
        return term * (1.0 + fast_gain * _speed_ramp(env, command_name, fast_start, fast_full))
    asset: Entity = env.scene[asset_cfg.name]
    v_fwd = torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 0], nan=0.0).clamp(min=0.0)
    alpha = min(float(env.step_dt) / max(float(speed_window_s), 1e-3), 1.0)
    avg = getattr(env, "_xt_fall_vavg", None)
    if avg is None or avg.shape != v_fwd.shape:
        avg = v_fwd.clone()
    else:
        fresh = env.episode_length_buf <= 1
        avg = torch.where(fresh, v_fwd, (1.0 - alpha) * avg + alpha * v_fwd)
    env._xt_fall_vavg = avg.detach()
    eff = torch.minimum(_intent_cx(env, command_name), avg + reached_lead)
    ramp = ((eff - fast_start) / max(fast_full - fast_start, 1e-6)).clamp(0.0, 1.0)
    return term * (1.0 + fast_gain * ramp)


def stance_height_deficit(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    target_height: float,
    height_sensor_name: str | None = None,
    max_error: float = 0.10,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Base height BELOW ``target_height`` [m], only while a wheel is loaded
    and only at fast commands (changelog 24). Penalty, weight negative.

    Linear, so a few cm cost something noticeable; one-sided, so riding
    higher is free; stance-only, so bouncing higher in flight cannot pay it.
    Why: research_notes/top_speed_math.md §3 -- a stance centred under the
    hip is infeasible at param6's height (knee lever too long, > 80 N.m) and
    best ~2 cm taller. Terrain-relative through ``height_sensor_name``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    height = (_base_clearance(env, height_sensor_name, asset)
              if height_sensor_name else asset.data.root_link_pos_w[:, 2])
    deficit = (target_height - height).clamp(0.0, max_error)
    found = env.scene[sensor_name].data.found
    stance = (found.reshape(found.shape[0], -1)[:, :4] > 0).any(dim=1).float()
    return deficit * stance * _speed_ramp(env, command_name, fast_start, fast_full)


def joint_pos_limit_margin(
    env: ManagerBasedRlEnv,
    margin: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Sum over joints of how far [rad] each is past ``margin`` inside its
    hard limit (changelog 24). Penalty, weight negative; linear.

    param6's rear knees go 74 mrad PAST the straight-knee stop (-0.86 rad)
    in 12-14 % of the evaluator run (swing, never stance), i.e. they hit the
    hard stop every stride; a taller stance moves the knee toward that stop.
    Tao et al. 2026 (arXiv:2609.13289, Table I) price limits at -10.
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    lo = lim[..., 0] + margin
    hi = lim[..., 1] - margin
    return ((lo - q).clamp(min=0.0) + (q - hi).clamp(min=0.0)).sum(dim=1)


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=1)


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """L2 leg-pose deviation that scales differently while running vs standing.

    Moving (cmd or body vel above threshold) pays ``||q − q_default||``; standing
    pays ``stand_still_scale ×`` that, so idle poses get an extra pull-back to
    default. Scaled by uprightness (``clamp(−g_z, 0, 0.7)/0.7``) so a fallen
    robot isn't pose-penalized.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    velocity_threshold: float = 0.1,
    upright_gravity_z: float = -0.94,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pose-error penalty when commanded-still AND measured-still AND upright."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    pose_error = torch.sum(
        torch.abs(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    meas_norm = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) + torch.abs(
        asset.data.root_link_ang_vel_b[:, 2]
    )
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    return pose_error * (
        (cmd_norm < command_threshold) & (meas_norm < velocity_threshold) & upright
    )


def no_command_base_velocity(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    wheel_asset_cfg: SceneEntityCfg | None = None,
    max_lin_vel: float | None = None,
    max_ang_vel: float | None = None,
    max_wheel_vel: float | None = None,
) -> torch.Tensor:
    """Penalise residual base motion when commanded to stand still.

    The exp tracking kernels saturate — a slow creep at zero command still
    scores near-max reward — so on a WHEELED robot nothing pins the wheels to a
    dead stop. This is the missing linear penalty: ``||v_xy||^2 + w_z^2`` in the
    base frame, masked to the no-command envelope, giving a gradient all the way
    to zero that the saturating exp reward does not.

    If ``wheel_asset_cfg`` is given, the wheel joints' velocity magnitude is
    added under the same gate — wheel velocity is well-defined even though a
    wheel's *position* drifts unbounded (why the pose-based ``stand_still``
    excludes the wheels).

    THE CLAMPS bound the spikiest term in the set: an unbounded sum of squared
    velocities dominated by the wheel slice (a free-spinning wheel reaches
    ~59 rad/s = 5.1 m/s at the 0.086 m radius, so four give ``4 * 59^2 = 13924``,
    i.e. -139 in a single step at the -1e-2 weight). Measured mean -0.0008
    against a -0.3238 worst, a 403x ratio. Beyond a modest creep the extra
    magnitude carries no usable gradient. Each component is clamped
    independently before squaring; ``None`` leaves that component unbounded.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()

    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    w_z = asset.data.root_link_ang_vel_b[:, 2]
    if max_lin_vel is not None:
        v_xy = torch.clamp(v_xy, -max_lin_vel, max_lin_vel)
    if max_ang_vel is not None:
        w_z = torch.clamp(w_z, -max_ang_vel, max_ang_vel)

    penalty = torch.sum(torch.square(v_xy), dim=1) + torch.square(w_z)

    if wheel_asset_cfg is not None:
        wheel_asset: Entity = env.scene[wheel_asset_cfg.name]
        wheel_vel = wheel_asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        if max_wheel_vel is not None:
            wheel_vel = torch.clamp(wheel_vel, -max_wheel_vel, max_wheel_vel)
        penalty = penalty + torch.sum(torch.square(wheel_vel), dim=1)

    return no_command * penalty


class feet_nominal_position:
    """Reward feet held near their NOMINAL stance position in the base frame.

    The nominal is not a hand-typed table: it is read once, on the first call, by
    running forward kinematics on the entity's own ``init_state`` keyframe (the
    same default pose the action offsets are relative to) and expressing each
    site in the ROOT-BODY frame, so it tracks any ``INIT_STATE`` change
    automatically.

    Measured in the BASE frame, so the term is invariant to position and heading,
    and on a slope it asks for the stance the base is tilted into rather than a
    world-horizontal one. Default is the horizontal (xy) components only: the
    vertical offset is ride height, which the base-height term already prices. Set ``use_z=True`` to pin the full 3-D offset.

    An exp kernel on the per-foot distance, averaged over feet, so the term is
    BOUNDED in [0, 1] and is meant to run at a POSITIVE weight. A ``deadband``
    zeroes the distance inside a radius, so ordinary stepping and the lateral
    excursions a turn needs cost nothing and only a persistently splayed or
    tucked stance is priced. With ``deadband=0`` the term charges every swing
    phase and competes directly with locomotion -- keep the deadband at or above
    the stride the gait actually needs.

    Args:
      asset_cfg: must carry ``site_names`` for the foot/axle sites.
      std: exp kernel width [m] on the post-deadband distance.
      deadband: distance inside which a foot scores exactly 1.0 [m].
      use_z: measure the full 3-D offset instead of xy only.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._nominal_b: torch.Tensor | None = None

    def _resolve_nominal(
        self, env: ManagerBasedRlEnv, asset: Entity, site_ids: list[int]
    ) -> torch.Tensor:
        """Site offsets at the default joint pose, in the root frame.

        Runs FK on the SIM's own host-side ``mj_model`` rather than recompiling
        the entity spec: once the entity is attached to the scene,
        ``spec.compile()`` raises and ``spec.copy()`` is not a safe way out.
        Working off the live model also guarantees the nominal is the pose the
        running sim actually uses.

        The scratch ``MjData`` is thrown away, so this never touches sim state.
        The root free joint is placed at the origin with identity orientation,
        which makes the world frame the root frame and drops the rotation.
        """
        import mujoco
        import numpy as np

        model = env.sim.mj_model
        data = mujoco.MjData(model)
        idx = asset.indexing

        qpos = np.array(model.qpos0)
        free_adr = idx.free_joint_q_adr.detach().cpu().numpy()
        if free_adr.size:
            qpos[free_adr] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        joint_adr = idx.joint_q_adr.detach().cpu().numpy()
        default = asset.data.default_joint_pos[0].detach().cpu().numpy()
        assert joint_adr.shape[0] == default.shape[0], (
            f"{joint_adr.shape[0]} joint qpos addresses vs {default.shape[0]} "
            "default joint positions"
        )
        qpos[joint_adr] = default

        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)

        # ``site_ids`` are ENTITY-LOCAL (resolved against ``asset.site_names``);
        # map them through the entity's indexing to global model ids.
        global_sites = idx.site_ids.detach().cpu().numpy()
        root_pos = np.array(data.xpos[idx.root_body_id])
        offsets = np.stack(
            [np.array(data.site_xpos[global_sites[sid]]) - root_pos for sid in site_ids]
        )
        return torch.tensor(
            offsets, dtype=torch.float32, device=asset.data.site_pos_w.device
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        std: float = 0.10,
        deadband: float = 0.05,
        use_z: bool = False,
    ) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply_inverse

        asset: Entity = env.scene[asset_cfg.name]
        site_ids = asset_cfg.site_ids
        assert isinstance(site_ids, list) and site_ids, (
            "feet_nominal_position needs explicit site_names on asset_cfg"
        )

        if self._nominal_b is None:
            self._nominal_b = self._resolve_nominal(env, asset, list(site_ids))

        # [B, N, 3] site offsets from the base, rotated into the base frame.
        rel_w = asset.data.site_pos_w[:, site_ids] - asset.data.root_link_pos_w[
            :, None, :
        ]
        quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(site_ids), 4)
        rel_b = quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view_as(
            rel_w
        )

        err = rel_b - self._nominal_b[None]
        if not use_z:
            err = err[..., :2]
        dist = (torch.norm(err, dim=-1) - deadband).clamp(min=0.0)
        return torch.exp(-torch.square(dist) / (std * std)).mean(dim=1)


# ===========================================================================
# 6. Leg clearance & high-speed bounding (above the wheel ceiling)
# ===========================================================================


def _axle_pos_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle sites in the base frame, ``[B, 4, 3]`` in ``asset_cfg.site_ids`` order
    (FL, FR, RL, RR)."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    p = asset.data.site_pos_w[:, asset_cfg.site_ids]
    rel = p - asset.data.root_link_pos_w[:, None, :]
    q = asset.data.root_link_quat_w[:, None, :].expand(-1, p.shape[1], -1)
    return quat_apply_inverse(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(p.shape)


def stance_axle_placement(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    hip_x: tuple[float, float, float, float] = (0.2235, 0.2235, -0.2235, -0.2235),
    target: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    deadband: float = 0.08,
    scale: float = 0.05,
    max_excess: float = 2.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    target_start: tuple[float, float, float, float] | None = None,
    ramp_steps: int = 0,
) -> torch.Tensor:
    """Fore-aft placement of each LOADED wheel's axle relative to its hip
    pitch axis, base frame (changelog 23). Penalty, weight negative.

    ``target_start`` + ``ramp_steps`` (changelog 24): the target moves
    linearly from ``target_start`` to ``target`` over the first
    ``ramp_steps`` env steps of the run (``env.common_step_counter``, which
    restarts at 0 on a warm start). Centring param6's rear stance needs the
    mean rear thigh angle to move 0.96 -> 0.65 rad = 1.24 action units
    (scale 0.25), 2.3 x the policy's thigh std (0.51-0.56): too far for
    exploration noise to find in one jump. A ramp in ~1-sigma steps keeps
    every intermediate target one noise-width from the current gait.

    ``mean over wheels of contact * ((|x_axle - x_hip - target| - deadband)+ / scale)^2``
    (clamped at ``max_excess^2``), gated by the fast-command ramp and by
    actually running near the command (as ``diagonal_gait``).

    Why (research_notes/top_speed_math.md §2): in stance the axle must stay
    on the ground, so ``Jz . qdot = body bob``. With the axle BEHIND the hip
    (param6 rear: x = -0.04 -> -0.16 m) every rad/s of thigh sweep lifts the
    axle by ``Jz1`` = 7-10 cm/rad, which the knee must cancel by extending
    ``kappa = -Jz1/Jz2`` ~ 0.7 rad/s per thigh rad/s while it holds 400 N:
    the rear knee sits on its DC curve (91-98 % of stance) and caps the rear
    thigh at 26-34 % of its no-load speed. Centred under the hip, ``Jz1`` ~ 0
    over the stroke, the knee no longer has to extend under load and the
    thigh can sweep up to its own DC limit. ``deadband`` is half the stance
    stroke, so a stroke centred on ``target`` costs nothing.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0).float()
    ax = _axle_pos_b(env, asset_cfg)[..., 0]
    tgt = torch.tensor(target, device=ax.device)
    if target_start is not None and ramp_steps > 0:
        frac = min(float(getattr(env, "common_step_counter", 0)) / float(ramp_steps), 1.0)
        tgt = torch.tensor(target_start, device=ax.device) * (1.0 - frac) + tgt * frac
    off = ax - torch.tensor(hip_x, device=ax.device) - tgt
    excess = ((off.abs() - deadband).clamp(min=0.0) / scale).clamp(max=max_excess)
    cost = (torch.square(excess) * contact).mean(dim=1)
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x) >= need).float()
    return cost * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def leg_clearance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    min_fore_aft: float = 0.24,
    min_lateral: float = 0.16,
) -> torch.Tensor:
    """Squared shortfall of wheel-to-wheel spacing below a safe clearance.

    Pairs checked: FL-RL and FR-RR (same side, fore-aft: the wheels meet
    when the legs are folded together, wheel diameter 0.172 m), and FL-FR /
    RL-RR (lateral: hips abducted inward cross the wheels, tread 0.054 m).
    The penalty grows smoothly BEFORE contact, so gathering the legs for a
    bound stays legal down to the clearance and only collapsing past it costs.
    Self-collision is also enabled physically (``dhav1w_constants.py``); this
    term is the gradient that keeps the policy away from it.
    """
    ax = _axle_pos_b(env, asset_cfg)
    fore_aft = torch.stack([
        torch.norm(ax[:, 0, [0, 2]] - ax[:, 2, [0, 2]], dim=1),
        torch.norm(ax[:, 1, [0, 2]] - ax[:, 3, [0, 2]], dim=1),
    ], dim=1)
    lateral = torch.stack([
        (ax[:, 0, 1] - ax[:, 1, 1]),
        (ax[:, 2, 1] - ax[:, 3, 1]),
    ], dim=1)
    short = torch.clamp(min_fore_aft - fore_aft, min=0.0).square().sum(dim=1)
    short = short + torch.clamp(min_lateral - lateral, min=0.0).square().sum(dim=1)
    return short


def brake_quality(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    pose_command_name: str = "base_pose",
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    allow: float = 0.05,
    scale: float = 0.05,
    max_excess: float = 4.0,
    rate_gain: float = 0.5,
    a_max: float = 4.0,
    a_scale: float = 2.0,
    a_gain: float = 1.0,
    a_tau: float = 0.1,
    gap_start: float = 0.5,
    gap_full: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 51: smooth braking. Penalty, active only while SLOWING DOWN.

        gate = clamp((v_x - target_x - gap_start) / (gap_full - gap_start), 0, 1)
        nose = clamp((nose_down - pitch_cmd - sin(allow)) / scale, 0, max_excess)
        decel = EMA_{a_tau}( -dv_x/dt )
        r = gate * (nose^2 + rate_gain * relu(w_y)^2
                    + a_gain * clamp((decel - a_max) / a_scale, 0, max_excess)^2)

    The mirror of :func:`start_nose_dive`: braking pitches the nose down and
    loads the front legs; review meet: "Avoid nosedive at high acceleration:
    if an obstacle appears, the front hits the ground" and "Sudden,
    unexpected motion ... is not acceptable". The deceleration hinge keeps a
    stop from 9 m/s to about ``a_max`` (4 m/s^2: ~2.3 s), a firm but smooth
    braking curve; below it only the nose-down part can pay. The target is
    the ACS-aware intent (:func:`_intent_cx`), so an ACS env, whose delivered
    command trails the robot by ``dv``, is still recognised as braking. The
    gate closes by itself when the robot reaches the target, so steady
    running never pays.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cx = _intent_cx(env, twist_command_name)
    vx = torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 0], nan=0.0)
    gate = ((vx - cx - float(gap_start)) / max(float(gap_full) - float(gap_start), 1e-6)).clamp(0.0, 1.0)
    dt = float(env.step_dt)
    prev = getattr(env, "_xt_brake_prev_vx", None)
    acc = getattr(env, "_xt_brake_decel", None)
    if prev is None or prev.shape != vx.shape:
        prev = vx.clone(); acc = torch.zeros_like(vx)
    fresh = env.episode_length_buf <= 1
    raw = torch.where(fresh, torch.zeros_like(vx), (prev - vx) / dt)
    alpha = min(dt / max(float(a_tau), 1e-6), 1.0)
    acc = torch.where(fresh, torch.zeros_like(acc), acc + alpha * (raw - acc))
    env._xt_brake_prev_vx = vx.clone()
    env._xt_brake_decel = acc
    nose = _nose_down_excess(env, asset, pose_command_name, sensor_names, allow, scale, max_excess)
    rate = asset.data.root_link_ang_vel_b[:, 1].clamp(min=0.0)
    hard = ((acc - float(a_max)) / max(float(a_scale), 1e-6)).clamp(0.0, float(max_excess))
    r = torch.square(nose) + float(rate_gain) * torch.square(rate) + float(a_gain) * torch.square(hard)
    return torch.nan_to_num(r * gate, nan=0.0)


def leg_safe_distance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    contact_dist: float = 0.054,
    safe_dist: float = 0.25,
) -> torch.Tensor:
    """Pays keeping the two FRONT wheels apart sideways. ``0..1``, weight
    positive.

    ``d`` is the left-minus-right lateral (base-frame y) distance between the
    FL and FR axles. The term pays
    ``clamp((d - contact_dist) / (safe_dist - contact_dist), 0, 1)``: 1 at or
    beyond ``safe_dist``, falling linearly to 0 where the wheels would touch
    (``contact_dist`` = wheel tread width). ``d`` is signed, so legs that have
    crossed read negative and earn 0.

    Positive twin of the lateral half of :func:`leg_clearance`, which is a
    penalty that only starts at 0.16 m. This one starts earlier (0.25 m) and
    is linear, so the policy feels the front legs closing on each other before
    the penalty bites. The default stance is about 0.39 m apart, so standing
    and rolling earn the full 1 and nothing changes there.
    ``asset_cfg.site_ids`` must be the axle sites in (FL, FR, RL, RR) order.
    """
    ax = _axle_pos_b(env, asset_cfg)
    d = ax[:, 0, 1] - ax[:, 1, 1]
    return ((d - contact_dist) / max(safe_dist - contact_dist, 1e-6)).clamp(0.0, 1.0)


def bound_pair_sync(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
) -> torch.Tensor:
    """Left/right mismatch of the front pair and of the rear pair, active only
    at high forward command.

    A dog's bound moves the two front legs together and the two rear legs
    together. ``asset_cfg.joint_ids`` must be the 8 thigh/calf joints ordered
    (FL_thigh, FL_calf, FR_thigh, FR_calf, RL_thigh, RL_calf, RR_thigh,
    RR_calf). Weight negative. 0 below ``fast_start``: rolling is untouched.
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    mis = (q[:, 0:2] - q[:, 2:4]).square().sum(dim=1) + (q[:, 4:6] - q[:, 6:8]).square().sum(dim=1)
    return mis * _speed_ramp(env, command_name, fast_start, fast_full)


def bound_phase(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays the two phases of a bound: rear pair pushing while the front pair
    swings forward in the air, then the reverse.

    ``1`` when (both front wheels airborne AND both rear wheels in contact) or
    (both rear airborne AND both front in contact), scaled by the high-speed
    ramp. This is the "gather, then shoot the legs outward" stride: the stance
    pair drives the body forward while the other pair reaches. Paid only while
    the robot is actually moving at ``min_progress`` x the command, so hopping
    in place earns nothing. Wheel order in the sensor: FL, FR, RL, RR.

    ``min_speed`` caps that gate at an absolute speed: the robot must move at
    ``min(min_progress * |cmd|, min_speed)``. Without it the gate is
    unreachable exactly where the term is meant to act -- at a 4.0 m/s command
    it demands 3.6 m/s, but rolling tops out at ~3.09 m/s in sim (wheel torque
    fully saturated at 38.35 rad/s), so a policy that only rolls never sees
    this reward and never gets a gradient toward bounding. Set it just below
    the measured rolling ceiling.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0)
    front_air = ~contact[:, 0] & ~contact[:, 1]
    rear_air = ~contact[:, 2] & ~contact[:, 3]
    front_st = contact[:, 0] & contact[:, 1]
    rear_st = contact[:, 2] & contact[:, 3]
    phase = ((front_air & rear_st) | (rear_air & front_st)).float()
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
              >= need).float()
    return phase * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def diagonal_gait(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays the two support phases of a trot: one DIAGONAL wheel pair on the
    ground while the other pair is in the air. ``0..1``, weight positive.

    ``1`` when (FL and RR in contact, FR and RL airborne) or the reverse,
    scaled by the high-speed ramp and gated on actually moving, exactly like
    :func:`bound_phase`. Wheel order in the sensor: FL, FR, RL, RR.

    Why a trot and not a bound. Above the wheel ceiling this robot settles
    into a flying trot by itself (measured on the 5.6 m/s policy at a 7 m/s
    command: 3.6 Hz, diagonal pairs within 0.02 of a stride of each other,
    left/right half a stride apart, duty factor 0.19), and ``bound_phase``
    never paid (0.001 per step) while ``bound_pair_sync`` taxed the gait that
    did work. Shin et al. 2023 (KAIST Hound, 6.5 m/s) pay the same diagonal
    contact pattern: it loads the four legs evenly, so no single motor
    saturates first, and the two support forces cancel in roll and pitch, so
    the trunk stays level. It also pays time ON the ground, and a longer
    stance is what the physics wants here: the load per stance wheel is
    ``m g / (4 x duty)``, and both the knee torque and the wheel's rolling
    resistance (0.01 m x load) are proportional to it.

    Kept small next to the speed terms: it is a prior, and a faster gait that
    is not a trot still wins.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0)
    a_st = contact[:, 0] & contact[:, 3]
    b_st = contact[:, 1] & contact[:, 2]
    a_air = ~contact[:, 0] & ~contact[:, 3]
    b_air = ~contact[:, 1] & ~contact[:, 2]
    phase = ((a_st & b_air) | (b_st & a_air)).float()
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
              >= need).float()
    return phase * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def thigh_stance_power(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    p_ref: float = 190.0,
    leg_weights: tuple[float, float, float, float] = (0.5, 0.5, 1.0, 1.0),
    sweep_sign: float = 1.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays the THIGH for driving the stance sweep. ``0..1``, weight positive.

    Per leg ``i`` (order FL, FR, RL, RR, both in the contact sensor and in
    ``asset_cfg.joint_names``, which must be given with ``preserve_order``)::

        p_i = clamp(tau_i * w_i, 0) / p_ref   if  sweep_sign * w_i > 0, else 0
        r   = sum_i lw_i * contact_i * min(p_i, 1) / sum_i lw_i

    times the fast-command ramp and the same "actually moving" gate as
    :func:`diagonal_gait`. Exactly 0 at or below ``fast_start``.

    Why (measured, model_11099 in the evaluator at a 9 m/s command): the
    knees run at 92-109 % of their no-load speed and sit on their torque-speed
    curve ~50 % of the time, the wheels are on theirs 77 % of the time, and
    the REAR THIGHS use 34-40 % of their speed range and never touch their
    curve. The thigh has twice the knee's no-load speed and each rad/s of
    thigh sweep moves the axle 0.471 m/s, so it is the joint with the
    headroom. ``sweep_sign`` +1: a positive thigh velocity moves the axle
    BACKWARD relative to the base (checked on xmls/dhav1w.xml), i.e. it
    propels the body in stance.

    Positive mechanical power, not just speed, so the thigh has to carry the
    load of the stroke (which is what takes it off the knee), and only in
    stance with a backward sweep, so neither the swing return nor a stance
    leg braking the body is paid. ``p_ref`` 190 W is the thigh motor's peak
    power on its DC curve (sat x w_nl / 4 = 40 x 19.03 / 4). Rear legs carry
    double weight: in a trot they are the ones still unused.

    Watch for co-contraction farming (thigh doing positive work into a
    braking knee): the knee reserve terms stay mostly on at speed for that
    reason. If ``Episode_Reward/thigh_stance_power`` climbs while speed does
    not, lower the weight.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0).float()
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    sweeping = (w * float(sweep_sign)) > 0.0
    power = torch.where(sweeping, (tau * w).clamp(min=0.0), torch.zeros_like(w))
    p = (power / max(float(p_ref), 1e-6)).clamp(max=1.0)
    lw = torch.tensor(leg_weights, device=p.device, dtype=p.dtype)
    r = (p * contact * lw).sum(dim=1) / lw.sum().clamp(min=1e-6)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
              >= need).float()
    return r * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def thigh_knee_propulsion(
    env: ManagerBasedRlEnv,
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    power_ref: float = 200.0,
    traction_ratio: float = 0.20,
    load_threshold: float = 30.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward applied thigh and knee power on wheels producing forward traction.

    Joints are ordered (thigh, calf) for each wheel in the contact sensor's
    order. Capping each joint's contribution spreads the incentive across
    all eight motors. Force history captures short stances at the policy rate.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    contacts = sensor.data
    force = contacts.force_history
    if force is None:
        force = contacts.force.unsqueeze(2)

    heading = asset.data.heading_w
    forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
    # The sensor reports force exerted by the primary wheel on the terrain.
    forward_force = -(force[..., :2] * forward[:, None, None, :]).sum(dim=-1)
    normal_load = (-force[..., 2]).clamp_min(0.0)
    traction = forward_force / (traction_ratio * normal_load.clamp_min(load_threshold))
    traction = (traction.clamp(0.0, 1.0) * (normal_load > load_threshold)).mean(dim=2)

    joints = asset_cfg.joint_ids
    power = asset.data.qfrc_actuator[:, joints] * asset.data.joint_vel[:, joints]
    power = (power / power_ref).clamp(0.0, 1.0).reshape(*traction.shape, 2)
    command = env.command_manager.get_command(command_name)
    progressing = (asset.data.root_link_lin_vel_b[:, 0] > 4.5) & (command[:, 0] > 4.5)
    return ((power.mean(dim=-1) * traction).mean(dim=1) * progressing
            * _speed_ramp(env, command_name, 5.0, 7.0))


def stance_dwell(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    t_min: float = 0.04,
    t_max: float = 0.08,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
) -> torch.Tensor:
    """Pays each wheel liftoff for the length of the stance that just ended.

    Per liftoff: ``clamp((min(t, t_max) - t_min) / (t_max - t_min), -1, 1)``
    with ``t`` the contact time of that stance, summed over wheels, divided by
    ``step_dt`` (so the weight is a price per liftoff), times the fast-command
    ramp. Exactly 0 at or below ``fast_start`` and for a wheel that never
    lifts (rolling).

    Why (changelog 25, boba/model_9999 in the evaluator, 9 m/s command): the
    stance lasts 31-34 ms, i.e. 1.6 policy ticks at 50 Hz. The thigh pushes
    (+15..+28 N.m) in the first third, then brakes (-13..-19 N.m) in the last
    third while the wheel still carries 220-300 N: the policy must switch to
    the swing target one tick early because it cannot see the liftoff coming
    inside a 20 ms tick. A stance of 3-4 ticks (60-80 ms) leaves room to push
    through to liftoff. Neither the thigh (35 % of no-load, on its DC curve
    4-10 % of stance) nor the knee (16-39 % on curve) is saturated, so the
    motors have the headroom for a longer, stronger stroke.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    lifted = sensor.compute_first_air(env.step_dt).float()
    t = sensor.data.last_contact_time
    assert t is not None
    span = max(float(t_max) - float(t_min), 1e-6)
    pay = ((t.clamp(max=float(t_max)) - float(t_min)) / span).clamp(min=-1.0)
    r = (pay * lifted).sum(dim=1) / env.step_dt
    return r * _speed_ramp(env, command_name, fast_start, fast_full)


def thigh_stance_braking(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    load_threshold: float = 50.0,
    p_ref: float = 100.0,
    sweep_sign: float = 1.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Negative thigh power while the wheel is loaded and sweeping backward.

    Per leg (FL, FR, RL, RR in both the contact sensor and
    ``asset_cfg.joint_names``, given with ``preserve_order``)::

        b_i = clamp(-tau_i * w_i, 0) / p_ref   if loaded_i and sweep_sign*w_i > 0
        r   = sum_i min(b_i, 1)

    times the fast-command ramp. Weight negative. A loaded leg whose thigh
    torque opposes its own backward sweep pushes the ground forward, i.e.
    brakes the body. Measured on boba/model_9999: ~100 W of it in the last
    third of every stance (see :func:`stance_dwell`). Swing return after
    liftoff is not charged (the wheel is unloaded). ``p_ref`` 100 W is that
    measured level, so today's gait reads ~1 per leg while it brakes.
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    loaded = (force_mag > float(load_threshold)).float()
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    sweeping = ((w * float(sweep_sign)) > 0.0).float()
    brake = (-(tau * w)).clamp(min=0.0) / max(float(p_ref), 1e-6)
    r = (brake.clamp(max=1.0) * sweeping * loaded).sum(dim=1)
    return r * _speed_ramp(env, command_name, fast_start, fast_full)


def gait_schedule(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    freq: float,
    offsets: tuple[float, float, float, float],
    duty: float = 0.22,
    kappa: float = 0.03,
    load_threshold: float = 30.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays wheel loading that follows the gait clock (changelog 26).

    Phase per wheel ``p_i = frac(f t + offset_i)``, t = time since reset (the
    same clock the actor sees as ``gait_clock``). Desired stance on
    ``[0, duty)``, smoothed with a normal CDF of width ``kappa`` (Walk These
    Ways, Margolis & Agrawal 2022)::

        C_i = Phi(p_i) (1 - Phi(p_i - duty)) + Phi(p_i - 1) (1 - Phi(p_i - 1 - duty))
        r   = mean_i [ C_i L_i / duty  -  (1 - C_i) L_i / (1 - duty) ]

    with ``L_i`` = wheel loaded (> ``load_threshold`` N). Normalised so a
    gait that follows the schedule scores 1, while rolling on four wheels, flying, or
    any loading unrelated to the clock scores 0. Fast commands only and only
    while actually moving (same gate as :func:`diagonal_gait`), so rolling
    below ``fast_start`` is untouched.

    Why: boba/model_9999 runs 31-34 ms stances (1.6 ticks at 50 Hz) at
    ~4.6 Hz and brakes with the thigh at the end of each (changelog 25). The
    clock sets stance length and stride rate directly (duty 0.22 at 3 Hz =
    73 ms = 3.7 ticks) instead of hoping PPO leaves that gait on its own.
    """
    t = env.episode_length_buf.to(torch.float32) * float(env.step_dt)
    off = torch.tensor(offsets, device=t.device, dtype=t.dtype)
    p = torch.frac(t.unsqueeze(1) * float(freq) + off.unsqueeze(0))
    k = max(float(kappa), 1e-4)
    phi = lambda x: 0.5 * (1.0 + torch.erf(x / (k * 1.4142135623730951)))  # noqa: E731
    d = float(duty)
    c = phi(p) * (1.0 - phi(p - d)) + phi(p - 1.0) * (1.0 - phi(p - 1.0 - d))
    loaded = (_wheel_contact_force_mag(env, sensor_name) > float(load_threshold)).float()
    r = (c * loaded / d - (1.0 - c) * loaded / (1.0 - d)).mean(dim=1)
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x) >= need).float()
    return r * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def pair_load_share(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3)),
    load_threshold: float = 30.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    min_progress: float = 0.9,
    min_speed: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays two wheels of a pair sharing the load (changelog 31). Weight positive.

    For each pair (a, b) of wheels (sensor order FL, FR, RL, RR) with at least
    one wheel loaded above ``load_threshold``::

        s = 2 * min(F_a, F_b) / max(F_a, F_b) - 1

    +1 when both wheels carry the same load, -1 when one wheel carries it
    alone, 0 for a pair in the air. Mean over the pairs. Bound pairs are
    ((FL, FR), (RL, RR)), trot pairs ((FL, RR), (FR, RL)).

    Why (pipeline 20261119_2150, ROB at a 9 m/s command): one wheel carries
    the robot 37 % of the time and two wheels only 12 %, each stance loads one
    wheel with ~380 N, and the calf / wheel motors sit on their torque limit
    70 / 76 % of the time. Two wheels landing together halve the load per leg,
    so each motor works further from its torque-speed limit. ``gait_schedule``
    pays timing against the clock, not load sharing, and earned ~0.005/s there.
    Gated like :func:`gait_schedule`: fast commands only, and only while
    actually moving.
    """
    force = _wheel_contact_force_mag(env, sensor_name)
    out = torch.zeros(force.shape[0], device=force.device, dtype=force.dtype)
    for a, b in pairs:
        fa, fb = force[:, a], force[:, b]
        hi = torch.maximum(fa, fb)
        lo = torch.minimum(fa, fb)
        on = (hi > float(load_threshold)).to(force.dtype)
        out = out + on * (2.0 * lo / hi.clamp(min=1e-6) - 1.0)
    out = out / max(len(pairs), 1)
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x) >= need).to(force.dtype)
    return out * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def _speed_progress(env, command_name: str, v_roll: float, ramp_width: float = 0.3,
                    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """Changelog 32. ``p = clamp((v - v_roll) / (|c_x| - v_roll), 0, 1)`` times a
    fade-in ``clamp((|c_x| - v_roll) / ramp_width, 0, 1)``.

    0 at or below the wheel-only rolling speed, 1 at the command, linear in
    between. Every gait-shaping term of changelog 32 is MULTIPLIED by it, so
    (a) rolling or standing can never earn them, and (b) for any fixed gait
    shape the term is non-decreasing in speed: it can never make a slower
    gait pay more than a faster one with the same shape.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v = asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
    gap = cmd_x.abs() - float(v_roll)
    p = ((v - float(v_roll)) / gap.clamp(min=ramp_width)).clamp(0.0, 1.0)
    return p * (gap / max(ramp_width, 1e-6)).clamp(0.0, 1.0)


def _wheel_loaded_substeps(env, sensor_name: str, load_threshold: float) -> torch.Tensor:
    """[B, 4, H] 1.0 where a wheel carried more than ``load_threshold`` N, for
    each PHYSICS substep of the last policy step (``force_history``,
    history_length = decimation = 4, i.e. every 5 ms). A 30 ms stance spans
    6 substeps, so nothing between two policy ticks is missed."""
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None, f"{sensor_name}: needs history_length > 0"
    return (fh[:, :4].norm(dim=-1) > float(load_threshold)).to(fh.dtype)


def gallop_lag(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3)),
    lag_lo: float = 0.010,
    lag_hi: float = 0.060,
    lag_fade: float = 0.110,
    pattern: str = "any",
    off_pattern_scale: float = 0.3,
    load_threshold: float = 30.0,
    fast_start: float = 5.0,
    fast_full: float = 7.0,
    min_air: float = 0.040,
    v_roll: float = 3.44,
) -> torch.Tensor:
    """Changelog 39: pays every GALLOP footfall: a wheel landing ``lag_lo`` to
    ``lag_hi`` s after the other wheel of its END pair (FL/FR front, RL/RR
    rear). Landing together (a bound) and landing half a stride apart (the
    flying trot of DYN/FREE: FR ~97 ms after FL) are not paid.

    ``pattern`` (cl 40) -- which side LEADS each pair (lands first):
      "any"         either order, transverse and rotary score the same
      "rotary"      the front pair is led by the OTHER side than the rear pair
                    (e.g. RL, RR, FR, FL: the footfalls go round the body)
      "transverse"  both pairs led by the SAME side (RL, RR, FL, FR)
    A footfall whose lead side does not fit the other pair's last lead side
    is paid ``off_pattern_scale`` (so any gallop still beats the trot, the
    wanted one most). Lead sides are remembered per env from the last paid
    footfall of each pair.

    Contact is checked on every physics substep (5 ms), so the lag is
    resolved finer than the 20 ms policy tick. One payment per pair per
    stride (the trailing wheel). Divided by ``step_dt``: the weight is the
    price per gallop footfall. Times the forward-command ramp.

    Shaping, so the flying trot (lag ~95 ms) is not a flat zero: 1.0 for
    lag_lo..lag_hi, falling linearly to 0 at ``lag_fade``; below lag_lo it
    rises linearly from 0 (a bound) to 1.
    
    Changelog 42 (rl13 exploit): only a REAL footfall counts -- the wheel was
    unloaded for at least ``min_air`` s before it landed (a swing), and the
    whole term is multiplied by :func:`_speed_progress` (0 at or below the
    wheel-only rolling speed ``v_roll``). rl13 (cl 41) rolled at 3.1 m/s with
    frozen legs while its wheel loads flickered across the 30 N threshold:
    ~165 "footfalls"/s (a real 5 Hz gallop makes ~10), so the reward paid
    for chatter and the policy never learned to run (speed cap stuck at
    4.35-5.1 m/s). Replayed on that motion the fixed term pays 0-0.13/s;
    on FREE's real running 6.16 vs 6.22 before.
    """
    loaded = _wheel_loaded_substeps(env, sensor_name, load_threshold)   # [B, 4, H]
    b_, n_leg, h_ = loaded.shape
    dev = loaded.device
    dt_sub = float(env.step_dt) / h_
    st = getattr(env, "_xt_gallop_state", None)
    if st is None or st[0].shape[0] != b_:
        st = (torch.ones(b_, n_leg, device=dev), torch.zeros(b_, n_leg, device=dev),
              torch.full((b_, len(pairs)), -1.0, device=dev), torch.zeros(b_, n_leg, device=dev))
    since, prev, lead_side, air = st
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    since = torch.where(fresh, torch.ones_like(since), since)
    prev = torch.where(fresh, torch.zeros_like(prev), prev)
    lead_side = torch.where(fresh, torch.full_like(lead_side, -1.0), lead_side)
    air = torch.where(fresh, torch.zeros_like(air), air)
    pay = torch.zeros(b_, device=dev)
    for h in range(h_):
        cur = loaded[:, :, h]
        # a real footfall: loaded now, unloaded for >= min_air before (cl 42)
        td = (cur > 0.5) & (prev < 0.5) & (air >= float(min_air))
        air = torch.where(cur > 0.5, torch.zeros_like(air), air + dt_sub)
        since = since + dt_sub
        for pi, (a, b) in enumerate(pairs):
            other = lead_side[:, 1 - pi] if len(pairs) == 2 else torch.full((b_,), -1.0, device=dev)
            for side, (lead, trail) in enumerate(((a, b), (b, a))):   # side 0 = a (left) leads
                lag = since[:, lead]
                w = torch.where(
                    lag < lag_lo, lag / max(lag_lo, 1e-6),
                    torch.where(lag <= lag_hi, torch.ones_like(lag),
                                ((lag_fade - lag) / max(lag_fade - lag_hi, 1e-6)).clamp(min=0.0)))
                ev = td[:, trail].float() * w
                if pattern == "rotary":
                    fit = (other < 0) | (other != float(side))
                elif pattern == "transverse":
                    fit = (other < 0) | (other == float(side))
                else:
                    fit = torch.ones_like(ev, dtype=torch.bool)
                pay = pay + ev * torch.where(fit, 1.0, float(off_pattern_scale))
                lead_side[:, pi] = torch.where(ev > 0, float(side), lead_side[:, pi])
        since = torch.where(td, torch.zeros_like(since), since)
        prev = cur
    env._xt_gallop_state = (since, prev, lead_side, air)
    return (pay / float(env.step_dt) * _speed_ramp(env, command_name, fast_start, fast_full)
            * _speed_progress(env, command_name, v_roll))


def gallop_lag_track(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3)),
    lag_start: float = 0.105,
    lag_goal: float = 0.035,
    lag_step: float = 0.005,
    sigma: float = 0.020,
    promote_score: float = 0.65,
    check_every: int = 1200,
    max_rel_err: float = 0.40,
    max_fall: float = 0.12,
    pattern: str = "rotary",
    off_pattern_scale: float = 0.5,
    lead_min: float = 0.3,
    load_threshold: float = 30.0,
    fast_start: float = 5.0,
    fast_full: float = 7.0,
    min_air: float = 0.040,
    v_roll: float = 3.44,
    stride_ref: float = 0.217,
) -> torch.Tensor:
    """Changelog 44: walk the flying trot INTO a gallop with a moving target.

    rl13/rl14 (cl 39-43) paid only footfalls 10-60 ms after the partner wheel
    of the same END pair (FL/FR, RL/RR). The trot they ran lands the partner
    ~100 ms later, where that window paid ~0: no gradient, the gallop never
    formed (GALLOP: front 103 ms / rear 99 ms after 20000 it). Here the pay
    per footfall is a Gaussian around a TARGET lag::

        w = exp(-0.5 ((lag - target) / sigma)^2)

    The target starts at the trot's own lag (``lag_start``, Manish ~104 ms),
    so the warm-started policy is paid from step one and always has a
    gradient, and it moves ``lag_step`` closer to ``lag_goal`` (a gallop:
    gallop B of cl 33 had 42 ms) each time the FLEET has caught up:

      every ``check_every`` policy steps, score = sum(w g) / sum(n g)
      (n = counted footfalls: per pair and stride only the SHORT gap,
      L <= T/2, so one per pair per stride; g = speed ramp x speed
      progress, i.e. only robots that actually run fast count). Promote when score >= ``promote_score``
      (~ the fleet within 10-12 ms of the target) AND the speed curriculum
      is healthy: ``_xt_speed_rel_err_x`` <= ``max_rel_err``,
      ``_xt_speed_fall_frac`` <= ``max_fall``. Never moves back.

    The target is ``env._xt_speed_gallop_target`` (the ``_xt_speed`` prefix
    puts it in every checkpoint's ``xt_curriculum``, so a resume continues
    and each checkpoint records the lag it was trained at; the pipeline's
    sweep reads it). ``pattern``/``off_pattern_scale`` as in
    :func:`gallop_lag`; the lead side only updates on footfalls paid at
    least ``lead_min``. Same real-footfall test (``min_air``) and the same
    multiplication by the speed ramp and :func:`_speed_progress`, so
    rolling, chatter or slowing down cannot earn it.

    Stride-rate neutral (cl 44 review): each paid footfall is multiplied by
    clamp(T / ``stride_ref``, 0.5, 2), T = the trailing wheel's own stride
    time. Pay per footfall alone grows with stride RATE, and a gallop
    usually strides slower than the trot (gallop B 3.6 Hz vs Manish 4.6 Hz),
    so it would have paid the gallop LESS per second; with the factor the
    pay per second is ~w / ``stride_ref`` at any stride rate.
    """
    loaded = _wheel_loaded_substeps(env, sensor_name, load_threshold)   # [B, 4, H]
    b_, n_leg, h_ = loaded.shape
    dev = loaded.device
    dt_sub = float(env.step_dt) / h_
    if not hasattr(env, "_xt_speed_gallop_target"):
        env._xt_speed_gallop_target = float(lag_start)
        env._xt_speed_gallop_score = 0.0
    target = float(env._xt_speed_gallop_target)
    st = getattr(env, "_xt_gtrack_state", None)
    if st is None or st[0].shape[0] != b_:
        st = (torch.ones(b_, n_leg, device=dev), torch.zeros(b_, n_leg, device=dev),
              torch.full((b_, len(pairs)), -1.0, device=dev), torch.zeros(b_, n_leg, device=dev))
    since, prev, lead_side, air = st
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    since = torch.where(fresh, torch.ones_like(since), since)
    prev = torch.where(fresh, torch.zeros_like(prev), prev)
    lead_side = torch.where(fresh, torch.full_like(lead_side, -1.0), lead_side)
    air = torch.where(fresh, torch.zeros_like(air), air)
    pay = torch.zeros(b_, device=dev)
    raw = torch.zeros(b_, device=dev)    # kernel sum without the pattern factor (statistic)
    n_td = torch.zeros(b_, device=dev)
    inv2s2 = 0.5 / max(float(sigma), 1e-6) ** 2
    for h in range(h_):
        cur = loaded[:, :, h]
        td = (cur > 0.5) & (prev < 0.5) & (air >= float(min_air))
        air = torch.where(cur > 0.5, torch.zeros_like(air), air + dt_sub)
        since = since + dt_sub
        for pi, (a, b) in enumerate(pairs):
            other = lead_side[:, 1 - pi] if len(pairs) == 2 else torch.full((b_,), -1.0, device=dev)
            for side, (lead, trail) in enumerate(((a, b), (b, a))):   # side 0 = a (left) leads
                lag = since[:, lead]
                # each pair gives two gaps per stride, L and T - L (T = the
                # trailing wheel's own stride, ``since`` before its reset);
                # only the SHORT one is the pair lag, so a trot (L ~ T/2) is
                # not paid twice and the score stays one value per stride.
                stride = since[:, trail]
                short = lag <= 0.5 * stride
                w = torch.exp(-inv2s2 * (lag - target) ** 2)
                hit = (td[:, trail] & short).float()
                ev = hit * w
                per_time = (stride / max(float(stride_ref), 1e-6)).clamp(0.5, 2.0)
                if pattern == "rotary":
                    fit = (other < 0) | (other != float(side))
                elif pattern == "transverse":
                    fit = (other < 0) | (other == float(side))
                else:
                    fit = torch.ones_like(ev, dtype=torch.bool)
                pay = pay + ev * per_time * torch.where(fit, 1.0, float(off_pattern_scale))
                raw = raw + ev
                n_td = n_td + hit
                lead_side[:, pi] = torch.where(ev >= float(lead_min), float(side), lead_side[:, pi])
        since = torch.where(td, torch.zeros_like(since), since)
        prev = cur
    env._xt_gtrack_state = (since, prev, lead_side, air)
    gate = _speed_ramp(env, command_name, fast_start, fast_full) * _speed_progress(env, command_name, v_roll)

    # ---- fleet curriculum on the target lag
    # sums stay on the device; one host sync per check, not two per step
    acc = getattr(env, "_xt_gtrack_acc", None)
    if acc is None:
        acc = [torch.zeros((), device=dev), torch.zeros((), device=dev), 0]
    acc[0] = acc[0] + (raw * gate).sum()
    acc[1] = acc[1] + (n_td * gate).sum()
    acc[2] += 1
    if acc[2] >= int(check_every):
        num, den = float(acc[0]), float(acc[1])
        score = num / max(den, 1e-6) if den > 10.0 else 0.0
        env._xt_speed_gallop_score = score
        rel = float(getattr(env, "_xt_speed_rel_err_x", 0.0) or 0.0)
        fall = float(getattr(env, "_xt_speed_fall_frac", 0.0) or 0.0)
        ok = score >= float(promote_score) and rel <= float(max_rel_err) and fall <= float(max_fall)
        new = target
        if ok and target > float(lag_goal) + 1e-9:
            new = max(float(lag_goal), target - float(lag_step))
            env._xt_speed_gallop_target = new
        print(f"[gallop-track] target {target * 1e3:.0f} ms  score {score:.2f}  rel_err {rel:.3f}  "
              f"fall {fall:.3f}  -> {new * 1e3:.0f} ms", flush=True)
        acc = [torch.zeros((), device=dev), torch.zeros((), device=dev), 0]
    env._xt_gtrack_acc = acc
    return pay / float(env.step_dt) * gate


def _g60_target(env, lag_start: float) -> float:
    """Changelog 52: the fleet's current gallop pair-lag target [s]
    (``env._xt_speed_gallop_target``, saved in every checkpoint through the
    ``_xt_speed`` prefix, so a resume continues where it stopped)."""
    if not hasattr(env, "_xt_speed_gallop_target"):
        env._xt_speed_gallop_target = float(lag_start)
        env._xt_speed_gallop_score = 0.0
    return float(env._xt_speed_gallop_target)


def gallop_clock_schedule(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    freq: float,
    lag_start: float,
    lead: str = "left",
    duty: float = 0.25,
    kappa: float = 0.03,
    load_threshold: float = 30.0,
    fast_start: float = 3.5,
    fast_full: float = 5.0,
    min_progress: float = 0.8,
    min_speed: float | None = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 52: the gait clock's contact schedule for a TRANSVERSE gallop
    whose pair lag is the fleet's moving target (reward, positive weight).

    Same Walk-These-Ways schedule as :func:`gait_schedule` (+1 when the
    wheels load exactly in their windows, 0 for rolling / flying / loading
    unrelated to the clock, negative for loading in the swing windows), but
    the per-wheel phase offsets follow the target lag L (seconds) at clock
    frequency f, d = L f::

        lead="left":  FL 0, FR d, RL 0.5, RR 0.5 + d
        lead="right": FR 0, FL d, RR 0.5, RL 0.5 + d

    NOTE (cl 53): a LARGER offset touches down EARLIER (p = frac(f t + off)
    reaches 0 at f t = k - off), so lead="left" actually makes FR and RR land
    first (evaluator: lag F/R negative, e.g. -47 / -56 ms). The name is kept
    so existing runs stay reproducible; only the label is backwards.

    d = 0.5 is exactly a trot (FL+RR, FR+RL), so the run starts as the trot
    every policy finds on its own, and as the target walks down to 60 ms the
    schedule slides continuously into a gallop (d = 0.27 at 4.5 Hz). Why a
    transverse gallop: it is the only gallop that connects to the trot
    without a jump (the rotary family connects to the pace), and the one
    the offline optimiser found on this robot (cl 33).

    Gated by the intended forward command (``fast_start`` -> ``fast_full``)
    and by actually moving (>= ``min_progress`` x command, capped at
    ``min_speed``), as :func:`gait_schedule`.
    """
    target = _g60_target(env, lag_start)
    d = min(max(target * float(freq), 0.0), 0.5)
    t = env.episode_length_buf.to(torch.float32) * float(env.step_dt)
    offs = (0.0, d, 0.5, 0.5 + d) if lead == "left" else (d, 0.0, 0.5 + d, 0.5)
    off = torch.tensor(offs, device=t.device, dtype=t.dtype)
    p = torch.frac(t.unsqueeze(1) * float(freq) + off.unsqueeze(0))
    k = max(float(kappa), 1e-4)
    phi = lambda x: 0.5 * (1.0 + torch.erf(x / (k * 1.4142135623730951)))  # noqa: E731
    du = float(duty)
    c = phi(p) * (1.0 - phi(p - du)) + phi(p - 1.0) * (1.0 - phi(p - 1.0 - du))
    loaded = (_wheel_contact_force_mag(env, sensor_name) > float(load_threshold)).float()
    r = (c * loaded / du - (1.0 - c) * loaded / (1.0 - du)).mean(dim=1)
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    need = min_progress * cmd_x.abs()
    if min_speed is not None:
        need = need.clamp(max=float(min_speed))
    moving = (asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x) >= need).float()
    return r * moving * _speed_ramp(env, command_name, fast_start, fast_full)


def gallop_lag_guard(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    lag_start: float,
    lag_goal: float = 0.060,
    lag_step: float = 0.005,
    tol: float = 0.010,
    lag_min: float = 0.015,
    scale: float = 0.020,
    max_excess: float = 2.0,
    sigma: float = 0.020,
    promote_score: float = 0.60,
    check_every: int = 1200,
    cap_min: float = 6.0,
    max_rel_err: float = 0.40,
    max_fall: float = 0.12,
    pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3)),
    load_threshold: float = 30.0,
    fast_start: float = 3.5,
    fast_full: float = 5.0,
    min_air: float = 0.040,
    v_roll: float = 3.44,
    stride_ref: float = 0.222,
) -> torch.Tensor:
    """Changelog 52: HEAVY penalty for a pair lag beyond the gallop target,
    and the fleet curriculum that walks that target down to 60 ms.

    Footfalls as in :func:`gallop_lag_track` (real touchdowns only: the wheel
    was unloaded >= ``min_air`` first; contacts every 5 ms physics substep;
    per pair and stride only the SHORT gap to the partner wheel of the same
    end pair, FL/FR or RL/RR). Each footfall costs::

        ((lag - (target + tol))+ / scale)^2  +  ((lag_min - lag)+ / scale)^2

    clipped at ``max_excess``^2, x clamp(T / ``stride_ref``, 0.5, 2) (stride-
    rate neutral), per second (/ step_dt). So a trot (lag ~ half a stride,
    ~110 ms) pays nothing while the target is still at the trot, and pays
    hard once the target has moved past it; a bound (lag ~ 0) pays too.

    Gated by the forward COMMAND only (``fast_start`` -> ``fast_full``), not
    by the achieved speed: slowing down never makes it cheaper.

    Curriculum, every ``check_every`` policy steps: score = mean of
    exp(-0.5 ((lag - target)/sigma)^2) over the footfalls of robots that run
    fast (speed ramp x :func:`_speed_progress`). The target moves
    ``lag_step`` towards ``lag_goal`` when score >= ``promote_score``, the
    fleet's speed cap is >= ``cap_min`` (learn to RUN first, as a clocked
    trot), ``_xt_speed_rel_err_x`` <= ``max_rel_err`` and
    ``_xt_speed_fall_frac`` <= ``max_fall``. It never moves back.
    Log line ``[gallop-60] target ... score ... cap ... -> ...``.
    """
    target = _g60_target(env, lag_start)
    loaded = _wheel_loaded_substeps(env, sensor_name, load_threshold)   # [B, 4, H]
    b_, n_leg, h_ = loaded.shape
    dev = loaded.device
    dt_sub = float(env.step_dt) / h_
    st = getattr(env, "_xt_g60_state", None)
    if st is None or st[0].shape[0] != b_:
        st = (torch.ones(b_, n_leg, device=dev), torch.zeros(b_, n_leg, device=dev),
              torch.zeros(b_, n_leg, device=dev))
    since, prev, air = st
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    since = torch.where(fresh, torch.ones_like(since), since)
    prev = torch.where(fresh, torch.zeros_like(prev), prev)
    air = torch.where(fresh, torch.zeros_like(air), air)
    cost = torch.zeros(b_, device=dev)
    raw = torch.zeros(b_, device=dev)
    n_td = torch.zeros(b_, device=dev)
    inv2s2 = 0.5 / max(float(sigma), 1e-6) ** 2
    hi = target + float(tol)
    for h in range(h_):
        cur = loaded[:, :, h]
        td = (cur > 0.5) & (prev < 0.5) & (air >= float(min_air))
        air = torch.where(cur > 0.5, torch.zeros_like(air), air + dt_sub)
        since = since + dt_sub
        for a, b in pairs:
            both = td[:, a] & td[:, b]          # same 5 ms substep: lag 0 (a bound)
            for k, (lead, trail) in enumerate(((a, b), (b, a))):
                stride = since[:, trail]
                lag = torch.where(both, torch.zeros_like(stride), since[:, lead])
                # short gap only (+ one substep, so an exact trot, lag = T/2,
                # is counted); a simultaneous landing is counted once
                short = lag <= 0.5 * stride + dt_sub
                hit = (td[:, trail] & short & ~(both & (k == 1))).float()
                over = ((lag - hi).clamp(min=0.0) / float(scale)).clamp(max=float(max_excess))
                under = ((float(lag_min) - lag).clamp(min=0.0) / float(scale)).clamp(max=float(max_excess))
                per_time = (stride / max(float(stride_ref), 1e-6)).clamp(0.5, 2.0)
                cost = cost + hit * (over ** 2 + under ** 2) * per_time
                raw = raw + hit * torch.exp(-inv2s2 * (lag - target) ** 2)
                n_td = n_td + hit
        since = torch.where(td, torch.zeros_like(since), since)
        prev = cur
    env._xt_g60_state = (since, prev, air)
    ramp = _speed_ramp(env, command_name, fast_start, fast_full)

    g = ramp * _speed_progress(env, command_name, v_roll)
    acc = getattr(env, "_xt_g60_acc", None)
    if acc is None:
        acc = [torch.zeros((), device=dev), torch.zeros((), device=dev), 0]
    acc[0] = acc[0] + (raw * g).sum()
    acc[1] = acc[1] + (n_td * g).sum()
    acc[2] += 1
    if acc[2] >= int(check_every):
        num, den = float(acc[0]), float(acc[1])
        score = num / max(den, 1e-6) if den > 10.0 else 0.0
        env._xt_speed_gallop_score = score
        cap = float(getattr(env, "_xt_speed_cap_x", 0.0) or 0.0)
        rel = float(getattr(env, "_xt_speed_rel_err_x", 0.0) or 0.0)
        fall = float(getattr(env, "_xt_speed_fall_frac", 0.0) or 0.0)
        ok = (score >= float(promote_score) and cap >= float(cap_min)
              and rel <= float(max_rel_err) and fall <= float(max_fall))
        new = target
        if ok and target > float(lag_goal) + 1e-9:
            new = max(float(lag_goal), target - float(lag_step))
            env._xt_speed_gallop_target = new
        print(f"[gallop-60] target {target * 1e3:.0f} ms  score {score:.2f}  cap {cap:.2f}  "
              f"rel_err {rel:.3f}  fall {fall:.3f}  -> {new * 1e3:.0f} ms", flush=True)
        acc = [torch.zeros((), device=dev), torch.zeros((), device=dev), 0]
    env._xt_g60_acc = acc
    return cost / float(env.step_dt) * ramp


def yaw_smooth(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    a_free: float = 2.0,
    scale: float = 2.0,
    max_excess: float = 3.0,
    tau: float = 0.1,
    fast_start: float = 3.0,
    fast_full: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Changelog 52: smooth turning at speed (penalty, negative weight).

    ``((|a_yaw| - a_free)+ / scale)^2``, clipped at ``max_excess``^2, where
    a_yaw = d(w_z)/dt minus the command's own d(w_z)/dt, low-passed with
    time constant ``tau`` (0.1 s: a gallop's stride-rate yaw sway at 4.5 Hz
    is cut to ~1/3, so it is not charged). Turn-ins, S-curve flips and
    straight running must change the yaw rate gently. Gated by the forward
    command (``fast_start`` -> ``fast_full``)."""
    asset: Entity = env.scene[asset_cfg.name]
    wz = asset.data.root_link_ang_vel_b[:, 2]
    cz = env.command_manager.get_command(command_name)[:, 2]
    fresh = env.episode_length_buf <= 1
    prev = getattr(env, "_xt_yaw_prev", None)
    if prev is None or prev[0].shape != wz.shape:
        prev = (wz.clone(), cz.clone(), torch.zeros_like(wz))
    pw, pc, ema = prev
    dt = float(env.step_dt)
    a = ((wz - pw) - (cz - pc)) / dt
    alpha = min(dt / max(float(tau), 1e-6), 1.0)
    ema = torch.where(fresh, torch.zeros_like(ema), (1.0 - alpha) * ema + alpha * a)
    env._xt_yaw_prev = (wz.clone(), cz.clone(), ema)
    x = ((ema.abs() - float(a_free)).clamp(min=0.0) / float(scale)).clamp(max=float(max_excess))
    return torch.square(x) * _speed_ramp(env, command_name, fast_start, fast_full)


def _ema_buffer(env, name: str, value: torch.Tensor, alpha: float) -> torch.Tensor:
    """Per-env exponential moving average kept on ``env`` under ``name``;
    restarts from the current value on an episode reset."""
    buf = getattr(env, name, None)
    if buf is None or buf.shape != value.shape:
        buf = value.clone()
    else:
        fresh = (env.episode_length_buf <= 1).view(-1, *([1] * (value.dim() - 1)))
        buf = torch.where(fresh, value, (1.0 - alpha) * buf + alpha * value)
    setattr(env, name, buf)
    return buf


def wheel_support(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    support_ref: float = 1.2,
    tau: float = 0.25,
    v_roll: float = 3.44,
    load_threshold: float = 30.0,
) -> torch.Tensor:
    """Pays a high average number of supporting wheels at speed (changelog 32).
    ``0..1``, weight positive.

        S = sum_i duty_i      (EMA over ``tau`` s of the loaded fraction of
                               each wheel, measured on every physics substep)
        r = clamp(S / support_ref, 0, 1) * p(v)        (see _speed_progress)

    Why this quantity. Over a stride the trunk does not accelerate vertically
    on average, so the ground impulse equals the weight impulse:
    ``sum_i int F_z,i dt = m g T``. Dividing by the total wheel stance time
    ``S T`` gives the mean load on a wheel while it is loaded::

        F_loaded = m g / S

    Measured in the evaluator at a 9 m/s command (22.9 kg, m g = 225 N):
    ROB S = 0.61 -> 369 N predicted, 350-380 N measured; SCRATCH S = 0.78 ->
    288 N predicted, 260-310 N measured. Knee and wheel torque scale with that
    load and ROB's calf / wheel sit on their torque-speed curves 70 / 76 % of
    the time, so S is the lever: S = 1.2 halves the load per wheel. Two wheels
    landing together, longer stances and less flight all raise S; the term
    pays the quantity, not one gait shape.

    Not farmable: rolling has S = 4 but p = 0 at or below ``v_roll`` (3.44 m/s,
    the wheel-only ceiling), and above it S can only be bought with legs
    that carry the trunk. Bounded: r <= p <= 1.
    """
    loaded = _wheel_loaded_substeps(env, sensor_name, load_threshold)   # [B, 4, H]
    duty = loaded.mean(dim=-1)                                          # [B, 4]
    alpha = min(float(env.step_dt) / max(float(tau), 1e-6), 1.0)
    duty = _ema_buffer(env, "_xt_support_duty", duty, alpha)
    s = duty.sum(dim=1)
    return (s / float(support_ref)).clamp(0.0, 1.0) * _speed_progress(env, command_name, v_roll)


def pair_stance_sync(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3)),
    tau: float = 0.25,
    v_roll: float = 3.44,
    load_threshold: float = 30.0,
    min_union: float = 0.02,
) -> torch.Tensor:
    """Pays the two wheels of a pair being loaded AT THE SAME TIME (changelog 32,
    replaces :func:`pair_load_share`). ``0..1``, weight positive.

    Per pair (a, b), on every physics substep: O = both loaded, U = either
    loaded. EMA both over ``tau`` s (about one stride) and take the Jaccard
    index of the two stance sets::

        J = EMA(O) / max(EMA(U), min_union)        in [0, 1]
        r = mean_pairs J * p(v)

    J = 1 when the two stances coincide exactly, 0.5 when they overlap by
    two thirds, 0 when they never overlap. It is scale-free: more stance time
    does not raise it, only coincidence does, so it does not pay rolling-like
    gaits (and p = 0 below ``v_roll`` anyway). Pronking (all four together)
    scores 1 with bound or trot pairs, which is fine: it also shares load.

    Why the old term failed (pipeline v2, BND/BNDX): pair_load_share compared
    the two forces at ONE instant per 20 ms tick against ~30 ms stances, so a
    landing offset of a few ms scored -1. It stayed negative for 1200
    iterations (-0.07 / -0.14) and acted only as a tax.
    """
    loaded = _wheel_loaded_substeps(env, sensor_name, load_threshold)   # [B, 4, H]
    o = torch.stack([(loaded[:, a] * loaded[:, b]).mean(dim=-1) for a, b in pairs], dim=1)
    u = torch.stack([torch.maximum(loaded[:, a], loaded[:, b]).mean(dim=-1) for a, b in pairs], dim=1)
    alpha = min(float(env.step_dt) / max(float(tau), 1e-6), 1.0)
    o = _ema_buffer(env, "_xt_pairsync_o", o, alpha)
    u = _ema_buffer(env, "_xt_pairsync_u", u, alpha)
    j = (o / u.clamp(min=float(min_union))).clamp(0.0, 1.0).mean(dim=1)
    return j * _speed_progress(env, command_name, v_roll)


_REF_CACHE: dict = {}


def _load_gait_ref(path: str, device) -> dict:
    key = (path, str(device))
    if key not in _REF_CACHE:
        import json
        ref = json.loads(open(path).read())
        legs = ("FL", "FR", "RL", "RR")
        # [4 legs, 2 joints (thigh, calf), N bins]
        tab = torch.tensor([[ref["joints"][l]["thigh"], ref["joints"][l]["calf"]] for l in legs],
                           dtype=torch.float32, device=device)
        _REF_CACHE[key] = {"tab": tab, "n": tab.shape[-1], "freq": float(ref["freq"]),
                           "offsets": torch.tensor(ref["offsets"], dtype=torch.float32, device=device)}
    return _REF_CACHE[key]


def gait_reference(
    env: ManagerBasedRlEnv,
    command_name: str,
    ref_path: str,
    sigma: float = 0.3,
    freq: float | None = None,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pays following a reference gait found offline (changelog 33). ``0..1``,
    weight positive.

    The reference (``scripts/gait_opt.py --export-ref``) tabulates each leg's
    thigh and calf angle over one stride of a gait optimised in the evaluator's
    physics under the REAL motor limits (e.g. the 8.2 m/s gallop). Leg ``i``'s
    phase is ``frac(f t + o_i)`` -- the same clock the actor sees as
    ``gait_clock`` (t = time since reset) -- and the term pays::

        r = exp( - mean_{legs, joints} (q - q_ref(phase))^2 / sigma^2 )

    at fast commands only (``_speed_ramp``), so standing, rolling and slow
    tracking are untouched. ``asset_cfg.joint_names`` must list the eight
    thigh/calf joints as FL_thigh, FL_calf, FR_thigh, FR_calf, RL_..., RR_...
    with ``preserve_order``.

    Why: three reward redesigns could not move the policy off its one-wheel
    hop (S ~ 0.6, 7.13 m/s), while the offline search found a gallop that
    holds 8.2 m/s on the same motors. Imitation gives PPO the gait directly;
    the speed terms then refine it, and a release run lowers this weight.
    """
    ref = _load_gait_ref(ref_path, env.device)
    f = float(freq) if freq is not None else ref["freq"]
    t = env.episode_length_buf.to(torch.float32) * float(env.step_dt)
    ph = torch.frac(t.unsqueeze(1) * f + ref["offsets"].unsqueeze(0))        # [B, 4]
    x = ph * ref["n"]
    i0 = torch.floor(x).long() % ref["n"]
    i1 = (i0 + 1) % ref["n"]
    w = (x - torch.floor(x)).unsqueeze(-1)                                     # [B, 4, 1]
    tab = ref["tab"]                                                          # [4, 2, N]
    legs = torch.arange(4, device=env.device).view(1, 4, 1).expand(ph.shape[0], 4, 2)
    jj = torch.arange(2, device=env.device).view(1, 1, 2).expand(ph.shape[0], 4, 2)
    q0 = tab[legs, jj, i0.unsqueeze(-1).expand(-1, -1, 2)]
    q1 = tab[legs, jj, i1.unsqueeze(-1).expand(-1, -1, 2)]
    q_ref = (1.0 - w) * q0 + w * q1                                            # [B, 4, 2]
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids].view(-1, 4, 2)
    err = (q - q_ref).square().mean(dim=(1, 2))
    return torch.exp(-err / float(sigma) ** 2) * _speed_ramp(env, command_name, fast_start, fast_full)


def heading_drift(
    env: ManagerBasedRlEnv,
    command_name: str,
    window_s: float = 1.0,
    scale: float = 0.05,
    max_excess: float = 2.0,
    straight_wz: float = 0.1,
    min_speed_cmd: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalizes a SUSTAINED yaw rate on straight commands. Weight negative.

    ``e`` is an EMA (time constant ``window_s``) of ``w_z - c_wz``, and the
    term is ``min(|e| / scale, max_excess) ** 2``, only while the yaw command
    is near zero (``|c_wz| < straight_wz``) and the forward command is at
    least ``min_speed_cmd``. The EMA restarts from 0 on a reset and whenever
    the gate opens, so a turn that just ended is not charged for its tail.

    Why (measured, model_11099 in the evaluator): at a 9 m/s straight command
    the body turns right at a steady -2.2 deg/s (-16 deg of heading after
    8 s, 6.5 m off the line); body-frame lateral velocity is ~0, so it is
    heading drift, not a sideways slide. The yaw kernel cannot see it:
    ``track_ang_vel_z`` widens its std to ~0.39 rad/s at a 9 m/s command so
    that the per-stride yaw wobble of the trot is not taxed, and a 0.04
    rad/s bias inside that std pays 0.99. The policy observes no absolute
    heading, so a yaw-rate bias is the thing it has to learn to null.

    Averaging over ~1 s keeps the per-stride wobble out: at the 3.6 Hz stride
    a 1 s EMA attenuates it ~23x, while a constant bias passes through
    unchanged. ``scale`` 0.05 rad/s (2.9 deg/s) is where the penalty reaches
    1; ``max_excess`` bounds it for spin-outs, which the termination terms
    already price.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    gate = (cmd[:, 2].abs() < straight_wz) & (cmd[:, 0].abs() >= min_speed_cmd)
    err = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_yawdrift_ema", None)
    if ema is None or ema.shape != err.shape:
        ema = torch.zeros_like(err)
    restart = (env.episode_length_buf <= 1) | ~gate
    ema = torch.where(restart, torch.zeros_like(err), (1.0 - alpha) * ema + alpha * err)
    env._xt_yawdrift_ema = ema.detach()
    excess = (ema.abs() / max(float(scale), 1e-6)).clamp(max=float(max_excess))
    return torch.square(excess) * gate.float()


def forward_speed_surplus(
    env: ManagerBasedRlEnv,
    command_name: str,
    v_floor: float,
    ramp_width: float = 0.3,
    norm: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Fraction of the gap between ``v_floor`` and the command that the robot
    actually closes, ``0..1``. Weight positive.

    ``norm`` [m/s]: if given, pays ``surplus / norm`` instead of the fraction
    of the gap. The fraction form has slope ``1 / gap`` per m/s, so the pull
    weakens as the command rises (1.0 per m/s at a 4.1 command, 0.26 at 7.0).
    A fixed ``norm`` pays the same for every m/s above the floor at any
    command; the term is then bounded by ``gap / norm``, not by 1.

    ``clamp(v_fwd - v_floor, 0, gap) / gap`` with ``gap = |c_x| - v_floor``,
    times ``clamp((|c_x| - v_floor) / ramp_width, 0, 1)`` so commands at or
    below the floor pay nothing and the term fades in instead of switching on.

    ``v_floor`` is the measured wheel-only ceiling. Below it this term is
    exactly 0, so rolling is untouched. Above it, the only way to score is to
    go faster than the wheels can manage alone -- i.e. the legs must add
    propulsion. It pays the OUTCOME, not a gait shape, so any leg strategy that
    works (bound, push stroke, flight phase) is paid equally.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_fwd = asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
    gap = cmd_x.abs() - v_floor
    surplus = torch.minimum((v_fwd - v_floor).clamp(min=0.0), gap.clamp(min=0.0))
    frac = surplus / (gap.clamp(min=0.1) if norm is None else float(norm))
    ramp = (gap / max(ramp_width, 1e-6)).clamp(0.0, 1.0)
    return frac * ramp


def forward_speed_bonus(
    env: ManagerBasedRlEnv,
    command_name: str,
    v_floor: float,
    v_ref: float = 2.0,
    power: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Progressive pay for speed above ``v_floor``: every extra m/s is worth
    more than the last. Weight positive.

    ``((min(v_fwd, |c_x|) - v_floor)+ / v_ref) ** power``. With ``v_floor``
    3.1, ``v_ref`` 2.0 and ``power`` 2 it pays 1 at 5.1 m/s, 4 at 7.1 and 9 at
    9.1, so the slope keeps growing (1.0 per m/s at 5.1, 3.0 at 9.1) where the
    linear ``speed_surplus`` stays flat and the leg penalties grow.

    Speed is counted only up to the COMMAND. Paying speed past the command
    would teach the policy to ignore the stick (a 4 m/s command answered with
    8 m/s), and the scorecard grades tracking and yaw control too. Exactly 0
    at or below ``v_floor``, so rolling is unchanged.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_fwd = asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
    s = (torch.minimum(v_fwd, cmd_x.abs()) - v_floor).clamp(min=0.0)
    return (s / v_ref) ** power


def relax_at_speed(
    env: ManagerBasedRlEnv,
    term,
    relax_command_name: str = "twist",
    relax: float = 0.0,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    **term_params,
) -> torch.Tensor:
    """``term(env, **term_params) * (1 - relax * ramp)``, ramp on forward command.

    Eases a posture / smoothness penalty ONLY on commands past the wheel
    ceiling, where the legs have to move hard and the body has to pitch and
    bob for them to add propulsion. Below ``fast_start`` the wrapped term is
    returned unchanged, so rolling behaviour is identical. ``relax`` 1.0 turns
    the term fully off at ``fast_full``.

    ``term_params`` are forwarded as-is; mjlab resolves ``SceneEntityCfg``
    values among a term's top-level params, so an ``asset_cfg`` passed here
    reaches the wrapped term already resolved. The wrapper's own command
    param is ``relax_command_name`` so it never swallows a wrapped term's
    ``command_name`` / ``twist_command_name``.
    """
    value = term(env, **term_params)
    ramp = _speed_ramp(env, relax_command_name, fast_start, fast_full)
    return value * (1.0 - relax * ramp)



# ===========================================================================
# 7. Straight-line goal point & the 2-3 m/s speed seam
# ===========================================================================
#
# All three terms read simulator state the robot does not have (world position,
# heading, true base velocity). None of it is observed: the policy still sees
# only the transmitter command and its proprioception.


def _wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def straight_line_goal(
    env: ManagerBasedRlEnv,
    command_name: str,
    lookahead: float = 3.0,
    sigma: float = 0.12,
    reanchor_angle: float = 0.6,
    min_speed: float = 0.5,
    lateral_eps: float = 0.05,
    yaw_eps: float = 0.05,
    lookahead_time: float = 0.0,
    kernel: str = "gauss",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward driving at a goal point straight ahead. ``0..1``, weight positive.

    Only for pure-forward commands (``c_x > min_speed``, ``c_y = c_w = 0``).
    When such a command starts, the robot's position ``p0`` and heading
    ``psi0`` are frozen as a world-frame line, and a goal point is kept
    ``lookahead`` metres ahead of the robot ON that line::

        d = (cos psi0, sin psi0)      n = (-sin psi0, cos psi0)
        s = (p - p0) . d              e = (p - p0) . n      # along / cross-track
        G = p0 + (s + lookahead) d                           # goal point
        beta = atan2(-e, lookahead) - wrap(psi - psi0)       # bearing error to G
        r = clamp(v . d / c_x, 0, 1) * exp(-beta^2 / sigma^2)

    ``beta`` is zero only when the robot points at the goal point, so it sees
    BOTH kinds of lateral error: sideways displacement ``e`` and heading drift.
    The velocity kernels see neither: a 0.02 rad/s yaw bias is inside their
    noise, yet it turns the robot ~6 deg and moves it ~1.4 m off line in 5 s
    (measured, model_7600 at 2.5 m/s).

    The progress factor stops the term from paying a robot that parks on the
    line. If ``|beta|`` passes ``reanchor_angle`` (a hard shove, a slide) the
    line is re-frozen at the current pose: the policy cannot sense how far it
    was moved, so asking it to come back would only be noise.

    A change of ``c_x`` alone keeps the line (speeding up must not bend the
    path); any lateral or yaw command drops it.

    Changelog 22, for heading drift at speed:

    * ``lookahead_time`` > 0 makes the lookahead ``max(lookahead,
      lookahead_time * c_x)`` per env. A fixed 3 m lookahead turns the same
      yaw bias into a bearing error that grows with speed (cross-track error
      ~ v r t^2 / 2): at 5.8 m/s and 2 deg/s it reached sigma in ~1.4 s and
      re-anchored every ~3.6 s, so the term was flat most of the time.
    * ``kernel="cauchy"`` scores ``1 / (1 + (beta / sigma)^2)`` instead of
      ``exp(-(beta / sigma)^2)``: the same at small beta, but the gradient
      survives at large beta, so a drifted robot is still pulled back.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    pos = asset.data.root_link_pos_w[:, :2]
    psi = asset.data.heading_w
    gate = (
        (cmd[:, 0] > min_speed)
        & (cmd[:, 1].abs() < lateral_eps)
        & (cmd[:, 2].abs() < yaw_eps)
    )
    if getattr(env, "_xt_goal_p0", None) is None or env._xt_goal_p0.shape[0] != pos.shape[0]:
        env._xt_goal_p0 = pos.clone()
        env._xt_goal_psi0 = psi.clone()
        env._xt_goal_on = torch.zeros_like(gate)

    look = torch.full_like(psi, float(lookahead))
    if lookahead_time > 0.0:
        look = torch.maximum(look, float(lookahead_time) * cmd[:, 0].abs())

    def _beta():
        c0, s0 = torch.cos(env._xt_goal_psi0), torch.sin(env._xt_goal_psi0)
        rel = pos - env._xt_goal_p0
        e = -s0 * rel[:, 0] + c0 * rel[:, 1]
        b = torch.atan2(-e, look) - _wrap_pi(psi - env._xt_goal_psi0)
        return b, c0, s0

    beta, c0, s0 = _beta()
    fresh = (
        (gate & ~env._xt_goal_on)
        | (env.episode_length_buf <= 1)
        | (beta.abs() > reanchor_angle)
    )
    if torch.any(fresh):
        env._xt_goal_p0 = torch.where(fresh.unsqueeze(1), pos, env._xt_goal_p0)
        env._xt_goal_psi0 = torch.where(fresh, psi, env._xt_goal_psi0)
        beta, c0, s0 = _beta()
    env._xt_goal_on = gate.clone()

    v_w = asset.data.root_link_lin_vel_w[:, :2]
    v_along = c0 * v_w[:, 0] + s0 * v_w[:, 1]
    progress = (v_along / cmd[:, 0].clamp(min=min_speed)).clamp(0.0, 1.0)
    if kernel == "cauchy":
        k = 1.0 / (1.0 + torch.square(beta / sigma))
    elif kernel == "gauss":
        k = torch.exp(-torch.square(beta / sigma))
    else:
        raise ValueError(f"straight_line_goal: unknown kernel {kernel!r}")
    return gate.float() * progress * k


def speed_shortfall(
    env: ManagerBasedRlEnv,
    command_name: str,
    band_start: float = 1.5,
    band_full: float = 2.0,
    band_fade_from: float = 3.1,
    band_fade_to: float = 3.4,
    tolerance: float = 0.03,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Relative forward-speed shortfall inside the 2-3 m/s seam. Weight negative.

    ``clamp((|c_x| - v_fwd - tolerance) / |c_x|, 0, 1) * w(|c_x|)`` with the
    trapezoid ``w``: 0 below ``band_start``, 1 from ``band_full`` to
    ``band_fade_from``, 0 from ``band_fade_to`` up.

    Why the seam needs its own term. The exp tracking kernel has
    ``std = 0.4 |c_x|``, so running 9 % slow costs ``1 - exp(-(0.09/0.4)^2)``
    = 0.05 at ANY speed: nearly free. Above the rolling ceiling
    ``forward_speed_surplus`` adds a full-weight linear pull, which is why a
    4.0 command is tracked at 4.00. Between 2.0 m/s (where the posture ramp
    starts asking for a crouch) and 3.1 m/s (where that pull begins) nothing
    replaces it, and the policy settles 5-9 % under the command while it
    half-starts the leg gait (measured, model_7600: 2.5 -> 2.38, 3.0 -> 2.74).

    Linear in the shortfall, so the gradient does not vanish as the gap closes,
    and one-sided: overshoot is left to the tracking kernels. The window fades
    out exactly where ``forward_speed_surplus`` fades in (``v_floor`` to
    ``v_floor + ramp_width``), so the two never double-count.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    mag = cmd_x.abs()
    v_fwd = asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x)
    short = ((mag - v_fwd - tolerance) / mag.clamp(min=0.1)).clamp(0.0, 1.0)
    rise = ((mag - band_start) / max(band_full - band_start, 1e-6)).clamp(0.0, 1.0)
    fall = 1.0 - ((mag - band_fade_from) / max(band_fade_to - band_fade_from, 1e-6)).clamp(0.0, 1.0)
    return short * rise * fall


def speed_error_closure(
    env: ManagerBasedRlEnv,
    command_name: str,
    deadband: float = 0.15,
    a_ref: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay for CLOSING the forward-speed error after the command moves.
    Signed, weight positive.

    With ``E = max(|c_x - v_x| - deadband, 0)``::

        r_t = (E_{t-1} - E_t) / (a_ref * dt)

    i.e. the rate at which the error shrinks, in units of ``a_ref`` m/s^2. It
    is the difference of a potential (``-E``), so over a transition it sums to
    exactly the error closed: holding back earns nothing, closing the gap earns
    it once, and wobbling the speed earns zero net (every gain is paid back on
    the way out). Inside the deadband it is silent, so it cannot fight the
    steady-state kernels. The step where a new command leg starts (and the
    first step of an episode) is dropped, otherwise the jump in the command
    would be charged to the robot.

    Under Adaptive Command Scheduling (changelog 22) the error is taken
    against the ACS TARGET, not the delivered command: the delivered one is
    held within ``acs_delta_v`` of the current speed by construction, so its
    error never closes, and it moves every step, which the old ``cmd != prev``
    test read as a new leg (the term paid ~0 under ACS).

    Deliberately NOT clipped. Clipping only the fast side would break the
    pay-back: brake harder than ``a_ref`` (charge clipped), re-accelerate at
    ``a_ref`` (paid in full), repeat. Unclipped, a 1.15 m/s push shows as one
    step of about -1/3 s of reward that the recovery pays back exactly.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    term = env.command_manager.get_term(command_name)
    acs = getattr(term, "is_acs_env", None)
    if acs is not None:
        cmd_x = torch.where(acs, term.acs_target_x, cmd_x)
    err = ((cmd_x - asset.data.root_link_lin_vel_b[:, 0]).abs() - deadband).clamp(min=0.0)
    new_leg = _new_command_leg(env, command_name, "_xt_close_leg", cmd_x.unsqueeze(1))
    prev = getattr(env, "_xt_close_err", None)
    if prev is None or prev.shape[0] != err.shape[0]:
        env._xt_close_err = err.clone()
        return torch.zeros_like(err)
    skip = new_leg | (env.episode_length_buf <= 1)
    rate = (prev - err) / (a_ref * env.step_dt)
    env._xt_close_err = err.clone()
    return torch.where(skip, torch.zeros_like(rate), rate)


def wheel_spin_assist(
    env: ManagerBasedRlEnv,
    command_name: str,
    wheel_radius: float,
    v_ref: float,
    slip_allow: float = 0.3,
    fast_start: float = 3.3,
    fast_full: float = 3.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep the wheels spinning near their ceiling while the legs propel.
    ``0..1``, weight positive. ``asset_cfg`` must select the wheel joints.

    Above the rolling ceiling the body speed is the sum of two parts::

        v_body = omega * r  (wheel rim speed)  +  v_sweep  (leg sweeping back)

    Measured on model_7600 in the training sim, the policy gives the first
    part away: rim speed in contact drops from 2.33 m/s at a 4.0 command to
    1.58 m/s at 7.0, although the wheels roll at ~3.1 m/s on their own. Every
    m/s of rim speed lost has to be made up by leg sweep, and the knees are
    already at their no-load speed. This term pays the rim speed back::

        credit_i = clamp(min(omega_i * r, v_fwd + slip_allow), 0, v_ref) / v_ref
        r = mean_i(credit_i) * ramp(|c_x|; fast_start, fast_full)

    ``v_ref`` is the wheel rim speed at the loaded rolling ceiling (38.35
    rad/s x 0.086 m = 3.3 m/s). The ``min(., v_fwd +
    slip_allow)`` cap means a wheel spun faster than the robot is moving earns
    nothing extra, so a burnout is not paid. Airborne wheels count too: a
    wheel kept at speed in the air lands without a braking slip. Exactly 0
    below ``fast_start``, so rolling is unchanged.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    sgn = torch.sign(cmd_x)
    rim = asset.data.joint_vel[:, asset_cfg.joint_ids] * wheel_radius * sgn.unsqueeze(1)
    v_fwd = (asset.data.root_link_lin_vel_b[:, 0] * sgn).unsqueeze(1)
    credit = torch.minimum(rim, v_fwd + slip_allow).clamp(0.0, v_ref) / v_ref
    return credit.mean(dim=1) * _speed_ramp(env, command_name, fast_start, fast_full)


# ---------------------------------------------------------------------------
# Changelog 65 (param7): posture and joint-space limits, plus the speed-drop
# penalty. Each is a one-sided quadratic hinge, zero inside its band, and none
# is relaxed at speed. Thresholds come from a MuJoCo pose sweep of the DHAV
# model (calf only meets the hip at the -2.8 rad knee limit; calf meets the
# trunk once the hip swings ~0.4 rad inward) and from Run A, the clean
# 7.4 m/s policy (knee never past -2.26, hip inward <= 0.29, cruise +2.3 deg).
# ---------------------------------------------------------------------------


def joint_band_barrier(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    lower: float | None = None,
    upper: float | None = None,
    symmetric: float | None = None,
    scale: float = 0.10,
    max_excess: float = 5.0,
) -> torch.Tensor:
    """Sum over ``asset_cfg`` joints of ``(excess / scale)^2``. Penalty.

    ``excess`` is how far q is below ``lower``, above ``upper``, or (with
    ``symmetric``) how far ``|q|`` exceeds it. Each joint's ratio is capped at
    ``max_excess`` so a tumbling robot cannot blow up the value scale.
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    ex = torch.zeros_like(q)
    if lower is not None:
        ex = ex + (float(lower) - q).clamp(min=0.0)
    if upper is not None:
        ex = ex + (q - float(upper)).clamp(min=0.0)
    if symmetric is not None:
        ex = ex + (q.abs() - float(symmetric)).clamp(min=0.0)
    r = (ex / max(float(scale), 1e-6)).clamp(max=float(max_excess))
    return torch.nan_to_num(torch.square(r).sum(dim=1), nan=0.0)


def height_floor(
    env: ManagerBasedRlEnv,
    height_sensor_name: str,
    pose_command_name: str,
    stance_height: float,
    floor: float = 0.38,
    margin: float = 0.06,
    scale: float = 0.03,
    max_excess: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Base clearance BELOW a floor, terrain-relative, always on. Penalty.

    ``floor_eff = min(floor, stance_height + pose_cmd_height - margin)`` so a
    commanded crouch (base_pose) is never charged; at the nominal pose that is
    ``min(0.38, 0.4455 - 0.06) = 0.38``. Cost ``((floor_eff - h)+ / scale)^2``,
    capped at ``max_excess^2``. Review meet: "base too low ... should be near
    its stance position"; model_11300 cruised at 0.32 m.
    """
    asset: Entity = env.scene[asset_cfg.name]
    h = _base_clearance(env, height_sensor_name, asset)
    pose = env.command_manager.get_command(pose_command_name)
    floor_eff = torch.clamp(float(stance_height) + pose[:, 0] - float(margin), max=float(floor))
    r = ((floor_eff - h).clamp(min=0.0) / max(float(scale), 1e-6)).clamp(max=float(max_excess))
    return torch.nan_to_num(torch.square(r), nan=0.0)


def front_axle_ahead(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    hip_x: float = 0.2235,
    min_ahead: float = 0.0,
    scale: float = 0.03,
    max_excess: float = 5.0,
    command_name: str | None = None,
    min_cmd_x: float = 0.0,
    max_cmd_y: float | None = None,
) -> torch.Tensor:
    """Front axles BEHIND ``hip_x + min_ahead`` (base frame, mean of FL/FR).
    Penalty. ``asset_cfg.site_ids`` = axle sites (FL, FR, RL, RR).

    cl 65b: with ``command_name`` the term only charges forward runs
    (``c_x >= min_cmd_x`` and ``|c_y| <= max_cmd_y``). Reversing, turning in
    place and stepping sideways put the front axles behind the hips by nature;
    charging them (param6 paid 0.3-0.5/s there) taught local D to stop doing them.

    Review meet: "wheels tucked in / behind the hips ... keep wheels under the
    front of the body". Default stance has the axle 0.5 cm ahead of the hip;
    Run A cruises 2 cm ahead, model_11300 7-9 cm behind (nose-dive).
    """
    ax = _axle_pos_b(env, asset_cfg)
    ahead = ax[:, :2, 0].mean(dim=1) - float(hip_x)
    r = ((float(min_ahead) - ahead).clamp(min=0.0) / max(float(scale), 1e-6)).clamp(max=float(max_excess))
    return torch.nan_to_num(torch.square(r), nan=0.0) * _forward_run_gate(env, command_name, min_cmd_x, max_cmd_y)


def _forward_run_gate(env, command_name: str | None, min_cmd_x: float,
                      max_cmd_y: float | None) -> torch.Tensor | float:
    """1 where the (observed) command is a forward run, else 0; 1.0 if
    ``command_name`` is None."""
    if command_name is None:
        return 1.0
    c = env.command_manager.get_command(command_name)
    g = c[:, 0] >= float(min_cmd_x)
    if max_cmd_y is not None:
        g &= c[:, 1].abs() <= float(max_cmd_y)
    return g.float()


def track_width_band(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    lo: float = 0.26,
    hi: float = 0.44,
    scale: float = 0.03,
    max_excess: float = 5.0,
    command_name: str | None = None,
    min_cmd_x: float = 0.0,
    max_cmd_y: float | None = None,
) -> torch.Tensor:
    """Left-right axle spacing of each pair outside ``[lo, hi]``. Penalty.

    cl 65b: with ``command_name``, forward runs only (see
    :func:`_forward_run_gate`). A 1 m/s sideways step needs a wide track:
    param6 paid 4/s there, and local D stopped moving sideways.

    ``d`` = left-minus-right base-frame y of the axles (default 0.396 m);
    crossed legs read negative and take the cap. Sum over the two pairs.
    Review meet: no tucked-in wheels, no spreading hips; model_11300 splayed
    to 0.45 m at speed. The floor 0.26 leaves ~20 cm between the wheel faces
    (Run A sprints clean at 0.28 rear; the wheels only touch below ~0.06).
    """
    ax = _axle_pos_b(env, asset_cfg)
    d = torch.stack([ax[:, 0, 1] - ax[:, 1, 1], ax[:, 2, 1] - ax[:, 3, 1]], dim=1)
    ex = (float(lo) - d).clamp(min=0.0) + (d - float(hi)).clamp(min=0.0)
    r = (ex / max(float(scale), 1e-6)).clamp(max=float(max_excess))
    return (torch.nan_to_num(torch.square(r).sum(dim=1), nan=0.0)
            * _forward_run_gate(env, command_name, min_cmd_x, max_cmd_y))


def speed_drop(
    env: ManagerBasedRlEnv,
    command_name: str,
    tau_s: float = 0.5,
    tolerance: float = 0.10,
    transition_tolerance: float = 0.15,
    transition_band: tuple[float, float] = (3.0, 4.0),
    min_cmd: float = 1.0,
    settle_s: float = 1.0,
    min_age_s: float = 1.0,
    terrain_columns: tuple[int, ...] | None = (0, 1),
    max_excess: float = 3.0,
    top_init: float = 3.0,
    top_tau_steps: float = 2000.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Speed sagging more than ``tolerance`` below a STEADY command. Penalty.

    ``v`` = EMA (time constant ``tau_s``) of the body velocity along the
    commanded planar direction. 0.5 s spans ~2 strides at 4 Hz, so the
    per-stride surge (and a gait change) is averaged out: a first-order EMA
    passes 1/sqrt(1+(2 pi f tau)^2) = 8 % of a 4 Hz ripple. Cost
    ``clamp(((1 - tol) c - v) / (tol c), 0, max_excess)^2``: zero within the
    tolerance, one-sided (over-speed and braking are never charged).

    Gate: |c| >= ``min_cmd``; the observed (rate-limited) command has equalled
    its target for ``settle_s`` (command term ``cmd_settled_s``); the env is
    on one of ``terrain_columns`` (flat / mild rough: slopes cannot hold the
    flat speed); not a standing or spin env; episode older than ``min_age_s``.
    Between ``transition_band`` (rolling -> legged gait switch) the tolerance
    widens to ``transition_tolerance``. The ramp-up is never in the gate
    (``settle_s`` after the command reached its target).

    Feasibility: the speed curriculum also asks for speeds the robot cannot
    reach yet (the at-cap lane sits at the cap). Charging those would add a
    large action-independent cost. So the term keeps ``v_top``, a slow EMA
    (``top_tau_steps`` policy steps) of the smoothed speed of gated AT-CAP
    envs, i.e. the fleet's measured top speed on flat ground, and only
    commands ``|c| <= v_top`` are charged. As the policy gets faster the
    enforced band grows with it. ``v_top`` is logged nowhere else; it starts
    at ``top_init``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    c_xy = cmd[:, :2]
    c = torch.norm(c_xy, dim=1)
    c_hat = c_xy / c.clamp(min=1e-6).unsqueeze(1)
    v_along = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * c_hat, dim=1)
    v_along = torch.nan_to_num(v_along, nan=0.0)
    dt = float(env.step_dt)
    gate = (c >= float(min_cmd)) & (env.episode_length_buf * dt >= float(min_age_s))
    settled = getattr(term, "cmd_settled_s", None)
    if settled is not None:
        gate &= settled >= float(settle_s)
    for name in ("is_standing_env", "is_spin_env"):
        mask = getattr(term, name, None)
        if mask is not None:
            gate &= ~mask
    if terrain_columns is not None and getattr(env.scene, "terrain", None) is not None:
        types = getattr(env.scene.terrain, "terrain_types", None)
        if types is not None:
            ok = torch.zeros_like(gate)
            for col in terrain_columns:
                ok |= types == int(col)
            gate &= ok
    # The EMA runs every step (restarted only at episode start), so when the
    # gate opens it is already a smoothed value, not one stride sample.
    alpha = min(dt / max(float(tau_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_speed_drop_ema", None)
    if ema is None or ema.shape != v_along.shape:
        ema = v_along.clone()
    restart = env.episode_length_buf <= 1
    ema = torch.where(restart, v_along, (1.0 - alpha) * ema + alpha * v_along)
    env._xt_speed_drop_ema = ema.detach()
    v_top = getattr(env, "_xt_speed_drop_top", None)
    if v_top is None:
        v_top = torch.tensor(float(top_init), device=ema.device)
    atcap = getattr(term, "is_atcap_env", None)
    if atcap is not None:
        sel = gate & atcap
        if bool(sel.any()):
            beta = 1.0 / max(float(top_tau_steps), 1.0)
            v_top = (1.0 - beta) * v_top + beta * ema[sel].mean()
    env._xt_speed_drop_top = v_top.detach()
    gate &= c <= v_top
    lo_b, hi_b = transition_band
    tol = torch.where((c >= float(lo_b)) & (c <= float(hi_b)),
                      torch.full_like(c, float(transition_tolerance)),
                      torch.full_like(c, float(tolerance)))
    short = ((1.0 - tol) * c - ema) / (tol * c).clamp(min=1e-3)
    r = short.clamp(min=0.0, max=float(max_excess))
    return torch.square(r) * gate.float()


def nose_dive_excess(
    env: ManagerBasedRlEnv,
    pose_command_name: str = "base_pose",
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    allow: float = 0.06,
    scale: float = 0.05,
    max_excess: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terrain-relative NOSE-DOWN pitch past ``allow``. Penalty (cl 65).

    ``x = clamp((g_rel,x - max(sin(pitch_cmd), 0) - sin(allow)) / scale, 0, max_excess)``,
    cost ``x^2``. Unlike :func:`nose_down_limit`, a commanded NOSE-UP pose
    counts as level: the base_pose command asks ~35 % of envs for up to
    +-0.3 rad of pitch even while driving, and charging the gap to a
    commanded nose-up as a "dive" cost a level robot up to 16 units/s
    (measured: param6 in the param7 env paid -2.5/s, which made its total
    reward negative). Pose tracking has its own reward; this term only
    prices real nose-down beyond what is commanded.
    """
    asset: Entity = env.scene[asset_cfg.name]
    g = _terrain_rel_gravity(env, asset, sensor_names)
    pitch_cmd = env.command_manager.get_command(pose_command_name)[:, 1]
    e = g[:, 0] - torch.sin(pitch_cmd).clamp(min=0.0)
    x = ((e - math.sin(float(allow))) / max(float(scale), 1e-6)).clamp(0.0, float(max_excess))
    return torch.nan_to_num(torch.square(x), nan=0.0)
