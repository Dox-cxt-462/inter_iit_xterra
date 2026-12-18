"""Changelog 67: reward terms of the LSTM-20 run (``XTERRA_SPRINT_STAGE=lstm20``).

The run's rules (user, 2026-12-02):

* the wheels must not slip on the ground                -> :func:`wheel_slip`
* up to a +-3 m/s forward / backward command the robot drives on its wheels
  alone, legs planted, at its natural stance height     -> :func:`wheel_mode`
* the speed must neither overshoot nor fall short of the command
                                                         -> :func:`speed_band`
* zero drift at a zero command                           -> :func:`standstill_drift`
* the paper's two-stage reward (Tao et al. 2026, arXiv:2609.13289, Table I):
  some weights change between a "fundamental" and an "extreme" stage
                                                         -> :func:`stage_blend`

Everything here reads simulator state (true velocities, contacts, terrain);
nothing is observed by the policy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.rewards import (
    _base_clearance,
    _ground_normal,
    _wheel_contact_force_mag,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# --------------------------------------------------------------------------- #
# Two-stage curriculum (BP2, Table I)                                          #
# --------------------------------------------------------------------------- #
def stage_progress(env, cap_start: float, cap_full: float) -> float:
    """0 in stage I, 1 in stage II, linear in between, keyed on the FLEET speed
    cap of the forward-speed curriculum (``env._xt_speed_cap_x``). The paper
    switches stage when the command range grows from [-2, 6] to [-2, 12] m/s;
    here the fleet cap passing ``cap_start`` -> ``cap_full`` is that switch,
    blended so the weights do not jump in one PPO update."""
    cap = float(getattr(env, "_xt_speed_cap_x", 0.0) or 0.0)
    return min(max((cap - float(cap_start)) / max(float(cap_full) - float(cap_start), 1e-6), 0.0), 1.0)


def stage_blend(env: "ManagerBasedRlEnv", term, stage2_scale: float = 1.0,
                cap_start: float = 5.0, cap_full: float = 6.0, **term_params) -> torch.Tensor:
    """``term(env, **term_params) * (1 + (stage2_scale - 1) * s)`` with ``s``
    from :func:`stage_progress`. The term's weight is its STAGE-I weight;
    ``stage2_scale`` = stage-II weight / stage-I weight."""
    value = term(env, **term_params)
    s = stage_progress(env, cap_start, cap_full)
    return value * (1.0 + (float(stage2_scale) - 1.0) * s)


def iter_blend(env: "ManagerBasedRlEnv", term, stage2_scale: float = 1.0,
               iter_start: float = 0.0, iter_full: float = 1000.0, steps_per_iter: int = 24,
               **term_params) -> torch.Tensor:
    """cl 67m: like :func:`stage_blend` but keyed on the TRAINING ITERATION
    (``env.common_step_counter / steps_per_iter``; a warm start begins at 0).
    For fine-tuning a fast donor into constraints it never saw: the limits
    start at their (scaled-down) weight and reach full weight between
    ``iter_start`` and ``iter_full``, so the donor adapts its posture before
    the full price applies instead of finding standing still cheaper."""
    value = term(env, **term_params)
    it = float(env.common_step_counter) / float(steps_per_iter)
    s = min(max((it - float(iter_start)) / max(float(iter_full) - float(iter_start), 1e-6), 0.0), 1.0)
    return value * (1.0 + (float(stage2_scale) - 1.0) * s)


# --------------------------------------------------------------------------- #
# Wheel slip                                                                    #
# --------------------------------------------------------------------------- #
def wheel_slip(
    env: "ManagerBasedRlEnv",
    asset_cfg,
    sensor_name: str = "wheels_ground_contact",
    height_sensor_names: tuple[str, ...] = ("terrain_scan",),
    wheel_radius: float = 0.086,
    load_threshold: float = 5.0,
    turn_allow: bool = True,
    lateral_deadband: float = 0.05,
    max_speed: float = 3.0,
    command_name: str | None = None,
    skid_turn_wz: float | None = None,
) -> torch.Tensor:
    """Speed of each LOADED wheel's contact point over the ground. Penalty.

    A wheel that rolls without slipping has a contact point at rest. With the
    wheel centre moving at ``v`` (its body origin is the axle) and the wheel
    body turning at ``w`` (spin + leg motion), the contact point sits ``r``
    from the centre toward the ground, in the wheel's plane:
    ``d = -(n - (n.a) a) / |.|`` (``n`` ground normal under the base from the
    terrain scan, ``a`` the axle), and moves at ``v_c = v + w x (r d)``.

    * longitudinal slip (spinning / locked wheel, touchdown at the wrong rim
      speed): the part of ``v_c`` along the ground, across the axle -- charged
      in full;
    * lateral slip (sliding along the axle): the robot has no steering, so a
      yaw turn on the wheels needs each wheel to skid sideways at
      ``|w_z| |x_i|`` (``x_i`` its fore-aft distance from the base). With
      ``turn_allow`` only the part above that (+ ``lateral_deadband``) is
      charged; everything else is real sliding.

    Returns the sum over loaded wheels of ``long^2 + lat_excess^2`` (each
    component clipped to ``max_speed``). ``asset_cfg.body_names`` = the four
    wheel bodies in the sensor's slot order (FL, FR, RL, RR).
    """
    from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    v = asset.data.body_link_lin_vel_w[:, ids]                     # [B, 4, 3]
    w = asset.data.body_link_ang_vel_w[:, ids]                     # [B, 4, 3]
    q = asset.data.body_link_quat_w[:, ids]                        # [B, 4, 4]
    y = torch.zeros_like(v)
    y[..., 1] = 1.0
    axle = quat_apply(q.reshape(-1, 4), y.reshape(-1, 3)).reshape(v.shape)
    n = _ground_normal(env, tuple(height_sensor_names)) if height_sensor_names else None
    if n is None:
        n = torch.zeros(v.shape[0], 3, device=v.device)
        n[:, 2] = 1.0
    n = torch.nan_to_num(n, nan=0.0)
    n = torch.where((n.norm(dim=-1, keepdim=True) > 0.5), n, torch.tensor([0.0, 0.0, 1.0], device=v.device))
    n = (n / n.norm(dim=-1, keepdim=True)).unsqueeze(1).expand_as(v)   # [B, 4, 3]
    d = -(n - (n * axle).sum(-1, keepdim=True) * axle)
    d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_c = v + torch.cross(w, float(wheel_radius) * d, dim=-1)
    v_t = v_c - (v_c * n).sum(-1, keepdim=True) * n                 # along the ground
    lat = (v_t * axle).sum(-1)
    lon = (v_t.square().sum(-1) - lat.square()).clamp(min=0.0).sqrt()
    if turn_allow:
        # skid needed for the base yaw rate: |w_z| * |fore-aft offset| in the base frame
        rel = asset.data.body_link_pos_w[:, ids] - asset.data.root_link_pos_w[:, None, :]
        rq = asset.data.root_link_quat_w[:, None, :].expand(-1, rel.shape[1], -1)
        x_b = quat_apply_inverse(rq.reshape(-1, 4), rel.reshape(-1, 3)).reshape(rel.shape)[..., 0]
        wz = asset.data.root_link_ang_vel_b[:, 2:3].abs()
        if command_name is not None:
            # cl 67g: the skid a turn needs is allowed from the COMMANDED yaw rate
            # too, so the first sideways scrub that starts a turn is not charged
            # (with the measured rate alone, a robot at rest could never begin one).
            wz = torch.maximum(wz, env.command_manager.get_command(command_name)[:, 2:3].abs())
        allow = wz * x_b.abs() + float(lateral_deadband)
        lat = (lat.abs() - allow).clamp(min=0.0)
    lon = lon.clamp(max=float(max_speed))
    lat = lat.abs().clamp(max=float(max_speed))
    loaded = (_wheel_contact_force_mag(env, sensor_name) > float(load_threshold)).float()
    slip = ((lon.square() + lat.square()) * loaded).sum(dim=1)
    if skid_turn_wz is not None and command_name is not None:
        # cl 67h (user, 2026-12-03): a turn ON THE SPOT may skid. The wheels are
        # velocity servos (0.5 N.m per rad/s): scrubbing round against ~45 N of
        # side friction per wheel needs wheel speeds far above the ground speed,
        # i.e. longitudinal slip. Every model failed yaw-in-place under the strict
        # rule; straight and moving runs keep it.
        c = env.command_manager.get_command(command_name)
        turning = (c[:, 2].abs() > float(skid_turn_wz)) & (c[:, 0].abs() < 0.3) & (c[:, 1].abs() < 0.05)
        slip = slip * (~turning).float()
    return torch.nan_to_num(slip, nan=0.0)


# --------------------------------------------------------------------------- #
# Wheel-only driving at low command                                            #
# --------------------------------------------------------------------------- #
def wheel_mode(
    env: "ManagerBasedRlEnv",
    asset_cfg,
    command_name: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    height_sensor_name: str = "terrain_scan",
    stance_height: float = 0.44049,
    v_wheel: float = 3.0,
    v_fade: float = 3.4,
    terrain_columns: tuple[int, ...] | None = None,
    load_threshold: float = 5.0,
    pos_scale: float = 0.15,
    vel_scale: float = 3.0,
    height_scale: float = 0.03,
    w_air: float = 2.0,
    w_pos: float = 0.5,
    w_vel: float = 0.25,
    w_height: float = 0.5,
    max_excess: float = 4.0,
    max_vy: float | None = None,
    max_wz: float | None = None,
) -> torch.Tensor:
    """Legs planted and still, body at its natural height, while the forward /
    backward command is within +-``v_wheel``. Penalty.

    Below ``v_wheel`` (3 m/s) the wheel motors alone move the robot (forward
    and backward); the legs only hold the stance. The gate is 1 for
    ``|c_x| <= v_wheel`` and fades to 0 at ``v_fade`` (3.4 m/s, the rolling
    ceiling), where the legs have to start adding speed. Yaw commands do not
    open the gate: a turn below 3 m/s is a skid turn on the wheels. With
    ``terrain_columns`` the term is only active on those columns (stairs and
    drops need the legs). With ``max_vy`` it is off for sideways commands
    above that (cl 67b: sideways motion is stepping).

    cost = w_air * share of wheels off the ground
         + w_pos * mean over thigh/knee of ((q - q_default) / pos_scale)^2
         + w_vel * mean over thigh/knee of (dq / vel_scale)^2
         + w_height * ((h - stance_height) / height_scale)^2

    (each squared part clipped to ``max_excess``), times the upright factor.
    ``asset_cfg.joint_names`` = the eight thigh / knee joints.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cx = cmd[:, 0].abs()
    gate = 1.0 - ((cx - float(v_wheel)) / max(float(v_fade) - float(v_wheel), 1e-6)).clamp(0.0, 1.0)
    if max_vy is not None:
        # cl 67b: a sideways command needs the legs to step (wheels cannot roll sideways)
        gate = gate * (cmd[:, 1].abs() <= float(max_vy)).float()
    if max_wz is not None:
        # cl 67g: a yaw command may step the legs round (the hips open for it); on the
        # wheels alone a turn on the spot needs a skid the no-slip term forbids
        gate = gate * (cmd[:, 2].abs() <= float(max_wz)).float()
    if terrain_columns is not None:
        types = env.scene.terrain.terrain_types
        on = torch.zeros_like(gate, dtype=torch.bool)
        for col in terrain_columns:
            on |= types == int(col)
        gate = gate * on.float()
    jids = asset_cfg.joint_ids
    dq_pos = asset.data.joint_pos[:, jids] - asset.data.default_joint_pos[:, jids]
    pos = (dq_pos / float(pos_scale)).square().clamp(max=float(max_excess)).mean(dim=1)
    vel = (asset.data.joint_vel[:, jids] / float(vel_scale)).square().clamp(max=float(max_excess)).mean(dim=1)
    air = (_wheel_contact_force_mag(env, sensor_name) <= float(load_threshold)).float().mean(dim=1)
    h = _base_clearance(env, height_sensor_name, asset)
    hgt = ((h - float(stance_height)) / float(height_scale)).square().clamp(max=float(max_excess))
    upright = (-asset.data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
    cost = float(w_air) * air + float(w_pos) * pos + float(w_vel) * vel + float(w_height) * hgt
    return torch.nan_to_num(cost * gate * upright, nan=0.0)


# --------------------------------------------------------------------------- #
# Speed: neither over nor under the command                                    #
# --------------------------------------------------------------------------- #
def speed_band(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    tau_s: float = 0.25,
    tol_abs: float = 0.05,
    tol_rel: float = 0.05,
    scale_abs: float = 0.10,
    scale_rel: float = 0.05,
    min_cmd: float = 0.3,
    a_ref: float = 3.0,
    settle_s: float = 0.5,
    under_weight: float = 0.5,
    under_columns: tuple[int, ...] | None = None,
    max_excess: float = 4.0,
    fade_cap: tuple[float, float] | None = None,
    under_max_cmd: float | None = None,
) -> torch.Tensor:
    """Forward speed outside a band around the command. Penalty.

    ``v`` = EMA (``tau_s``, rides over the stride ripple) of the body speed
    along the sign of the command ``c`` (forward or backward). The band is
    ``|c| +- tol`` with ``tol = tol_abs + tol_rel |c|``; outside it the excess
    is measured in units of ``scale_abs + scale_rel |c|`` and squared (clipped
    to ``max_excess``):

    * OVERSHOOT (v above the band) is charged at all times;
    * UNDERSHOOT (v below the band) is charged with ``under_weight`` once the
      robot has had time to get there: ``settle_s + |c - v_0| / a_ref`` after
      the command last changed (``v_0`` = speed at that moment), and only on
      ``under_columns`` (flat-type ground; ramps and stairs cannot hold the
      flat speed). An ACS env's command moves every step, so it is not
      charged for undershoot while ACS is walking it up.

    Gate: ``|c| >= min_cmd``.

    ``fade_cap`` (lo, hi) [m/s] (cl 67c): the whole term is scaled by
    :func:`stage_progress` on the fleet speed cap, 0 at ``lo`` and 1 at ``hi``,
    so it does not swamp the first iterations, while the action noise is still
    too large to hold any speed band.
    """
    asset = env.scene["robot"]
    c = env.command_manager.get_command(command_name)[:, 0]
    sign = torch.where(c >= 0.0, 1.0, -1.0)
    v_now = torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 0], nan=0.0)
    alpha = min(float(env.step_dt) / max(float(tau_s), 1e-3), 1.0)
    fresh = env.episode_length_buf <= 1
    ema = getattr(env, "_l2_v_ema", None)
    if ema is None or ema.shape != v_now.shape:
        ema = v_now.clone()
    ema = torch.where(fresh, v_now, (1.0 - alpha) * ema + alpha * v_now)
    env._l2_v_ema = ema.detach()
    # command age: time since c last changed by more than 0.02 m/s
    last = getattr(env, "_l2_c_last", None)
    age = getattr(env, "_l2_c_age", None)
    need = getattr(env, "_l2_c_need", None)
    if last is None or last.shape != c.shape:
        last, age, need = c.clone(), torch.zeros_like(c), torch.zeros_like(c)
    changed = fresh | ((c - last).abs() > 0.02)
    need = torch.where(changed, float(settle_s) + (c - v_now).abs() / float(a_ref), need)
    age = torch.where(changed, torch.zeros_like(age), age + float(env.step_dt))
    env._l2_c_last, env._l2_c_age, env._l2_c_need = c.detach().clone(), age.detach(), need.detach()

    cm = c.abs()
    v = ema * sign
    tol = float(tol_abs) + float(tol_rel) * cm
    unit = float(scale_abs) + float(scale_rel) * cm
    over = ((v - cm - tol).clamp(min=0.0) / unit).clamp(max=float(max_excess)).square()
    under = ((cm - tol - v).clamp(min=0.0) / unit).clamp(max=float(max_excess)).square()
    under = under * (age >= need).float()
    if under_max_cmd is not None:
        # cl 67i: above this command, falling short is the motor / gait limit, not a
        # choice. Charging it made a 6.8 m/s at-cap command cost the same whether the
        # robot ran 5.5 m/s or stood, and 17771 collapsed to standing (probe).
        under = under * (cm <= float(under_max_cmd)).float()
    if under_columns is not None:
        types = env.scene.terrain.terrain_types
        on = torch.zeros_like(cm, dtype=torch.bool)
        for col in under_columns:
            on |= types == int(col)
        under = under * on.float()
    moving = (cm >= float(min_cmd)).float()
    fade = 1.0 if fade_cap is None else stage_progress(env, fade_cap[0], fade_cap[1])
    return torch.nan_to_num((over + float(under_weight) * under) * moving * fade, nan=0.0)


# --------------------------------------------------------------------------- #
# Zero drift at a zero command                                                 #
# --------------------------------------------------------------------------- #
def standstill_drift(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    command_threshold: float = 0.05,
    yaw_weight: float = 0.5,
    max_value: float = 1.0,
) -> torch.Tensor:
    """``|v_xy|^2 + yaw_weight * w_z^2`` (base frame, each clipped) while the
    whole command is ~0. Penalty: the robot must stand without creeping or
    turning (review meet: "drift at zero command")."""
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :3], dim=1) < float(command_threshold)).float()
    v = asset.data.root_link_lin_vel_b[:, :2].clamp(-float(max_value), float(max_value))
    wz = asset.data.root_link_ang_vel_b[:, 2].clamp(-float(max_value), float(max_value))
    return torch.nan_to_num((v.square().sum(dim=1) + float(yaw_weight) * wz.square()) * still, nan=0.0)


# --------------------------------------------------------------------------- #
# Natural height at every speed (cl 67d posture guard)                          #
# --------------------------------------------------------------------------- #
def height_band(
    env: "ManagerBasedRlEnv",
    height_sensor_name: str = "terrain_scan",
    stance_height: float = 0.44049,
    tol: float = 0.04,
    scale: float = 0.02,
    max_excess: float = 4.0,
    terrain_columns: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Base clearance more than ``tol`` above OR below the natural stance
    height, terrain-relative, at every speed. Penalty.

    ``((|h - stance_height| - tol)+ / scale)^2``, clipped to ``max_excess^2``,
    times the upright factor. The review meet rejects a base that rides too low
    (knees / rear wheels near the ground) or too high (legs on stilts) and large
    height changes; ``base_height`` (squared metres, ~0.02/s at 3 cm) is too
    weak to stop a crouched or stilted gait, and ``height_floor`` only covers
    the low side. With ``terrain_columns`` only those columns count (stairs and
    drops move the ground under the scan).
    """
    asset = env.scene["robot"]
    h = _base_clearance(env, height_sensor_name, asset)
    x = (((h - float(stance_height)).abs() - float(tol)).clamp(min=0.0) / float(scale)).clamp(max=float(max_excess))
    r = x.square() * (-asset.data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
    if terrain_columns is not None:
        types = env.scene.terrain.terrain_types
        on = torch.zeros_like(r, dtype=torch.bool)
        for col in terrain_columns:
            on |= types == int(col)
        r = r * on.float()
    return torch.nan_to_num(r, nan=0.0)


# --------------------------------------------------------------------------- #
# Tracking income that standing still cannot collect (cl 67f)                    #
# --------------------------------------------------------------------------- #
def progress_gated(env: "ManagerBasedRlEnv", term, axis: str = "yaw", min_cmd: float = 0.3,
                   gate_command_name: str = "twist", **term_params) -> torch.Tensor:
    """``term(env, **term_params) * p`` with ``p`` the progress made along the
    commanded planar velocity, on commands where the term's own axis is not
    what is being asked for.

    Why (cl 67f): with v_y and w_z commanded 0 on most envs, a robot that stands
    still at a forward command collects the whole v_y and yaw tracking income
    (~2.4/s) plus most of the wide linear x kernel, while every constraint term
    charges only motion. Jobs 17757 / 17758 learned exactly that: +2.74/s
    standing against -0.09/s for a real driving policy (probe, 2026-12-02).

    ``p = clamp(<v_xy, c_xy> / |c_xy|^2, 0, 1)`` (1 = moving at the command, 0 =
    standing or going the wrong way). Applied when |c_xy| >= ``min_cmd`` and:
    ``axis="yaw"`` always; ``axis="y"`` when |c_x| >= ``min_cmd`` (a forward
    command); ``axis="x"`` when |c_x| < ``min_cmd`` (a pure sideways command).
    Otherwise the term is returned unchanged.
    """
    value = term(env, **term_params)
    asset = env.scene["robot"]
    c = env.command_manager.get_command(gate_command_name)
    cxy = c[:, :2]
    n2 = cxy.square().sum(dim=1)
    v = asset.data.root_link_lin_vel_b[:, :2]
    p = ((v * cxy).sum(dim=1) / n2.clamp(min=1e-6)).clamp(0.0, 1.0)
    moving = n2 >= float(min_cmd) ** 2
    if axis == "y":
        moving = moving & (c[:, 0].abs() >= float(min_cmd))
    elif axis == "x":
        moving = moving & (c[:, 0].abs() < float(min_cmd))
    gate = torch.where(moving, p, torch.ones_like(p))
    return torch.nan_to_num(value * gate, nan=0.0)
