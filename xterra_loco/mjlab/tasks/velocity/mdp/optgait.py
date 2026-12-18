"""Changelog 66: reward terms of the optimal-gait run (XTERRA_OPTGAIT).

The actor is ``action = reference(phase, v_cmd) + network``
(``xterra_loco/mjlab/rl/gait_reference.py``). These two terms keep the
network's part small and smooth, so the robot stays on the optimal gait unless
balance, steering or terrain need a correction.

Timing: mjlab increments ``episode_length_buf`` BEFORE it computes rewards,
so the action being scored was computed from the clock at
``episode_length_buf - 1`` -- the phase used here.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from xterra_loco.mjlab.rl.gait_reference import GaitReference
from xterra_loco.mjlab.rl.models import ACTOR_HISTORY, ACTOR_TERM_DIMS, ACTOR_TERM_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_LEG_COLS = [4 * i + j for i in range(4) for j in (0, 1, 2)]


def _reference(env, gait: dict) -> GaitReference:
    ref = getattr(env, "_og_ref", None)
    if ref is None:
        ref = GaitReference(gait, ACTOR_TERM_DIMS, ACTOR_TERM_NAMES, ACTOR_HISTORY).to(env.device)
        env._og_ref = ref
    return ref


def reference_action(env: "ManagerBasedRlEnv", gait: dict, command_name: str = "twist") -> torch.Tensor:
    """The 16-d reference action the policy's feed-forward added this step."""
    ref = _reference(env, gait)
    k = (env.episode_length_buf - 1).clamp(min=0).to(torch.float32)
    phase = 2.0 * math.pi * torch.frac(k * float(env.step_dt) * float(gait["freq"]))
    vx = env.command_manager.get_command(command_name)[:, 0]
    return ref.from_phase(phase, vx)


def gait_residual_l2(env: "ManagerBasedRlEnv", gait: dict, command_name: str = "twist",
                     wheel_weight: float = 0.05) -> torch.Tensor:
    """sum over leg joints of (action - reference)^2 (+ a small wheel share). Penalty."""
    res = env.action_manager.action - reference_action(env, gait, command_name)
    leg = torch.square(res[:, _LEG_COLS]).sum(dim=1)
    wheel = torch.square(res[:, 3::4]).sum(dim=1)
    return leg + float(wheel_weight) * wheel


def gait_residual_rate_l2(env: "ManagerBasedRlEnv", gait: dict, command_name: str = "twist",
                          wheel_weight: float = 0.05) -> torch.Tensor:
    """Step-to-step change of the network's part of the action. Penalty.

    The plain action rate would charge the gait itself (the reference moves
    every step); this charges only how jerky the CORRECTION is."""
    res = env.action_manager.action - reference_action(env, gait, command_name)
    prev = getattr(env, "_og_prev_res", None)
    first = env.episode_length_buf <= 1
    if prev is None or prev.shape != res.shape:
        prev = res.detach().clone()
    prev = torch.where(first.unsqueeze(1), res.detach(), prev)
    d = res - prev
    env._og_prev_res = res.detach().clone()
    return torch.square(d[:, _LEG_COLS]).sum(dim=1) + float(wheel_weight) * torch.square(d[:, 3::4]).sum(dim=1)


def wheel_side_slip(env: "ManagerBasedRlEnv", asset_cfg, sensor_name: str = "wheels_ground_contact",
                    load_threshold: float = 5.0, max_speed: float = 2.0) -> torch.Tensor:
    """cl 66p: sum over LOADED wheels of (wheel speed along its own axle)^2. Penalty.

    A rolling wheel moves only along its rolling direction; any velocity along
    the axle while it carries load is the wheel sliding sideways (skating
    instead of stepping, or skidding). ``asset_cfg`` must list the four wheel
    bodies in the sensor's slot order (FL, FR, RL, RR)."""
    from mjlab.utils.lab_api.math import quat_apply
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    v = asset.data.body_link_lin_vel_w[:, ids]                     # [B, 4, 3]
    q = asset.data.body_link_quat_w[:, ids]                        # [B, 4, 4]
    y = torch.zeros_like(v); y[..., 1] = 1.0
    axle = quat_apply(q.reshape(-1, 4), y.reshape(-1, 3)).reshape(v.shape)
    side = (v * axle).sum(-1).clamp(-max_speed, max_speed)
    force = env.scene[sensor_name].data.force                      # [B, 4, 3]
    loaded = (torch.norm(force, dim=-1) > load_threshold).float()
    return torch.nan_to_num((side.square() * loaded).sum(dim=1), nan=0.0)


def stance_leg_sweep(env: "ManagerBasedRlEnv", asset_cfg, sensor_name: str = "wheels_ground_contact",
                     command_name: str = "twist", cap: float = 8.0, load_threshold: float = 30.0,
                     fast_start: float = 5.0, fast_full: float = 7.0, wheel_radius: float = 0.086,
                     l1: float = 0.25, l2: float = 0.22088) -> torch.Tensor:
    """cl 66x: body speed the LEGS make while their wheel is on the ground. Reward.

    In stance the body moves at  v = r*w_wheel + lam_t*dthigh + lam_k*dknee
    (lam_t = r + L1 cos th + L2 cos(th+kn), lam_k = r + L2 cos(th+kn)). The
    wheel term is capped by the wheel motor (G240 at 7.45 m/s: wheel ~2.9 m/s,
    on its torque limit all stance); the rest is the thigh sweeping back while
    the knee extends. This term pays exactly that leg part, per loaded wheel,
    so the thigh and the knee are paid TOGETHER for moving the body forward
    over the planted wheel (not for torque, not for power).

    Per leg: loaded * clip(lam_t*dth + lam_k*dkn, 0, cap) / cap, mean over the
    four legs (so more loaded wheels also count), times the fast-command ramp
    (fast_start -> fast_full) and times clip(v_x / v_cmd, 0, 1) so sweeping
    without actually going fast is not paid. ``asset_cfg`` lists the joints
    (FL_thigh, FL_calf, FR_thigh, FR_calf, RL_..., RR_...) in that order.
    Sign: positive joint rates in stance push the body forward on DHAV-Hy
    (measured on G240: thigh +6.4..+9.8 rad/s, knee +5..+9.5 rad/s in stance).
    """
    from xterra_loco.mjlab.tasks.velocity.mdp.rewards import _speed_ramp, _wheel_contact_force_mag
    asset = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, jids].reshape(-1, 4, 2)
    dq = asset.data.joint_vel[:, jids].reshape(-1, 4, 2)
    th, kn = q[..., 0], q[..., 1]
    calf = float(l2) * torch.cos(th + kn)
    lam_t = float(wheel_radius) + float(l1) * torch.cos(th) + calf
    lam_k = float(wheel_radius) + calf
    sweep = lam_t * dq[..., 0] + lam_k * dq[..., 1]                        # [B, 4] m/s
    loaded = (_wheel_contact_force_mag(env, sensor_name) > float(load_threshold)).float()
    per_leg = loaded * sweep.clamp(0.0, float(cap)) / float(cap)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    keeping_up = (vx / cmd.clamp(min=1.0)).clamp(0.0, 1.0)
    r = per_leg.mean(dim=1) * keeping_up * _speed_ramp(env, command_name, fast_start, fast_full)
    return torch.nan_to_num(r, nan=0.0)
