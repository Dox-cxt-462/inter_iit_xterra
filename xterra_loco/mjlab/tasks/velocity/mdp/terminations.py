"""Custom termination functions for xTerra velocity tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def bad_root_state(
    env: ManagerBasedRlEnv,
    max_ang_vel: float = 50.0,
    max_lin_vel: float = 15.0,
    max_joint_vel: float = 300.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate envs whose base velocity is outside healthy dynamics.

    Finite-garbage counterpart to ``nan_detection``: a contact-solver escape
    leaves qvel FINITE but absurd (|w_xy| 1e2..1e4 rad/s), which passes the NaN
    guard and the trunk-contact termination, then accrues quadratic velocity
    penalties for the rest of the episode (returns ~-4e4 -> value loss ~1e9).

    Thresholds sit in the decade-wide gap between legitimate dynamics and
    solver escapes (measured 1e2..5e4 rad/s). Legit motion is NOT bounded by
    steady locomotion (~5 rad/s): a policy tumbling down 0.5 m stairs
    transiently hits 20-30+ rad/s in raw qvel, and a 20 rad/s bound killed
    ~100% of stair warm-start episodes mid-tumble. Monitor
    ``Episode_Termination/bad_root_state``; a sustained non-zero rate means a
    new solver trap or a threshold clipping real motion again.

    Reads the free-joint slice of RAW ``qvel`` (lin world + ang body), not the
    ``root_link_*_vel`` properties: those derive from ``cvel``, which mjlab
    leaves one physics substep STALE at termination-eval time, so a
    last-substep escape would slip a full control step past a cvel-based guard.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v_adr = asset.data.indexing.free_joint_v_adr
    if v_adr.numel() == 0:  # fixed-base entity: fall back to derived vel
        ang = torch.linalg.norm(asset.data.root_link_ang_vel_b, dim=-1)
        lin = torch.linalg.norm(asset.data.root_link_lin_vel_b, dim=-1)
        root_finite = torch.isfinite(ang) & torch.isfinite(lin)
    else:
        qvel = asset.data.data.qvel[:, v_adr]  # (N, 6)
        lin = torch.linalg.norm(qvel[:, 0:3], dim=-1)
        ang = torch.linalg.norm(qvel[:, 3:6], dim=-1)
        root_finite = torch.isfinite(qvel).all(dim=-1)
    bad = (ang > max_ang_vel) | (lin > max_lin_vel)

    # Joint-level escapes + non-finite state: a wheel/calf wedged in stair
    # geometry can spin to 1e3+ rad/s while the ROOT stays healthy (invisible
    # to the bounds above), then overflow to NaN, which passes BOTH the ±100
    # obs clip (clamp(NaN)=NaN) and these magnitude comparisons (NaN compares
    # False), permanently poisoning the env. 300 rad/s is far above the wheel's
    # ~138 rad/s drag-terminal speed and any legitimate leg motion; terminating
    # on ANY non-finite joint state resets the env the same step.
    jv = asset.data.joint_vel
    jp = asset.data.joint_pos
    bad |= (jv.abs() > max_joint_vel).any(dim=-1)
    state_finite = (
        root_finite & torch.isfinite(jv).all(dim=-1) & torch.isfinite(jp).all(dim=-1)
    )
    bad |= ~state_finite
    return bad


def soft_tilt_termination(
    env: ManagerBasedRlEnv,
    start_deg: float = 40.0,
    end_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Constraints-as-Terminations tilt limit (Chane-Sane et al., IROS 2024).

    Each step, an env whose trunk tilt (angle between body z and world z, so
    pitch and roll together) is ``theta`` terminates with probability

        p = clamp((theta - start_deg) / (end_deg - start_deg), 0, 1)

    Below ``start_deg`` nothing happens; at ``end_deg`` termination is certain.
    This prices the approach to the hardware's 70 deg pitch/roll trip as lost
    future return, instead of a large orientation penalty weight that would
    also freeze legitimate leg motion. Stochastic on purpose: a smooth expected
    cost the critic can learn, rather than a hard wall at one angle.

    Pair it with a deterministic ``bad_orientation`` at ``end_deg`` (or above)
    so a policy that somehow survives the ramp still cannot pass the trip.
    """
    asset: Entity = env.scene[asset_cfg.name]
    gz = torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0)
    tilt = torch.rad2deg(torch.acos(gz))
    p = ((tilt - start_deg) / max(end_deg - start_deg, 1e-6)).clamp(0.0, 1.0)
    return torch.rand_like(p) < p
