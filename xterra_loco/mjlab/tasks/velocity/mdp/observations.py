"""Custom observation functions for xTerra velocity tracking.

These supplement MJLab's built-in observations with xTerra-specific terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class ElevatedPatternCfg:
    """Wrap any ray pattern, lifting the ray ORIGINS by ``origin_height`` [m].

    mjlab ray origins sit at the physical frame position (a foot site is
    ~2.5 cm above ground), so any terrain cell rising above the frame — a stair
    riser ahead, an uphill slope cell — starts its ray INSIDE the terrain
    volume: heightfield tiles then report their base prism (metres-wrong
    ground) and box tiles hit backfaces (clearance censored to 0).
    ``TerrainHeightSensor`` computes ``heights = frame_z - hit_z`` from the
    FRAME position, not the ray origin, so elevating the origin fixes hit
    validity without changing the clearance semantics.
    """

    inner: Any
    origin_height: float = 2.0

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, directions = self.inner.generate_rays(mj_model, device)
        offsets = offsets.clone()
        offsets[:, 2] += self.origin_height
        return offsets, directions


def joint_pos_rel_without_wheel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    wheel_joint_names: tuple[str, ...] = (".*_wheel_joint",),
    biased: bool = False,
) -> torch.Tensor:
    """``joint_pos_rel`` over ``asset_cfg`` with the wheel columns zeroed.

    A spinning wheel's absolute angle is unbounded and meaningless, so its
    columns are zeroed; the full 16-slot interleaved layout is kept (same order
    as ``joint_vel`` and ``actions``). Deploy contract: the controller feeds
    literal zeros in the wheel slots via ``zero_dof_pos``.

    NOTE: the observation manager applies term noise AFTER this function, so
    under corrupted training the wheel columns carry noise around zero rather
    than exact zeros — the policy is trained robust to that gap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    jnt_ids = asset_cfg.joint_ids
    # biased: encoder-calibration DR — actor reads joint_pos_biased, critic
    # the true positions.
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    jp = joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]

    cols = getattr(env, "_xt_wheel_zero_cols", None)
    if cols is None:
        # Resolve which columns of the sliced obs are wheel joints, once.
        if isinstance(jnt_ids, slice):
            sel_names = list(asset.joint_names)
        else:
            sel_names = [asset.joint_names[i] for i in jnt_ids]
        import re

        patterns = [re.compile(p) for p in wheel_joint_names]
        cols = [
            i
            for i, n in enumerate(sel_names)
            if any(p.fullmatch(n) for p in patterns)
        ]
        assert cols, f"no wheel joints matched {wheel_joint_names} in {sel_names}"
        env._xt_wheel_zero_cols = cols

    jp = jp.clone()
    jp[:, cols] = 0.0
    return jp


def foot_terrain_height_history(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "foot_terrain_patch",
    history_len: int = 4,
    stride: int = 4,
) -> torch.Tensor:
    """Privileged per-wheel terrain-height history (critic-only observation).

    Per step, ``sensor_name`` (a ``TerrainHeightSensor`` with
    ``reduction="none"``, one frame per foot site FL/FR/RL/RR, a patch
    ``GridPatternCfg`` and ``ray_alignment="yaw"``) yields per-ray clearances
    ``[B, F, P]``. Ground height is ``site_z − clearance``, and the whole patch
    is expressed relative to the mean of the four under-foot (centre-cell)
    heights — offset-invariant (3×3 grid ⇒ ``4·9 = 36`` dims per frame).

    Sensor requirements:

    * pattern MUST be wrapped in ``ElevatedPatternCfg`` — the elevated origin
      keeps rays outside terrain rising above the foot (else those cells read
      the heightfield base prism or a censored backface, metres wrong). The
      task uses mjlab's ``GridPatternCfg``, whose cells are in ``xy`` order
      (x fastest); the centre cell is at ``P // 2`` either way.
    * MUST restrict raycasting to the terrain (``include_geom_groups=(0,)``):
      elevated origins put the whole robot under the rays, and the default
      group set includes opaque group-2 visual meshes whose trunk/thigh hits
      fake +0.3..0.7 m walls in the target.

    Ray misses are detected from the raw ``distances`` (< 0 = no hit, covering
    both the partial-miss ``max_distance`` sentinel and the all-miss
    ``frame_z`` fallback) and repaired to ground = the foot's own z.

    Known deviation: patch yaw comes from each foot SITE, not the base. Hip
    roll composed with leg pitch tilts the projected site x-axis ~±3.7° at the
    nominal pose, i.e. ≤ ~0.01 m cell-offset error at the 0.14 m corner-cell
    radius — well under the 0.10 m cell pitch.

    A ring buffer keeps the last ``(history_len−1)·stride + 1`` descriptors;
    the obs stacks ``[d_t, d_{t−stride}, …]`` newest-first
    (``history_len · F · P`` dims — 144 with the defaults). The ring advances
    once per control step (guarded by ``common_step_counter``); freshly-reset
    envs have every slot filled with the current descriptor, so a teleport
    never injects a phantom past.

    Critic-only: it is privileged terrain information the real robot does not
    have, so it must never be added to the actor group.
    """
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights  # [B, F, P] clearance = frame_z - hit_z
    asset: Entity = env.scene[asset_cfg.name]
    site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, F]
    ground = site_z.unsqueeze(-1) - heights  # [B, F, P] absolute ground z
    # Repair ray misses to ground = the foot's own z. Detect them from the RAW
    # distances (< 0 = no hit), never from the substituted clearance values,
    # which differ by miss mode (partial miss -> max_distance sentinel, a fake
    # 10 m hole; all rays of a frame missing -> frame_z, fake ground at z=0).
    miss = (sensor.data.distances < 0).view_as(heights)
    # Non-finite rays/sites (a degenerate cast, or a pose the solver blew up
    # this step) are repaired too: ``d`` goes into a ring buffer that outlives
    # the step, so one NaN would otherwise sit in the history for up to
    # ``(history_len-1)*stride`` steps. Reset ground to the foot's own z, or to
    # 0 if the foot itself is non-finite (the env is reset next step by the
    # ``nan_detection`` termination).
    site_z = torch.nan_to_num(site_z, nan=0.0, posinf=0.0, neginf=0.0)
    miss = miss | ~torch.isfinite(ground)
    ground = torch.where(miss, site_z.unsqueeze(-1).expand_as(ground), ground)

    num_envs, num_feet, num_pts = ground.shape
    # Centre cell = under-foot height (odd-sized symmetric grid, so the
    # zero-offset ray is at index P//2); patch is relative to the mean of the
    # four under-foot heights.
    centre = ground[:, :, num_pts // 2]  # [B, F]
    mean_ground = centre.mean(dim=1).view(num_envs, 1, 1)
    d = (ground - mean_ground).reshape(num_envs, num_feet * num_pts)  # [B, F·P]

    desc_dim = d.shape[1]
    buf_len = (history_len - 1) * stride + 1
    buf = getattr(env, "_xt_foot_terrain_hist_buf", None)
    step_now = int(env.common_step_counter)
    just_reset = env.episode_length_buf <= 1
    if buf is None or buf.shape[0] != num_envs or buf.shape[1] != buf_len or buf.shape[2] != desc_dim:
        buf = d.unsqueeze(1).expand(num_envs, buf_len, desc_dim).contiguous()
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    elif getattr(env, "_xt_foot_terrain_hist_step", None) != step_now:
        buf = torch.cat([d.unsqueeze(1), buf[:, :-1]], dim=1)
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    else:
        # Repeat compute within the same control step: don't advance the ring,
        # but envs reset since the first compute still purge their history.
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)

    idx = torch.arange(0, history_len * stride, stride, device=env.device)
    return buf[:, idx, :].reshape(num_envs, history_len * desc_dim)


def payload_system_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    mass_norm: float = 20.0,
    system_mass_norm: float = 40.0,
    com_norm: tuple[float, float, float] = (0.30, 0.20, 0.25),
    inertia_norm: float = 1.0,
) -> torch.Tensor:
    """Normalized payload/system descriptor for the CRITIC only (8 values).

    Layout and normalizers::

        [0]    applied payload mass / 20
        [1]    total system mass / 40
        [2:5]  system COM in the base body frame / (0.30, 0.20, 0.25)
        [5:8]  system principal moments / 1.0

    Read straight off the randomized MuJoCo model: the live payload path
    (``pseudo_inertia_with_zero_frac``) declares ``body_mass`` / ``body_ipos`` /
    ``body_inertia`` / ``body_iquat`` via ``requires_model_fields``, so the
    composite base body already carries the perturbed mass, COM and moments.

    "Applied payload mass" is the base body's mass ABOVE its pristine value
    (``sim.get_default_field``, the pre-randomization compiled model — not the
    live per-env array). It is SIGNED: a draw that scales the base down makes it
    negative, and nothing downstream assumes a sign.
    """
    asset: Entity = env.scene[asset_cfg.name]
    row = getattr(env, "_xt_payload_obs_row", None)
    if row is None:
        name = asset_cfg.body_names[0] if asset_cfg.body_names else "base"
        local_idx = list(asset.body_names).index(name)
        row = int(asset.indexing.body_ids[local_idx])
        env._xt_payload_obs_row = row

    model = env.sim.model
    # Pristine (pre-randomization) masses, shape [nbody]; the live arrays are
    # per-env, shape [num_envs, nbody].
    default_mass = env.sim.get_default_field("body_mass")

    base_mass = model.body_mass[:, row]                       # [B]
    payload = (base_mass - default_mass[row])[:, None] / mass_norm

    body_ids = asset.indexing.body_ids
    system_mass = model.body_mass[:, body_ids].sum(dim=1, keepdim=True)
    system_mass = system_mass / system_mass_norm

    com = model.body_ipos[:, row, :] / torch.tensor(
        com_norm, device=env.device, dtype=torch.float32
    )
    inertia = model.body_inertia[:, row, :] / inertia_norm

    return torch.cat((payload, system_mass, com, inertia), dim=1)


def gait_phase(env, freq: float, offset: float = 0.0) -> torch.Tensor:
    """Gait phase in [0, 1): ``frac(f * t + offset)``, t = time since reset.

    ``t = episode_length_buf * step_dt``: 0 on the observation right after a
    reset, +1 step per policy tick -- the same counter the submitted
    ``final.pt`` keeps (``StatefulHistoryPolicy.clock_period_steps``).
    """
    t = env.episode_length_buf.to(torch.float32) * float(env.step_dt)
    return torch.frac(t * float(freq) + float(offset))


def gait_clock(env, freq: float) -> torch.Tensor:
    """(sin, cos) of the gait phase, [B, 2] (changelog 26)."""
    ph = 2.0 * torch.pi * gait_phase(env, freq)
    return torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1)
