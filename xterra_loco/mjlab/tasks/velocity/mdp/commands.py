"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the actor obs contract (``command`` first,
3-dim) stays untouched.

Also home to :class:`XTerraVelocityCommand`, mjlab's velocity command plus the
sampling lanes and per-axis tracking accumulators the speed curriculum reads.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class UniformBasePoseCommand(CommandTerm):
    """Uniform base-pose command ``(height, pitch, roll)``.

    * ``height`` is TERRAIN-RELATIVE (metres above the local ground) — the
      tracking reward measures it against a terrain-clearance sensor, so the
      same command semantics carry from flat to uneven terrain.
    * ``pitch``/``roll`` are gravity-referenced (rad): the commanded trunk
      attitude relative to the world horizontal. Sign convention: positive
      ``pitch`` tips the base ``+x`` axis DOWNWARD (projected-gravity x goes
      positive); positive ``roll`` tips ``+y`` downward.

    Sampling lanes per resample (in precedence order):

    1. ``rel_default_envs`` pinned to the nominal pose ``(default_height, 0, 0)``.
    2. Of the rest, ``rel_level_envs`` get zero pitch/roll (pure height cmd).
    3. The remainder sample all three uniformly from ``ranges``.
    """

    cfg: UniformBasePoseCommandCfg

    def __init__(self, cfg: UniformBasePoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # command[:, 0] is a DEVIATION from cfg.default_height (nominal); 0 = nominal.
        self.pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_orientation"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            f"UniformBasePoseCommand:\n"
            f"\theight range: {self.cfg.ranges.height} (default {self.cfg.default_height})\n"
            f"\tpitch range: {self.cfg.ranges.pitch}\n"
            f"\troll range: {self.cfg.ranges.roll}"
        )

    @property
    def command(self) -> torch.Tensor:
        """The commanded base pose ``[N, 3] = (height, pitch, roll)``."""
        return self.pose_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pitch)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.roll)
        # Lane 2: zero pitch/roll (pure height commands).
        level = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_level_envs
        self.pose_command_b[env_ids[level], 1:] = 0.0
        # Lane 1: pinned nominal pose.
        nominal = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_default_envs
        nominal_ids = env_ids[nominal]
        self.pose_command_b[nominal_ids, 0] = 0.0  # 0 deviation = nominal height
        self.pose_command_b[nominal_ids, 1:] = 0.0

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        # Terrain-relative height from the base clearance sensor; world z is
        # the flat-ground-exact fallback.
        base_z = self.robot.data.root_link_pos_w[:, 2]
        if self.cfg.height_sensor_name is not None:
            sensor = self._env.scene[self.cfg.height_sensor_name]
            height = sensor.data.heights.mean(dim=1)
        else:
            height = base_z
        # command[:, 0] is a deviation; target height = nominal + deviation.
        target_h = self.cfg.default_height + self.pose_command_b[:, 0]
        self.metrics["error_height"] = torch.abs(height - target_h)
        # Projected gravity vs the commanded-attitude gravity target
        # (see mdp.rewards.orientation_command_terrain_relative).
        pitch_cmd, roll_cmd = self.pose_command_b[:, 1], self.pose_command_b[:, 2]
        g_target_x = torch.sin(pitch_cmd)
        g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
        g = self.robot.data.projected_gravity_b
        self.metrics["error_orientation"] = torch.sqrt(
            torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)
        )


@dataclass(kw_only=True)
class UniformBasePoseCommandCfg(CommandTermCfg):
    """Config for :class:`UniformBasePoseCommand`."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        height: tuple[float, float] = (0.20, 0.45)
        """Height command bounds [m] — a DEVIATION from ``default_height``;
        0 = the nominal stance height."""
        pitch: tuple[float, float] = (-0.3, 0.3)
        """Pitch command bounds [rad]; positive tips +x downward."""
        roll: tuple[float, float] = (-0.2, 0.2)
        """Roll command bounds [rad]; positive tips +y downward."""

    ranges: Ranges = field(default_factory=Ranges)

    default_height: float = 0.38
    """Nominal terrain-relative stance height [m] the height command deviates
    from. NOT itself a command value — the nominal command is 0."""

    rel_default_envs: float = 0.3
    """Fraction of envs pinned to the nominal pose each resample."""

    rel_level_envs: float = 0.5
    """Fraction of non-pinned envs with zero pitch/roll (pure height cmd)."""

    height_sensor_name: str | None = None
    """``TerrainHeightSensor`` used for the measured-height metric (terrain-
    relative). None falls back to world z — exact on flat ground."""

    def build(self, env: ManagerBasedRlEnv) -> UniformBasePoseCommand:
        return UniformBasePoseCommand(self, env)


class XTerraVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command + commanded-net-displacement metrics.

    Accumulates the WORLD-frame displacement the command stream asked for:
    ``expected_net_{dx,dy} += R(yaw_t) @ cmd_xy * dt`` each step (raw metres,
    unlike the normalized ``error_vel_*`` metrics); the tracking curriculum's
    traversal exam compares actual net displacement against it. Uses the
    ACTUAL yaw, so circling or spinning collapses the expected net toward
    zero. Zeroed per episode by the standard metric reset; the curriculum
    reads pre-zero values.
    """

    def __init__(self, cfg: "XTerraVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()
        # Per-step tracking-error accumulators for the speed curriculum's gate.
        # MOVING excludes standing/low-command steps so a standing leg cannot
        # deflate the promotion signal. BAND accumulators are PER AXIS: a step
        # enters axis a's band when |cmd_a| is near THAT axis's own cap, and only
        # the axis-a error component is scored. Both an error sum and a
        # COMMAND-MAGNITUDE sum are kept so the curriculum forms a pooled
        # RELATIVE error (sum|err| / sum|cmd|); an absolute threshold silently
        # tightens as the cap grows (0.35 m/s is 36% at cap 1.0, 22% at cap 1.7).
        # Divided in mdp.curriculums.speed_levels; zeroed per episode by the
        # standard metric reset (the curriculum reads pre-zero values).
        self.metrics["moving_err_sum"] = z()
        self.metrics["moving_cnt"] = z()
        # TWO bands per axis. The HIGH band feeds the promotion gate. Each band
        # carries its own error statistic and its own std coefficient (see
        # mdp.curriculums), so slow-speed tracking sets the std used for slow
        # commands instead of inheriting one fitted on 3-4 m/s behaviour.
        for _a in ("x", "y", "yaw"):
            for _b in ("band", "lo"):
                self.metrics[f"{_b}_{_a}_err"] = z()
                self.metrics[f"{_b}_{_a}_mag"] = z()
                self.metrics[f"{_b}_{_a}_cnt"] = z()
        # PROBE lane (E2): a small fraction of envs get a command ABOVE their own
        # cap on ONE axis. They train normally but never certify (excluded from
        # every band accumulator below), so the cap is not a hard ceiling on
        # experience. Bounded by ``probe_gain``/``probe_abs``; one axis per env,
        # so probing cannot walk the box to a 3-axis corner.
        self.is_probe_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_lowspeed_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_spin_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Turn-at-speed lane (cl 47) and its pending mid-leg yaw flip.
        self.is_turn_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.turn_flip_left = torch.full((self.num_envs,), -1.0, device=self.device)
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        # Gear-shift lane: a pending mid-leg step in the forward command.
        self.is_shift_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.shift_time_left = torch.zeros(self.num_envs, device=self.device)
        self.shift_delta = torch.zeros(self.num_envs, device=self.device)
        # Changelog 51: brake lane (at-cap envs only): a pending mid-leg drop
        # of the forward target from the sprint to a low speed.
        self.is_brake_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.brake_time_left = torch.zeros(self.num_envs, device=self.device)
        self.brake_target = torch.zeros(self.num_envs, device=self.device)
        # Adaptive Command Scheduling (Tao et al. 2026, arXiv:2609.13289,
        # Eq. 8). The lanes choose a TARGET forward speed per env; ACS envs
        # receive ``clip(target, v_x - dv, v_x + dv)`` every step instead, so
        # the command never runs more than ``acs_delta_v`` ahead of (or
        # behind) the robot's current forward body velocity.
        self.acs_target_x = torch.zeros(self.num_envs, device=self.device)
        self.is_acs_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Command-leg counter (changelog 22). Bumped once per env on every
        # resample (reset included) and on the gear-shift lane's mid-leg step,
        # i.e. whenever the TARGET changes. ACS's per-step rewrite of the
        # delivered command does NOT bump it. Rewards that keep per-leg state
        # (directional_progress, track_avg_lin_vel_xy, speed_error_closure)
        # read this instead of testing ``cmd != prev_cmd``, which under ACS
        # fires every step and zeroed their income.
        self.leg_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # cl 49: top-speed probe (read-only; see cfg.speed_probe). Window
        # sums live on the device and are read once per report by
        # mdp.curriculums.speed_probe, so the probe costs no host sync per step.
        self.probe_age = z()               # seconds since the target last changed
        self.probe_leg_sum = z()           # this leg's counted v_x sum
        self.probe_leg_cmd = z()           # this leg's counted command sum
        self.probe_leg_n = z()             # this leg's counted steps
        # [steps, sum v, sum v^2, sum cmd, n v>=8.0, n v>=8.5, legs, sum leg mean,
        #  dash legs ended by a fall, dash legs ended (any reason)]
        self.probe_win = torch.zeros(10, device=self.device)
        self.probe_hist_lo, self.probe_hist_dv = 3.0, 0.05
        self.probe_hist = torch.zeros(200, device=self.device)   # leg means 3.0-13.0 m/s
        # cl 65: pure sideways lane and the command-rate limiter. The lanes
        # write TARGETS into vel_command_b; the policy and the rewards read
        # ``command`` = vel_command_out, the target slewed at
        # ``cmd_rate_limit`` (the exported final.pt applies the same limiter,
        # models.StatefulHistoryPolicy), so a step command never reaches the
        # policy. cmd_settled_s = seconds the output has equalled the target.
        self.is_lateral_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.vel_command_out = torch.zeros(self.num_envs, 3, device=self.device)
        self.cmd_settled_s = z()
        if cfg.rel_probe_envs > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if cfg.rel_atcap_envs > 0.0 and cfg.init_velocity_prob:
            # Same desync: the at-cap lane rewrites vel_command_b after super()
            # seeded the root velocity from the pre-pin command.
            raise ValueError(
                "XTerraVelocityCommand: rel_atcap_envs and init_velocity_prob "
                "cannot both be enabled."
            )

    @property
    def command(self) -> torch.Tensor:
        """What the policy observes and the rewards score: the rate-limited
        target when ``cmd_rate_limit`` is set, else the target itself."""
        if self.cfg.cmd_rate_limit is None:
            return self.vel_command_b
        return self.vel_command_out

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)
        # A new episode starts at rest, as the evaluator's robot does.
        self.vel_command_out[env_ids] = 0.0
        self.cmd_settled_s[env_ids] = 0.0
        return extras

    def _apply_rate_limit(self) -> None:
        """cl 65: slew vel_command_out toward vel_command_b, per axis at most
        ``cmd_rate_limit`` * step_dt per policy step. Same law as
        ``StatefulHistoryPolicy._limit_command`` in the exported policy."""
        rate = self.cfg.cmd_rate_limit
        if rate is None:
            return
        dt = float(self._env.step_dt)
        step = self.vel_command_out.new_tensor([float(r) * dt for r in rate])
        target = torch.nan_to_num(self.vel_command_b, nan=0.0)
        delta = torch.maximum(torch.minimum(target - self.vel_command_out, step), -step)
        self.vel_command_out = self.vel_command_out + delta
        settled = (target - self.vel_command_out).abs().amax(dim=1) < 1e-4
        self.cmd_settled_s = torch.where(settled, self.cmd_settled_s + dt,
                                         torch.zeros_like(self.cmd_settled_s))

    def _terrain_cap_x(self) -> torch.Tensor | None:
        """Per-env forward ceiling set by the terrain column the env lives on
        (``cfg.terrain_x_caps``), ``inf`` on unlisted columns. ``None`` when
        the lane is off or the scene has no such columns (flat-only / play
        scenes), so those behave exactly as before."""
        caps = self.cfg.terrain_x_caps
        if not caps:
            return None
        terrain = getattr(self._env.scene, "terrain", None)
        types = getattr(terrain, "terrain_types", None)
        origins = getattr(terrain, "terrain_origins", None)
        if types is None or origins is None or origins.shape[1] <= max(caps):
            return None
        table = getattr(self, "_terrain_cap_table", None)
        if table is None or table.shape[0] != origins.shape[1]:
            table = torch.full((origins.shape[1],), float("inf"), device=self.device)
            for col, cap in caps.items():
                table[int(col)] = float(cap)
            self._terrain_cap_table = table
        return table[types.to(self.device).long()]

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, ``[num_envs]`` each.

        The speed curriculum rewrites ``cfg.ranges.lin_vel_x`` for the whole
        fleet; envs on a terrain column listed in ``cfg.terrain_x_caps`` are
        held to the lower of the two.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        cap_x = one * float(rng.lin_vel_x[1])
        terrain_cap = self._terrain_cap_x()
        if terrain_cap is not None:
            cap_x = torch.minimum(cap_x, terrain_cap)
        return (
            cap_x,
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _probe_flush(self, ids: torch.Tensor) -> None:
        """cl 49: close the dash leg of ``ids`` (its target is changing)."""
        if not hasattr(self, "probe_leg_n") or ids.numel() == 0:
            return
        n = self.probe_leg_n[ids]
        self.probe_win[9] += (n > 0).sum()
        done = n * self._env.step_dt >= float(self.cfg.probe_min_leg_s)
        if bool(done.any()):
            m = self.probe_leg_sum[ids][done] / n[done]
            self.probe_win[6] += done.sum()
            self.probe_win[7] += m.sum()
            b = ((m - self.probe_hist_lo) / self.probe_hist_dv).long().clamp(0, self.probe_hist.numel() - 1)
            self.probe_hist.index_add_(0, b, torch.ones_like(m))
        self.probe_leg_sum[ids] = 0.0
        self.probe_leg_cmd[ids] = 0.0
        self.probe_leg_n[ids] = 0.0
        self.probe_age[ids] = 0.0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._probe_flush(env_ids)
        self._sample_command(env_ids)
        if env_ids.numel() == 0:
            return
        if hasattr(self, "leg_id"):
            self.leg_id[env_ids] += 1
        # ACS: whatever the lanes sampled becomes this env's target; the
        # delivered command is limited around the current velocity in
        # ``_apply_acs``. Standing and probe envs are left out (a probe is
        # commanded past its cap on purpose and is not scored).
        self.acs_target_x[env_ids] = self.vel_command_b[env_ids, 0]
        self.is_acs_env[env_ids] = False
        if self.cfg.acs_delta_v is not None and float(self.cfg.rel_acs_envs) > 0.0:
            sel = torch.rand(env_ids.numel(), device=self.device) <= float(
                self.cfg.rel_acs_envs
            )
            sel &= ~self.is_standing_env[env_ids] & ~self.is_probe_env[env_ids]
            sel &= ~self.is_lateral_env[env_ids]
            self.is_acs_env[env_ids[sel]] = True
        if self.cfg.lateral_stairs_column is not None:
            on_stairs = self._env.scene.terrain.terrain_types[env_ids] == self.cfg.lateral_stairs_column
            stair_ids = env_ids[on_stairs]
            self._disable_sampled_lanes(stair_ids)
            self._set_lateral_stair_command(stair_ids)
        if self.cfg.long_slope_column is not None:
            on_ramp = self._env.scene.terrain.terrain_types[env_ids] == self.cfg.long_slope_column
            ids = env_ids[on_ramp]
            self._disable_sampled_lanes(ids)
            self._set_long_slope_command(ids)

    def _disable_sampled_lanes(self, ids: torch.Tensor) -> None:
        for mask in (self.is_heading_env, self.is_standing_env, self.is_forward_env,
                     self.is_shift_env, self.is_brake_env, self.is_turn_env,
                     self.is_acs_env, self.is_atcap_env, self.is_probe_env,
                     self.is_lowspeed_env, self.is_spin_env, self.is_lateral_env):
            mask[ids] = False

    def _set_long_slope_command(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        mode = self._env._xt_long_slope_mode[ids]
        elapsed = self._env.episode_length_buf[ids] * self._env.step_dt
        targets = self.vel_command_b.new_tensor([5.0, 5.0, 5.0, 9.5, -1.0, 2.5, 3.5, 7.5, 0.0, -1.0])
        vx = torch.where((mode == 2) | (mode == 7), self._env._xt_long_slope_speed[ids], targets[mode])
        turn = ((mode == 5) & (elapsed >= 8.0)) | (mode == 8)
        brake = (mode == 6) & (elapsed >= 8.0)
        self.vel_command_b[ids, 0] = torch.where(turn | brake, 0.0, vx)
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_b[ids, 2] = turn * torch.where(ids % 2 == 0, 1.0, -1.0)
        self.vel_command_w[ids] = self.vel_command_b[ids]

    def _set_lateral_stair_command(self, ids: torch.Tensor) -> None:
        # Even IDs spawn at -pi/2. Positive body-y then points uphill (+world x).
        travelled = self.robot.data.root_link_pos_w[ids, 0] - self._env.scene.env_origins[ids, 0]
        lateral = torch.where(ids % 2 == 0, 1.0, -1.0)
        self.vel_command_b[ids, 0] = 0.0
        self.vel_command_b[ids, 1] = torch.where(travelled < self.cfg.lateral_stairs_stop_x, lateral, 0.0)
        self.vel_command_b[ids, 2] = 0.0
        if self.cfg.train_reverse_stairs:
            reverse = ids % 5 == 0
            self.vel_command_b[ids, 0] = -(reverse & (travelled < self.cfg.lateral_stairs_stop_x)).float()
            self.vel_command_b[ids[reverse], 1] = 0.0

    def _sample_command(self, env_ids: torch.Tensor) -> None:
        """Every lane's sampling (was ``_resample_command`` before ACS)."""
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- terrain speed cap ----
        # Upstream sampled forward speed on the fleet-wide box. An env on a
        # capped terrain column gets its forward commands rescaled into its
        # own box, so they stay uniform on (0, its cap) instead of piling up
        # at the cap. Reverse commands are untouched (that edge does not ramp).
        fleet_cap = float(self.cfg.ranges.lin_vel_x[1])
        cap_env = caps[0][env_ids]
        low = cap_env < fleet_cap
        if fleet_cap > 0.0 and torch.any(low):
            vx = self.vel_command_b[env_ids, 0]
            scaled = torch.where(low & (vx > 0.0), vx * cap_env / fleet_cap, vx)
            self.vel_command_b[env_ids, 0] = scaled
            self.vel_command_w[env_ids, 0] = scaled

        # ---- straight-dash lane ----
        # Upstream forward envs get v_y = w_z = 0, but half of them are also
        # heading envs, whose yaw command is rewritten every step to steer the
        # robot back onto a heading target. That loop hides heading drift from
        # the policy: the COMMAND does the straightening. A radio transmitter
        # has no such loop, so a pure-forward stick must go straight by itself.
        if self.cfg.forward_envs_hold_heading:
            fwd = env_ids[self.is_forward_env[env_ids]]
            self.is_heading_env[fwd] = False
            self.vel_command_b[fwd, 2] = 0.0

        # ---- at-cap lane ----
        # Uniform sampling on (-x_reverse_abs, +cap_x) barely reaches the forward
        # edge the promotion gate certifies: at cap 5 with reverse 2 only ~7% of
        # samples land above 0.9*cap. This lane pins a fixed share of
        # non-standing envs to +cap_x each resample. Forward x only (the reverse
        # edge is fixed at -x_reverse_abs and does not ramp); y and yaw keep
        # their sampled values. These envs DO certify (unlike probe envs): they
        # sit inside the high band. ``atcap_band_frac`` widens the lane from the
        # cap point to uniform on [(1-f)*cap_x, cap_x] so the policy cannot learn
        # a point solution with a hole just beneath it; f=0 pins the cap exactly.
        self.is_atcap_env[env_ids] = False
        cap_frac = float(self.cfg.rel_atcap_envs)
        if cap_frac > 0.0:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                cap_ids = caps[0][ids]
                band = float(self.cfg.atcap_band_frac)
                if band > 0.0:
                    u = torch.rand_like(cap_ids)
                    self.vel_command_b[ids, 0] = cap_ids * (1.0 - band * u)
                else:
                    self.vel_command_b[ids, 0] = cap_ids
                if self.cfg.atcap_straight:
                    self.vel_command_b[ids, 1:] = 0.0
                    self.is_heading_env[ids] = False
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_atcap_env[ids] = True

        # ---- low-speed lane ----
        # Commands are uniform on [-cap, cap], so the slow band THINS OUT as the
        # curriculum widens: |cmd_x| < 0.5 is 50% of samples at cap 1.0, 12% at
        # cap 4.1, 5.7% at cap 7. This lane holds a fixed share of envs in the
        # slow band regardless of cap, rescaling the xy MAGNITUDE only (direction
        # preserved), so the forward-only and heading lanes keep their contracts.
        self.is_lowspeed_env[env_ids] = False
        lo_frac = float(self.cfg.rel_lowspeed_envs)
        if lo_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= lo_frac) & ~self.is_standing_env[
                env_ids
            ]
            sel &= ~self.is_atcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        # ---- spin-in-place lane ----
        # No other lane asks for |v_xy| = 0 with a real yaw command: heading
        # envs get yaw only while correcting a heading error, and uniform
        # sampling almost never lands near v = 0. A wheeled robot without a
        # steering joint turns in place by skid-steering (left wheels back,
        # right wheels forward), which it only learns if it is asked to.
        # Spin envs are taken out of heading control so the yaw holds.
        self.is_spin_env[env_ids] = False
        spin_frac = float(self.cfg.rel_spin_envs)
        if spin_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= spin_frac)
            sel &= ~self.is_standing_env[env_ids]
            sel &= ~self.is_atcap_env[env_ids]
            sel &= ~self.is_lowspeed_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                lo, hi = self.cfg.spin_range
                mag = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
                sign = torch.where(torch.rand_like(mag) < 0.5, -1.0, 1.0)
                self.vel_command_b[ids, 0] = 0.0
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = sign * mag
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_heading_env[ids] = False
                self.is_forward_env[ids] = False
                self.is_spin_env[ids] = True

        # ---- pure sideways lane (cl 65) ----
        # big_bad (cl 64 recipe) stopped tracking v_y: every special lane zeroed
        # it and uniform sampling paired any v_y with a dominant v_x. This lane
        # holds a fixed share of envs at v_x = w_z = 0, |v_y| uniform on
        # ``lateral_range`` (capped by the y range), both signs.
        self.is_lateral_env[env_ids] = False
        lat_frac = float(self.cfg.rel_lateral_envs)
        if lat_frac > 0.0:
            sel = torch.rand(n, device=self.device) <= lat_frac
            sel &= ~self.is_standing_env[env_ids]
            sel &= ~self.is_atcap_env[env_ids]
            sel &= ~self.is_lowspeed_env[env_ids]
            sel &= ~self.is_spin_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                lo, hi = self.cfg.lateral_range
                hi_ids = torch.clamp(caps[1][ids], max=float(hi))
                lo_ids = torch.minimum(torch.full_like(hi_ids, float(lo)), hi_ids)
                mag = lo_ids + torch.rand_like(hi_ids) * (hi_ids - lo_ids)
                sign = torch.where(torch.rand_like(mag) < 0.5, -1.0, 1.0)
                self.vel_command_b[ids, 0] = 0.0
                self.vel_command_b[ids, 1] = sign * mag
                self.vel_command_b[ids, 2] = 0.0
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_heading_env[ids] = False
                self.is_forward_env[ids] = False
                self.is_lateral_env[ids] = True

        # ---- turn-at-speed lane (cl 47) ----
        # Uniform sampling pairs a fast v_x with a yaw that the centrifugal cap
        # then clips to its edge, plus a random v_y (up to 1 m/s at 9 m/s), and
        # half the envs are heading-controlled: real "drive fast AND turn"
        # legs are rare. This lane asks for exactly that, the way a
        # transmitter does: forward stick + turn stick held, no side stick.
        self.is_turn_env[env_ids] = False
        self.turn_flip_left[env_ids] = -1.0
        turn_frac = float(self.cfg.rel_turn_envs)
        a_max = self.cfg.max_centripetal_accel
        if turn_frac > 0.0 and a_max is not None:
            sel = torch.rand(n, device=self.device) <= turn_frac
            sel &= ~self.is_standing_env[env_ids]
            sel &= ~self.is_atcap_env[env_ids]
            sel &= ~self.is_lowspeed_env[env_ids]
            sel &= ~self.is_spin_env[env_ids]
            sel &= ~self.is_lateral_env[env_ids]
            ids = env_ids[sel]
            cap_ids = caps[0][ids] if ids.numel() > 0 else None
            if ids.numel() > 0:
                vmin = float(self.cfg.turn_speed_min)
                ok = cap_ids > vmin + 0.5          # the cap must allow real speed
                ids, cap_ids = ids[ok], cap_ids[ok]
            if ids.numel() > 0:
                m = ids.numel()
                vx = vmin + torch.rand(m, device=self.device) * (cap_ids - vmin)
                wz = self._turn_yaw(vx, m)
                self.vel_command_b[ids, 0] = vx
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = wz
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_heading_env[ids] = False
                self.is_forward_env[ids] = False
                self.is_turn_env[ids] = True
                t_lo, t_hi = self.cfg.turn_flip_time_range
                flip = torch.rand(m, device=self.device) < float(self.cfg.turn_flip_prob)
                t = t_lo + torch.rand(m, device=self.device) * (t_hi - t_lo)
                self.turn_flip_left[ids] = torch.where(flip, t, torch.full_like(t, -1.0))

        # ---- gear-shift lane ----
        # Commands are otherwise constant for a whole 10 s leg and a resample
        # changes speed, heading and yaw together, so the policy almost never
        # sees what a transmitter does all the time: the forward stick moving
        # while everything else holds. This lane arms ONE mid-leg step in v_x
        # (applied in _update_command); v_y, w_z and the heading target keep
        # their values. At-cap envs are left out so the promotion gate still
        # measures steady tracking at the cap.
        self.is_shift_env[env_ids] = False
        shift_frac = float(self.cfg.rel_shift_envs)
        if shift_frac > 0.0:
            sel = torch.rand(n, device=self.device) <= shift_frac
            sel &= ~self.is_standing_env[env_ids]
            sel &= ~self.is_atcap_env[env_ids]
            sel &= ~self.is_spin_env[env_ids]
            sel &= ~self.is_lateral_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                m = ids.numel()
                t_lo, t_hi = self.cfg.shift_time_range
                d_lo, d_hi = self.cfg.shift_delta_range
                self.shift_time_left[ids] = t_lo + torch.rand(m, device=self.device) * (t_hi - t_lo)
                mag = d_lo + torch.rand(m, device=self.device) * (d_hi - d_lo)
                up = torch.rand(m, device=self.device) < float(self.cfg.shift_up_prob)
                self.shift_delta[ids] = torch.where(up, mag, -mag)
                self.is_shift_env[ids] = True

        # ---- brake lane (cl 51) ----
        # At-cap envs only: after the sprint has settled, the forward target
        # drops to a low speed once (stick released). Nothing else teaches a
        # stop FROM TOP SPEED: shifts skip at-cap envs and step only 0.5-1.5.
        self.is_brake_env[env_ids] = False
        brake_frac = float(self.cfg.rel_brake_envs)
        if brake_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= brake_frac) & self.is_atcap_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                m = ids.numel()
                t_lo, t_hi = self.cfg.brake_time_range
                v_lo, v_hi = self.cfg.brake_to_range
                self.brake_time_left[ids] = t_lo + torch.rand(m, device=self.device) * (t_hi - t_lo)
                self.brake_target[ids] = v_lo + torch.rand(m, device=self.device) * (v_hi - v_lo)
                self.is_brake_env[ids] = True

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(self.cfg.rel_probe_envs)
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
        sel &= ~self.is_spin_env[env_ids]
        sel &= ~self.is_lateral_env[env_ids]
        sel &= ~self.is_turn_env[env_ids]
        axis = torch.randint(0, 3, (n,), device=self.device)
        # Forward-only envs zero y and yaw, so only an x probe survives them.
        sel &= ~(self.is_forward_env[env_ids] & (axis != 0))
        # Heading envs' yaw command is overwritten every step by the heading
        # controller, so a yaw probe there is discarded.
        sel &= ~(self.is_heading_env[env_ids] & (axis == 2))
        ids, ax = env_ids[sel], axis[sel]
        if ids.numel() == 0:
            return
        cap_sel = torch.stack([c[ids] for c in caps], dim=1).gather(
            1, ax.unsqueeze(1)
        ).squeeze(1)
        hi = torch.minimum(
            float(self.cfg.probe_gain) * cap_sel, cap_sel + float(self.cfg.probe_abs)
        )
        lo = torch.minimum(cap_sel, hi)
        mag = lo + torch.rand_like(lo) * (hi - lo)
        # keep the forward lane's positive-x contract
        neg = (torch.rand_like(mag) < 0.5) & ~(self.is_forward_env[ids] & (ax == 0))
        mag = torch.where(neg, -mag, mag)
        self.vel_command_b[ids] = self.vel_command_b[ids].scatter(
            1, ax.unsqueeze(1), mag.unsqueeze(1)
        )
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = ax

    def _turn_yaw(self, vx: torch.Tensor, m: int) -> torch.Tensor:
        """Held yaw for the turn lane: +-u * a_max / v_x, u ~ turn_accel_frac."""
        lo, hi = self.cfg.turn_accel_frac
        u = lo + torch.rand(m, device=self.device) * (hi - lo)
        wz = u * float(self.cfg.max_centripetal_accel) / vx.clamp(
            min=float(self.cfg.centripetal_min_speed))
        wz_lim = max(abs(float(r)) for r in self.cfg.ranges.ang_vel_z)
        if wz_lim > 0.0:
            wz = wz.clamp(max=wz_lim)
        sign = torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
        return sign * wz

    def _apply_turn_flip(self) -> None:
        """Fire the armed mid-leg yaw change of the turn lane (once): the
        opposite direction at a fresh share of the cap -- an S-curve."""
        if not hasattr(self, "is_turn_env") or not bool(self.is_turn_env.any()):
            return
        armed = self.is_turn_env & (self.turn_flip_left > 0.0)
        if not bool(armed.any()):
            return
        self.turn_flip_left = torch.where(
            armed, self.turn_flip_left - self._env.step_dt, self.turn_flip_left)
        fire = armed & (self.turn_flip_left <= 0.0)
        ids = fire.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        vx = torch.where(self.is_acs_env[ids], self.acs_target_x[ids],
                         self.vel_command_b[ids, 0])
        old = self.vel_command_b[ids, 2]
        new = self._turn_yaw(vx.abs(), ids.numel()).abs()
        new = torch.where(old > 0, -new, new)
        self.vel_command_b[ids, 2] = new
        self.vel_command_w[ids, 2] = new
        self.turn_flip_left[ids] = -1.0
        self.leg_id[ids] += 1

    def _update_command(self) -> None:
        """Heading control (upstream), then the centrifugal yaw cap.

        Turning at ``w_z`` while driving at ``v_x`` needs a centripetal
        acceleration ``|v_x * w_z|`` from the wheels' lateral friction. Above
        ``mu * g`` the wheels slide and the robot spins out, so a command there
        is untrackable and teaches the policy nothing useful (Tao et al. 2026).
        The yaw command is clamped to ``max_centripetal_accel / max(|v_x|,
        centripetal_min_speed)``. Applied every step, so it also covers the
        heading envs whose yaw command the heading controller rewrites here.
        """
        super()._update_command()
        self._apply_gear_shift()
        self._apply_brake()
        self._apply_turn_flip()
        self._apply_acs()
        if self.cfg.lateral_stairs_column is not None:
            types = self._env.scene.terrain.terrain_types
            stair_ids = (types == self.cfg.lateral_stairs_column).nonzero(as_tuple=False).flatten()
            self._set_lateral_stair_command(stair_ids)
        if self.cfg.long_slope_column is not None:
            types = self._env.scene.terrain.terrain_types
            ramp_ids = (types == self.cfg.long_slope_column).nonzero(as_tuple=False).flatten()
            self._set_long_slope_command(ramp_ids)
        a_max = self.cfg.max_centripetal_accel
        if a_max is None:
            self._apply_rate_limit()
            return
        vx = self.vel_command_b[:, 0].abs().clamp(
            min=float(self.cfg.centripetal_min_speed)
        )
        max_wz = float(a_max) / vx
        # Also respect the configured yaw range, but only when it is a real
        # range: play/eval configs set it to (0, 0) and drive the command by
        # hand, and clamping to 0 there silently erased every yaw command.
        wz_lim = max(abs(float(r)) for r in self.cfg.ranges.ang_vel_z)
        if wz_lim > 0.0:
            max_wz = max_wz.clamp(max=wz_lim)
        self.vel_command_b[:, 2] = torch.maximum(
            torch.minimum(self.vel_command_b[:, 2], max_wz), -max_wz
        )
        self._apply_rate_limit()

    def _apply_gear_shift(self) -> None:
        """Fire the armed mid-leg v_x step of the gear-shift lane (once)."""
        if not torch.any(self.is_shift_env):
            return
        self.shift_time_left -= self._env.step_dt
        fire = self.is_shift_env & (self.shift_time_left <= 0.0)
        ids = fire.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        lo = float(self.cfg.ranges.lin_vel_x[0])
        hi = self._axis_caps()[0][ids]      # per env: fleet cap or terrain cap
        acs = self.is_acs_env[ids]
        # An ACS env shifts its TARGET; its delivered command then ramps to
        # it through ``_apply_acs`` like any other target.
        vx = torch.where(acs, self.acs_target_x[ids], self.vel_command_b[ids, 0])
        new = torch.minimum((vx + self.shift_delta[ids]).clamp(min=lo), hi)
        # Forward-lane envs keep their positive-x contract.
        new = torch.where(self.is_forward_env[ids], new.clamp(min=0.3), new)
        self.acs_target_x[ids] = new
        self.vel_command_b[ids, 0] = new
        self.vel_command_w[ids, 0] = new
        self.is_shift_env[ids] = False
        self.leg_id[ids] += 1               # a new target: a new leg
        self._probe_flush(ids)

    def _apply_brake(self) -> None:
        """cl 51: fire the armed sprint -> low-speed drop of the brake lane (once)."""
        if not torch.any(self.is_brake_env):
            return
        self.brake_time_left -= self._env.step_dt
        fire = self.is_brake_env & (self.brake_time_left <= 0.0)
        ids = fire.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        new = self.brake_target[ids]
        new = torch.where(self.is_forward_env[ids], new.clamp(min=0.3), new)
        self.acs_target_x[ids] = new
        self.vel_command_b[ids, 0] = new
        self.vel_command_w[ids, 0] = new
        self.is_brake_env[ids] = False
        # No longer a sprint: keep it out of the at-cap tracking statistics.
        self.is_atcap_env[ids] = False
        self.leg_id[ids] += 1
        self._probe_flush(ids)

    def _apply_acs(self) -> None:
        """Adaptive Command Scheduling, Tao et al. 2026 (arXiv:2609.13289) Eq. 8.

        ``v_cmd,x(t+1) in [v_x(t) - dv, v_x(t) + dv]``: each step, an ACS env's
        forward command is its target clipped into a window of half-width
        ``acs_delta_v`` around the CURRENT forward body velocity (simulator
        ``root_link_lin_vel_b``, the velocity the tracking rewards score). The
        command leads the robot by at most ``dv`` while it accelerates toward
        the target and trails it by at most ``dv`` while it slows down: no
        command is an infeasible jump, and no fixed acceleration profile is
        imposed. Runs after the gear shift and before the centrifugal yaw cap,
        so the cap sees the delivered forward command.
        """
        if self.cfg.acs_delta_v is None or not bool(self.is_acs_env.any()):
            return
        ids = self.is_acs_env.nonzero(as_tuple=False).flatten()
        v_x = torch.nan_to_num(self.robot.data.root_link_lin_vel_b[ids, 0], nan=0.0)
        dv = torch.full_like(v_x, float(self.cfg.acs_delta_v))
        if float(self.cfg.acs_delta_frac) > 0.0:
            dv = torch.clamp(
                float(self.cfg.acs_delta_frac) * v_x.abs(),
                min=float(self.cfg.acs_delta_v),
                max=max(float(self.cfg.acs_delta_max), float(self.cfg.acs_delta_v)),
            )
        new = torch.clamp(self.acs_target_x[ids], v_x - dv, v_x + dv)
        self.vel_command_b[ids, 0] = new
        self.vel_command_w[ids, 0] = new

    def _probe_step(self, cmd_x, v_x, cap_x, ok, dt) -> None:
        """cl 49: accumulate one step of the top-speed probe."""
        self.probe_age += dt
        flat = getattr(self, "_probe_flat", None)
        if flat is None:
            terrain = getattr(self._env.scene, "terrain", None)
            types = getattr(terrain, "terrain_types", None)
            cols = tuple(int(c) for c in self.cfg.probe_flat_cols)
            if types is None or not cols:
                flat = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            else:
                flat = torch.isin(types.to(self.device).long(),
                                  torch.as_tensor(cols, device=self.device))
            self._probe_flat = flat
        dash = (ok & flat
                & (cmd_x >= float(self.cfg.probe_cap_frac) * cap_x) & (cap_x >= 3.0)
                & (self.vel_command_b[:, 1].abs() < 0.05)
                & (self.vel_command_b[:, 2].abs() < 0.05)
                & (self.probe_age >= float(self.cfg.probe_settle_s)))
        f = dash.float()
        v = torch.where(dash, v_x, torch.zeros_like(v_x))
        c = torch.where(dash, cmd_x, torch.zeros_like(cmd_x))
        self.probe_leg_sum += v
        self.probe_leg_cmd += c
        self.probe_leg_n += f
        self.probe_win[:6] += torch.stack((f.sum(), v.sum(), (v * v).sum(), c.sum(),
                                           (dash & (v_x >= 8.0)).float().sum(),
                                           (dash & (v_x >= 8.5)).float().sum()))

    def _update_metrics(self) -> None:
        super()._update_metrics()
        yaw = torch.nan_to_num(self.robot.data.heading_w, nan=0.0)
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * vx - s * vy) * dt
        self.metrics["expected_net_dy"] += (s * vx + c * vy) * dt
        # moving-only 2-D error (fleet health signal, not a gate)
        v_xy = self.robot.data.root_link_lin_vel_b[:, :2]
        # ACS envs are scored against their TARGET, not the delivered command:
        # the delivered one never sits more than ``acs_delta_v`` from the
        # current velocity, so its error is capped at dv by construction
        # (0.1 relative at a 9.5 cap) and would pass the speed curriculum's
        # promotion gate whatever the robot actually reaches.
        cmd_x_eval = torch.where(
            self.is_acs_env, self.acs_target_x, self.vel_command_b[:, 0]
        )
        cmd_xy = torch.stack([cmd_x_eval, self.vel_command_b[:, 1]], dim=1)
        err = torch.norm(cmd_xy - v_xy, dim=1)
        # A non-finite body velocity (solver blow-up, reset by nan_detection
        # on the next step) must not enter these episode sums: the speed
        # curriculum pools them, and one NaN would make rel_err NaN and
        # silently skip that promotion decision.
        vel_ok = torch.isfinite(v_xy).all(dim=1) & torch.isfinite(
            self.robot.data.root_link_ang_vel_b[:, 2]
        )
        moving = (torch.norm(cmd_xy, dim=1) > 0.1) & vel_ok
        zero = torch.zeros_like(err)
        self.metrics["moving_err_sum"] += torch.where(moving, err, zero)
        self.metrics["moving_cnt"] += moving.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        certifies = ~self.is_probe_env & vel_ok
        # cl 47: turn-lane envs lose a little v_x to the turn by physics; they
        # are scored on yaw, not in the forward promotion band.
        certifies_x = certifies & ~getattr(self, "is_turn_env", torch.zeros_like(certifies))
        if self.cfg.speed_probe and hasattr(self, "probe_win"):
            self._probe_step(cmd_x_eval, v_xy[:, 0], cap_x, certifies_x, dt)
        for name, cmd_a, v_a, cap_a, ok in (
            ("x", cmd_x_eval, v_xy[:, 0], cap_x, certifies_x),
            ("y", self.vel_command_b[:, 1], v_xy[:, 1], cap_y, certifies),
            (
                "yaw",
                self.vel_command_b[:, 2],
                self.robot.data.root_link_ang_vel_b[:, 2],
                cap_yaw,
                # DIRECT-yaw envs only: a heading-controlled env's yaw command is
                # a closed-loop chase of a decaying heading error and enters the
                # yaw band only during the swing transient. Mixing it in pinned
                # rel_err_ema_yaw at 0.365, never near the 0.25 bar, freezing
                # cap_yaw at its floor.
                certifies & ~self.is_heading_env,
            ),
        ):
            err_a = (cmd_a - v_a).abs()
            mag_a = cmd_a.abs()
            # High-band threshold: 0.75*cap, floored at 0.5 so relative error
            # stays meaningful, CAPPED at 0.9*cap so the band stays reachable.
            # Without the ceiling an axis with cap <= 0.5 (e.g. cap_y at its 0.5
            # floor) has a threshold at or above its own cap: the band is never
            # entered, band_exposure pins at 0, and the cap never takes its exam.
            thr_a = torch.minimum(
                torch.clamp(0.75 * cap_a, min=0.5), 0.9 * cap_a
            )
            hi = (mag_a > thr_a) & ok
            # LOW band: slow but genuinely moving. The floor keeps out near-zero
            # commands; the ceiling keeps it disjoint from the high band at any cap.
            lo = (
                (mag_a > self.cfg.low_band_floor)
                & (mag_a < self.cfg.low_band_ceil)
                & ok
            )
            for tag, sel in (("band", hi), ("lo", lo)):
                self.metrics[f"{tag}_{name}_err"] += torch.where(sel, err_a, zero)
                self.metrics[f"{tag}_{name}_mag"] += torch.where(sel, mag_a, zero)
                self.metrics[f"{tag}_{name}_cnt"] += sel.float()


@dataclass(kw_only=True)
class XTerraVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` bound to :class:`XTerraVelocityCommand`."""

    rel_probe_envs: float = 0.0
    """Fraction of non-standing envs commanded ABOVE their cap on one axis.

    Probe envs train but never certify (excluded from every band accumulator).
    0.0 disables the lane.
    """
    probe_gain: float = 1.2
    """Multiplicative reach of a probe command over the env's own cap."""
    probe_abs: float = 0.5
    """Absolute reach (m/s or rad/s) of a probe over the cap. The tighter of
    ``probe_gain*cap`` and ``cap+probe_abs`` wins, and the axis max clips both."""

    rel_atcap_envs: float = 0.0
    """Fraction of non-standing envs pinned to the TOP of the forward envelope
    each resample — ``+cap_x``, or the top ``atcap_band_frac`` slice of it.

    x only (the reverse edge does not ramp); y and yaw keep their sampled
    values. Unlike the probe lane these envs DO certify. 0.0 disables the lane."""
    atcap_band_frac: float = 0.0
    atcap_straight: bool = False
    """Width of the at-cap lane as a FRACTION of ``cap_x``, sampled uniformly on
    ``[(1 - f) * cap_x, cap_x]``. 0.0 pins every lane env to the cap exactly.

    Every lane env still certifies at every ``f``: the band floor
    ``(1-f)*cap_x`` stays inside the high band ``|cmd_x| > max(0.75*cap_x, 0.5)``
    for any ``f <= 0.25``."""

    rel_lowspeed_envs: float = 0.0
    """Fraction of non-standing envs held in the SLOW band regardless of cap
    (the band thins out as the envelope widens). 0.0 disables the lane."""
    lowspeed_range: tuple[float, float] = (0.15, 0.5)
    """Commanded ``||cmd_xy||`` range for the low-speed lane (m/s)."""
    low_band_floor: float = 0.15
    """Lower edge of the LOW measurement band (below this a relative error is
    meaningless)."""
    low_band_ceil: float = 0.5
    """Upper edge of the LOW band [m/s] -- ABSOLUTE, not a fraction of the cap.
    Disjoint from the high band at every cap because that band carries its own
    0.5 absolute floor (``max(0.75*cap, 0.5)``)."""

    rel_spin_envs: float = 0.0
    """Fraction of non-standing envs commanded to TURN IN PLACE each resample:
    ``v_xy = 0`` and ``|w_z|`` uniform on ``spin_range`` with a random sign.
    Taken out of heading control. 0.0 disables the lane."""
    spin_range: tuple[float, float] = (0.3, 1.0)
    """``|w_z|`` range [rad/s] for the spin lane."""

    rel_turn_envs: float = 0.0
    """Changelog 47: fraction of non-standing envs that TURN AT SPEED each
    resample: v_x uniform on [turn_speed_min, own cap], v_y = 0, and a held
    yaw ``w_z = +-u * max_centripetal_accel / v_x`` with u uniform on
    ``turn_accel_frac`` (clipped to the yaw range), i.e. 35-100 % of the
    lateral-acceleration cap the policy is allowed. Taken out of heading
    control (a held transmitter stick, not a heading loop) and out of the x
    promotion band (turning costs a little forward speed by physics; it must
    not hold back the speed curriculum or the cl 44 gallop gate). 0 = off."""
    turn_speed_min: float = 2.0
    """Lowest forward speed of the turn lane [m/s] (below it the spin and
    ordinary lanes already cover turning)."""
    turn_accel_frac: tuple[float, float] = (0.35, 1.0)
    """Share of ``max_centripetal_accel`` the turn lane asks for."""
    turn_flip_prob: float = 0.5
    """Probability a turn-lane leg gets ONE mid-leg yaw change (new share of
    the cap, sign flipped: an S-curve / slalom), ``turn_flip_time_range`` s
    into the leg."""
    turn_flip_time_range: tuple[float, float] = (2.0, 6.0)

    forward_envs_hold_heading: bool = False
    """Take forward-lane envs (``rel_forward_envs``: v_y = w_z = 0) out of
    heading control, so their yaw command stays exactly 0 for the whole leg
    instead of being steered by the heading loop. Needed for the
    ``straight_line_goal`` reward: with the loop on, the command corrects the
    drift and the policy never has to."""

    rel_shift_envs: float = 0.0
    """Fraction of moving envs that get ONE mid-leg step in the forward command
    (v_y, w_z and heading unchanged): the transmitter's stick moving while the
    robot is already rolling. 0.0 disables the lane."""
    shift_time_range: tuple[float, float] = (2.0, 6.0)
    """When the step fires, seconds after the resample."""
    shift_delta_range: tuple[float, float] = (0.5, 1.5)
    """Size of the step |dv_x| [m/s]; the result is clipped to the live
    ``lin_vel_x`` range, so it never exceeds the speed cap."""
    shift_up_prob: float = 0.7
    """Probability the step is an upshift (the rest are downshifts)."""

    rel_brake_envs: float = 0.0
    """Changelog 51: fraction of AT-CAP envs whose forward target drops once,
    mid-leg, to ``brake_to_range`` (a stop from top speed). 0 disables."""
    brake_time_range: tuple[float, float] = (4.0, 7.0)
    """When the drop fires, seconds after the resample (sprint settled)."""
    brake_to_range: tuple[float, float] = (0.0, 1.5)
    """Target forward speed after the drop [m/s]."""

    terrain_x_caps: dict[int, float] | None = None
    lateral_stairs_column: int | None = None
    train_reverse_stairs: bool = False
    lateral_stairs_stop_x: float = 9.4
    long_slope_column: int | None = None
    """Forward command ceiling [m/s] per terrain COLUMN (index in the
    generator's ``sub_terrains`` order); columns not listed follow the fleet
    cap. Keeps sprint commands off terrain where a sprint is not a sensible
    request (25 deg slopes, a 2 m drop, 10 cm rubble).

    The policy is blind. If a 7 m/s command can arrive on any terrain, the
    fast gait has to hedge against all of them (Margolis et al. 2022 report
    the same trade: training on rough terrain cost flat-ground top speed).
    With the cap, a command above it tells the policy the ground is of the
    uncapped kind, and those envs stop feeding falls to the speed curriculum.
    The at-cap lane, the band accumulators and the gear-shift lane all use the
    per-env cap. ``None`` disables it."""

    max_centripetal_accel: float | None = None
    """Centrifugal yaw cap [m/s^2]: ``|w_z| <= a / max(|v_x|, min_speed)``.
    ``mu_safe * g``; None disables the cap."""
    centripetal_min_speed: float = 1.0
    """Speed floor [m/s] in the cap's denominator, so slow commands keep the
    full yaw range."""

    acs_delta_v: float | None = None
    """Adaptive Command Scheduling half-window [m/s] (Tao et al. 2026,
    arXiv:2609.13289, Eq. 8; the paper uses 1.0): the delivered forward
    command is ``clip(target, v_x - dv, v_x + dv)`` every step, ``v_x`` the
    current forward body velocity. ``None`` disables ACS."""
    rel_acs_envs: float = 1.0
    """Fraction of non-standing envs that get ACS at each resample. The rest
    receive their sampled target directly, keeping large command steps
    (standstill -> dash) in the training distribution."""
    acs_delta_frac: float = 0.0
    """Speed-proportional ACS window (changelog 23): the half-window is
    ``clip(acs_delta_frac * |v_x|, acs_delta_v, acs_delta_max)``. With the
    tracking kernel ``exp(-e^2/sigma^2)``, ``sigma = k |c|``, an ACS env's error
    is pinned at ``e = dv - a dt``, so the only gradient left is on
    acceleration, ``2 e / sigma^2 * exp(-e^2/sigma^2)``, largest at
    ``e = sigma / sqrt(2)``. With ``c = v + dv`` and ``k = 0.45`` that is
    ``dv ~ 0.47 v``: the paper's fixed 1 m/s is near-optimal at 2 m/s but gives
    ~2/3 of the attainable pull at 6 m/s. 0 keeps the fixed window."""
    acs_delta_max: float = 2.7
    """Cap of the proportional window: ``sigma_max / sqrt(2)`` (3.8 / 1.41)."""
    speed_probe: bool = True
    """cl 49: measure top speed during training (read-only, no effect on
    commands or rewards). A step counts when the env is on a ``probe_flat_cols``
    terrain column, its forward command (ACS: target) is at least
    ``probe_cap_frac`` of its cap, it has no side / turn command (|v_y|, |w_z|
    < 0.05), it is not a probe or turn-lane env, and the leg is at least
    ``probe_settle_s`` old. ``mdp.curriculums.speed_probe`` reports it."""
    probe_cap_frac: float = 0.9
    probe_settle_s: float = 2.0
    probe_min_leg_s: float = 2.0
    """A dash leg enters the per-leg speed histogram after this many counted seconds."""
    probe_flat_cols: tuple[int, ...] = (0,)

    rel_lateral_envs: float = 0.0
    """cl 65: share of moving envs commanded PURE sideways each resample
    (v_x = w_z = 0, |v_y| uniform on ``lateral_range``). 0 disables."""
    lateral_range: tuple[float, float] = (0.3, 1.0)
    cmd_rate_limit: tuple[float, float, float] | None = None
    """cl 65: per-axis slew limit of the OBSERVED command (v_x m/s^2,
    v_y m/s^2, w_z rad/s^2). The exported policy applies the same limiter
    (deploy.yaml policy_state.cmd_rate_limit). None = observe the target."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


def upgrade_twist_command_cfg(env_cfg) -> None:
    """Swap an inherited ``UniformVelocityCommandCfg`` twist term for the XTerra
    subclass IN PLACE, preserving every configured field. The subclass's own
    fields (the extra lanes, the yaw cap) keep their defaults. Idempotent."""
    old = env_cfg.commands["twist"]
    if isinstance(old, XTerraVelocityCommandCfg):
        return
    env_cfg.commands["twist"] = XTerraVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    )
