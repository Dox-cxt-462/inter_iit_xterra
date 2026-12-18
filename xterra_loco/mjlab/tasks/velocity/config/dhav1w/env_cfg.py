"""DHAV-1W (wheeled) high-speed velocity env, built in one place.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``. Starts from
mjlab's ``make_velocity_env_cfg()`` and sets everything this task needs once:
scene, sensors, actions, observations, commands, events, terminations, terrain
and curriculum. Reward weights live in ``rewards_cfg.py``.

Deploy contract (what ``deploy.yaml`` and the evaluator rely on):

* **Actions, 16** -- eight per-leg terms, one position term (hip/thigh/calf)
  and one velocity term (wheel) per leg, in leg order ``FL -> FR -> RL -> RR``::

      [FL_h, FL_t, FL_c, FL_w,  FR_h, FR_t, FR_c, FR_w,
       RL_h, RL_t, RL_c, RL_w,  RR_h, RR_t, RR_c, RR_w]

  That is the hardware/SDK order (identity remap on deploy). mjlab resolves
  joint names in natural model order, which for this MJCF is exactly that
  order; ``rl_cfg._assert_dhav1w_deploy_contract`` checks it at startup.
  Scales are the deploy magnitudes (hip 0.125, thigh/calf 0.25, wheel
  ``DHAV1W_WHEEL_ACTION_SCALE``).
* **Actor obs, 1200** = 20 frames x 60 (``XTERRA_HISTORY`` frames; 20 is the
  param6 CNN + MLP network, the default again since changelog 21), TERM-MAJOR
  (each term's frames
  contiguous, oldest first): command 3, base_ang_vel 3, projected_gravity 3,
  joint_pos 16 (wheel columns zeroed -- a spinning wheel's angle is
  meaningless; deploy feeds literal zeros), joint_vel 16, last action 16,
  pose_commands 3.
* **Critic obs, 422** (training only)::

      [  0: 60]  the actor's newest frame, noise-free
      [ 60: 63]  base_lin_vel x 2.0 (true velocity)
      [ 63:250]  height_scan, 187 rays
      [250:270]  wheel air time 4, contact flag 4, contact forces 12
      [270:414]  foot_terrain_history: 3x3 patch per wheel x 4 frames
      [414:422]  payload_system_privileged: payload mass, system mass,
                 system COM (3), principal moments (3)   [research plan Stage 3]

Research-plan changes in this file (see docs/config_migration.md):

* Stage 2 -- spec envelope: payload COM +-7 cm x/y and -3..+14 cm z, 250 N x
  0.1 s pushes, wheel friction 0.40..1.20 around the evaluator's 0.8, 60 deg
  hard tilt termination.
* Stage 3 -- the critic sees the payload descriptor.
* Stage 4 -- performance-gated speed curriculum up to ``SPEED_X_MAX`` (9.5 m/s;
  no longer tied to terrain level), centrifugal yaw cap, 20 s episodes with a
  dash lane. Above ``SPEED_FAST_FROM`` the promotion bar loosens with the cap
  so the legs get to train past the wheels' rolling ceiling.
* Stage 7 -- CaT soft tilt termination ramping 40 -> 60 deg.
* Changelog 17 -- the wheel contact is the evaluator's (condim 6 with rolling
  resistance, ``dhav1w_constants.WHEEL_FRICTION``); sprint commands only reach
  the flat and mildly uneven terrain columns (``SPEED_TERRAIN_X_CAPS``);
  self-collision is sensed and ends the episode.

Wheel "feet" sensors use the ``*_axle`` sites, anchored in the CALF bodies at
the wheel centre: same point as the wheel, but non-spinning, so
``ray_alignment="yaw"`` stays well defined. Clearances read from them carry a
constant ``DHAV1W_WHEEL_RADIUS`` (0.086 m) offset above ground contact.

Legs are forced by the terrain, not by a reward: pure rolling holds a grade
only up to atan(mu) = atan(0.6) = 31 deg, a 25 deg slope at speed loads the
wheels asymmetrically, and the drop column has no rolling solution.
"""

import copy
import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from xterra_loco.mjlab.assets.dhav1w import (
    DHAV1W_ACTION_SCALE,
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_VEL_LIMIT,
    get_dhav1w_robot_cfg,
)
from xterra_loco.mjlab.rl.models import ACTOR_HISTORY, GAIT_CLOCK, GAIT_FREQ
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
    upgrade_twist_command_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    speed_from_tracking_performance,
    speed_probe,
)
from xterra_loco.mjlab.terrains import (
    HfDropPlatformTerrainCfg,
    PlaneBumpsTerrainCfg,
    PlaneFlatTerrainCfg,
)
from xterra_loco.mjlab.terrains.lateral_stairs import LateralStairsTerrainCfg
from xterra_loco.mjlab.terrains.long_slope import LongSlopeTerrainCfg

from .rewards_cfg import AXLE_SITES, CEILING_WEIGHT, LEG_ORDER, dhav1w_rewards

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
SPRINT_STAGE = os.environ.get("XTERRA_SPRINT_STAGE", "")
# cl 67b: the lstm20 stage with command-gated hips (sideways + yaw use the hips,
# straight runs do not) instead of hips locked for good (cl 67).
LSTM20_HIP_GATE = (SPRINT_STAGE == "lstm20"
                   and os.environ.get("XTERRA_HIP_GATE", "0").strip().lower() not in ("", "0", "false", "no", "off"))

ACTOR_HISTORY_LEN = ACTOR_HISTORY
"""Frames of history the actor sees: 20 by default (20 x 20 ms = 0.4 s, more
than one full stride at top speed), ``XTERRA_HISTORY`` overrides it. One
constant for the env and the network (``rl/models.py`` ``ACTOR_HISTORY``).
Yours to tune; the term-major ordering is not (README section 8)."""

STANCE_HEIGHT_M = 0.44049
"""Base height of ``INIT_STATE`` (hip 0.0, thigh 0.65/0.87, calf
-1.44/-1.37528) with all four wheels grounded."""

EPISODE_LENGTH_S = 20.0
"""Stage 4 dash lane. The 100 m dash takes ~30 s from standing, so 14 s never
showed the policy a sustained run at speed. 20 s (two 10 s command segments)
keeps two command segments per episode. At the 9.5 m/s cap a straight 20 s dash
covers 190 m; ``TERRAIN_BORDER_M`` is sized so that stays on the world."""

# Forward speed curriculum (Stage 4). Pure rolling tops out at 3.44 m/s
# (40 rad/s x 0.086 m; ~3.1 m/s measured). Above ~3.3 m/s the bounding-gait
# terms in rewards_cfg.py switch on and the legs have to add propulsion.
SPEED_X_MIN = 0.8
# Top of the forward command box the curriculum ramps to (was 4.0, then 7.0).
# The scorecard only commands dash speeds up to this box (deploy.yaml
# twist_command), so the box itself caps the score; 9.5 leaves room above the
# best ranked speed on the board (8.43 m/s). The cap is performance-gated: it
# only climbs as far as the fleet tracks.
SPEED_X_MAX = float(os.environ.get("XTERRA_SPEED_X_MAX", "") or 9.5)   # cl 66q: optgait runs use 8.0
# Above this cap the curriculum's promotion bar loosens linearly from 0.22 to
# 0.45 relative error at SPEED_X_MAX (demotion 0.40 -> 0.65). With the strict
# 0.22 bar the cap stalled near 4.0 m/s: past the rolling ceiling the robot
# lags the command while the legs learn to propel. Fall gates are unchanged.
SPEED_FAST_FROM = 3.4
SPEED_REVERSE_MAX = 1.5
"""Reverse edge of the forward box: ``lin_vel_x = (-min(1.5, cap), cap)``."""
# Terrain columns whose episodes drive the speed curriculum: flat and
# mild_rough, the two columns that receive sprint commands. Must follow the
# key order of ``sub_terrains`` below.
SPEED_POOL_TERRAIN_COLS = (0, 1)
# Forward command ceiling [m/s] on the other columns (random_rough, the two
# slopes, the drop), by column index. Just under the rolling ceiling: those
# columns are there to keep the robot upright on bad ground, and a blind
# policy that can be asked to sprint on them has to hedge its sprint
# everywhere (commands.XTerraVelocityCommandCfg.terrain_x_caps).
SPEED_TERRAIN_CAP = 3.0
SPEED_TERRAIN_X_CAPS = {2: SPEED_TERRAIN_CAP, 3: SPEED_TERRAIN_CAP,
                        4: SPEED_TERRAIN_CAP, 5: SPEED_TERRAIN_CAP}
# Promotion step while the cap is below SPEED_FAST_FROM (0.05 above it): the
# rolling range is learned in a few hundred iterations, but every 0.05 m/s
# costs one curriculum decision = 1000 env steps = 42 iterations.
SPEED_STEP_UP_SLOW = 0.10
# Changelog 57: stairs. The organisers' terrain pass (eval_hs_dhav1w.sh
# TERRAIN=1: flat / uneven / stairs x 17 commands) found 3 falls in 17 on
# their 8 cm x 20 cm box stairs for run A (forward 2 m/s, lateral +-1);
# flat and uneven were clean. Training had no stairs. XTERRA_STAIRS=p adds a
# raised box-pyramid stairs column (step 2 -> 10 cm over the 20 rows, 25 cm
# tread) with spawn share p taken from grass_bumps; forward commands there
# are capped at STAIRS_X_CAP. 0 = no stairs (all runs before cl 57).
STAIRS = float(os.environ.get("XTERRA_STAIRS", "") or 0.0)
LATERAL_STAIRS = os.environ.get("XTERRA_LATERAL_STAIRS", "0") == "1"
STAIRS_X_CAP = 2.0


def _speed_start() -> float | None:
    """``XTERRA_SPEED_START``: where the speed cap starts on a fresh run, for
    ``--warm_start`` from a policy that already holds that speed. Unset = the
    curriculum floor ``SPEED_X_MIN``."""
    v = os.environ.get("XTERRA_SPEED_START")
    return None if v is None or not v.strip() else float(v)

# Spec: "lateral push 250 N for 0.1 s" = 25 N.s. On the 22.9 kg unloaded robot
# that is 1.09 m/s, on 33 kg loaded 0.76 m/s; the unloaded case bounds it.
PUSH_VEL_XY = 1.15

# Wheel sliding-friction band (Stage 2). The old 0.04 floor is wet ice: it
# taught the policy to hedge its speed everywhere. Centred on the evaluator's
# 0.8 (xmls/dhav1w.xml) and reaching the two surfaces the scorecard checks
# (0.4 and 1.2). Was (0.30, 0.85): the evaluator's value sat at the top edge
# and 1.2 was never seen.
WHEEL_FRICTION_RANGE = (0.40, 1.20)
# Changelog 30: natural grass, wet to dry (only with the football ground).
if os.environ.get("XTERRA_FOOTBALL", "1") != "0" and os.environ.get("XTERRA_PLANE_GROUND", "1") != "0":
    WHEEL_FRICTION_RANGE = (0.30, 1.20)
# Rolling-resistance coefficient [m] of the wheel contact, +-20 % around the
# evaluator's 0.01 (dhav1w_constants.WHEEL_FRICTION[2]). It decides how much
# wheel torque is left in stance, so the policy should not depend on its third
# decimal (README section 5).
WHEEL_ROLLING_FRICTION_RANGE = (0.008, 0.012)
if os.environ.get("XTERRA_FOOTBALL", "1") != "0" and os.environ.get("XTERRA_PLANE_GROUND", "1") != "0":
    WHEEL_ROLLING_FRICTION_RANGE = (0.008, 0.016)  # grass rolls harder
# Self-collision: any robot-vs-robot contact above this force ends the
# episode as a failure. Same threshold as the scorecard.
SELF_COLLISION_FORCE_N = 1.0

# Tilt limits. The hardware trips at 70 deg pitch/roll. CaT ramps the
# termination probability 40 -> 60 deg; the hard cut sits at 60 deg.
TILT_SOFT_START_DEG = 40.0
TILT_HARD_DEG = 60.0

# Centrifugal yaw cap: |v_x * w_z| <= mu_safe * g. mu_safe 0.30 is the bottom
# of the friction band, so the cap holds on the slipperiest training surface.
MAX_CENTRIPETAL_ACCEL = 0.30 * 9.81

# Adaptive Command Scheduling half-window [m/s] around the current forward
# speed (Tao et al. 2026, arXiv:2609.13289, Eq. 8; the paper's dv = 1).
# ``XTERRA_ACS_DV=0`` turns ACS off for an ablation.
ACS_DELTA_V: float | None = float(os.environ.get("XTERRA_ACS_DV", "1.0")) or None
# Fraction of moving envs that get ACS; the rest keep raw command steps.
# 0.8 -> 0.4 (changelog 23): the evaluator's dash is a raw standstill -> 9.5
# step, a command/speed gap ACS never shows; param9 (0.8) overshoots a 5 m/s
# command by 0.5-0.7 m/s and lost 0.13 m/s of flat top speed against param6
# (no ACS). After the P1 fix ACS keeps 85 % of the per-m/s speed gradient
# (2.20 vs 2.59 /s at 6.2 m/s toward 9), so a minority share costs little.
ACS_REL_ENVS = float(os.environ.get("XTERRA_ACS_REL", "0.4"))
# Speed-proportional window (changelog 23, commands.py ``acs_delta_frac``):
# dv = clip(0.47 v, ACS_DELTA_V, 2.7), the sigma/sqrt(2) optimum of the
# tracking kernel's acceleration gradient.
ACS_DELTA_FRAC = float(os.environ.get("XTERRA_ACS_FRAC", "0.47"))

# Payload band. alpha is a LOG-scale mass parameter on the 7.312 kg trunk
# (mass multiple e^{2 alpha}): -0.0735 -> -1 kg, +0.4309 -> +10 kg. The COM
# shift is asymmetric in +z because the payload rides on top of the trunk.
# PAYLOAD_ZERO_FRAC pins that fraction of the fleet at nominal inertia (no
# payload), which a single uniform range cannot express.
PAYLOAD_ALPHA_RANGE = (-0.0735, 0.4309)
# Spec (README section 5): COM shifts +-7 cm in x/y, +14 cm in z.
PAYLOAD_T1_RANGE = (-0.07, 0.07)
PAYLOAD_T2_RANGE = (-0.07, 0.07)
PAYLOAD_T3_RANGE = (-0.03, 0.14)
PAYLOAD_ZERO_FRAC = 0.2
PAYLOAD_RESAMPLE_S = (4.0, 6.0)

DROP_M = 2.0
"""Drop-column cliff height at difficulty 1.0 (matches the 2 m drop eval scene)."""

SLOPE_TAN = math.tan(math.radians(25.0))
"""25 deg slopes: under the mu = 0.6 rolling cone (31 deg), so the wheels can
hold the grade in principle and the difficulty is holding it at speed."""

TERRAIN_BORDER_M = 200.0
"""Flat apron around the terrain grid. 20 s at SPEED_X_MAX = 190 m: a fast env
spawned at the grid edge and driving outward must stay on the world, or it
falls off, ``bad_root_state`` ends the episode as a failure and the fall gate
holds the speed cap down. The border is a few boxes, so it costs nothing."""

TILE_M = 24.0

# Changelog 29: flat ground is one infinite plane (PlaneFlatTerrainCfg), as in
# the evaluator. The box tiles cost ~0.65 m/s at top speed in MuJoCo-Warp.
# XTERRA_PLANE_GROUND=0 restores the box tiles + border (runs before cl 29).
PLANE_GROUND = os.environ.get("XTERRA_PLANE_GROUND", "1") != "0"
# Changelog 30: the robot's real run is on a natural-grass football pitch.
# XTERRA_FOOTBALL=1 (default; needs the plane ground) trains on: plane 40 %,
# grass bumps 30 % (plane + sunk spheres, caps 1 -> 6 cm with difficulty, the
# evaluator's own uneven-ground construction), heightfield rough 10 %, slopes
# 15 %, drops 5 %; and widens the wheel grip / rolling-resistance bands to
# cover wet and dry grass.
FOOTBALL = PLANE_GROUND and os.environ.get("XTERRA_FOOTBALL", "1") != "0"
# Bumps per m^2 on the grass tiles. Every sphere costs broadphase time on the
# GPU (all-pairs search): 1.0/m^2 (11.5k spheres, all robot geoms) made a step
# 10x slower.
BUMP_DENSITY = float(os.environ.get("XTERRA_BUMP_DENSITY", "") or 0.6)
# Changelog 30, phase 4: +-XTERRA_PD_DR relative leg Kp/Kd randomization per
# episode (0 = off), so the policy does not depend on the exact gains.
PD_DR = float(os.environ.get("XTERRA_PD_DR", "") or 0.0)
"""Sub-terrain tile edge. `terrain_levels_vel` promotes an env when it ends an
episode more than ``TILE_M / 2`` from its spawn, so this sets the promotion
bar (12 m here)."""


def _terrain_generator(flat_only: bool = False, sprint_stage: str = "") -> TerrainGeneratorCfg:
    """20 difficulty rows x one column per sub-terrain (curriculum mode).

    ``num_cols`` is inert with ``curriculum=True`` (mjlab uses one column per
    sub-terrain); ``proportion`` still sets which column an env spawns into.
    ``horizontal_scale`` 0.2 everywhere is the measured MJ_MAXCONPAIR overflow
    bound. Past the ``TERRAIN_BORDER_M`` apron there is nothing: a robot that
    outruns it drives off the world and ``bad_root_state`` ends the episode.
    """
    # Column order matters: SPEED_POOL_TERRAIN_COLS and SPEED_TERRAIN_X_CAPS
    # index it. Columns 0-1 take sprint commands, 2-5 are capped at
    # SPEED_TERRAIN_CAP.
    sub_terrains = {
        # 0.30 -> 0.45 (changelog 17): the dash is run on flat ground.
        "flat": (PlaneFlatTerrainCfg if PLANE_GROUND else BoxFlatTerrainCfg)(proportion=0.45),
        # Small unevenness for the sprint: 0 (row 0) to 2 cm (row 19), so the
        # fast gait is not tuned to a perfectly flat floor.
        "mild_rough": HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.0, 0.02),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
            scale_with_difficulty=True,
        ),
        # Uneven ground ramping to 0.10 m at row 19. ``scale_with_difficulty``
        # is what makes it ramp: without it mjlab ignores the row and every
        # row was the full 0.005-0.10 m field.
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
            scale_with_difficulty=True,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        # Descending: the wheels overrun downhill, so this prices braking.
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
        # Pedestal drop ramping 0.2 m (row 0) to DROP_M (row 19). Share cut
        # 0.20 -> 0.10 (Stage 2): the eval suite's `--terrain all` still has a
        # 2 m drop scene, so the column stays, but the dash is on open ground.
        "drop2m": HfDropPlatformTerrainCfg(
            proportion=0.05,
            drop_height=DROP_M,
            min_drop=0.2,
            platform_size=3.0,
            horizontal_scale=0.2,
            apron=not PLANE_GROUND,
        ),
    }
    if PLANE_GROUND:
        # The plane would cover the inverted pyramid's pit (it digs below
        # z = 0): give its share to the regular pyramid.
        inv = sub_terrains.pop("hf_pyramid_slope_inv")
        sub_terrains["hf_pyramid_slope"].proportion += inv.proportion
    if FOOTBALL:
        sub_terrains["flat"].proportion = 0.40
        sub_terrains["grass_bumps"] = PlaneBumpsTerrainCfg(
            proportion=0.30, cap_range=(0.01, 0.06), density=BUMP_DENSITY,
            radius_range=(0.25, 0.50))
        sub_terrains["mild_rough"].proportion = 0.05
        sub_terrains["random_rough"].proportion = 0.05
        sub_terrains["hf_pyramid_slope"].proportion = 0.15
        sub_terrains["drop2m"].proportion = 0.05
    if STAIRS > 0.0 and not flat_only:
        sub_terrains["stairs"] = BoxPyramidStairsTerrainCfg(
            proportion=STAIRS, step_height_range=(0.02, 0.10), step_width=0.25,
            platform_width=3.0)
        donor = "grass_bumps" if "grass_bumps" in sub_terrains else "flat"
        sub_terrains[donor].proportion = max(sub_terrains[donor].proportion - STAIRS, 0.05)
        if LATERAL_STAIRS:
            sub_terrains["stairs"] = LateralStairsTerrainCfg(proportion=STAIRS)
    if flat_only:
        sub_terrains = {"flat": (PlaneFlatTerrainCfg if PLANE_GROUND else BoxFlatTerrainCfg)(proportion=1.0)}
    elif sprint_stage == "speed":
        sub_terrains = {
            "flat": sub_terrains["flat"],
            "mild_rough": sub_terrains["mild_rough"],
        }
        sub_terrains["flat"].proportion = 0.85
        sub_terrains["mild_rough"].proportion = 0.15
    elif sprint_stage == "allground":
        # cl 66: every ground the organisers test, in one fleet. Football grass
        # and mild unevenness take sprint commands like flat; very rough ground
        # and drops stay slow (caps in dhav1w_highspeed_env_cfg); lateral stairs
        # and the 200 m 15/25 deg ramps come from the param6/7 slope stage.
        keep = {"flat": 0.35, "grass_bumps": 0.15, "mild_rough": 0.10, "random_rough": 0.05, "drop2m": 0.05}
        sub_terrains = {name: sub_terrains[name] for name in keep if name in sub_terrains}
        for name, proportion in keep.items():
            if name in sub_terrains:
                sub_terrains[name].proportion = proportion
        sub_terrains["stairs"] = LateralStairsTerrainCfg(proportion=0.10)
        sub_terrains["long_slope"] = LongSlopeTerrainCfg(proportion=0.20)
    elif sprint_stage == "lstm20":
        # cl 67: every ground of the organisers' tests, as allground, but the
        # stairs are crossed FORWARD (box pyramid, 2-10 cm risers, vx <= 2):
        # with the hips locked the robot cannot step sideways, so the lateral
        # stairs lane has no solution.
        keep = {"flat": 0.35, "grass_bumps": 0.15, "mild_rough": 0.10, "random_rough": 0.05, "drop2m": 0.05}
        sub_terrains = {name: sub_terrains[name] for name in keep if name in sub_terrains}
        for name, proportion in keep.items():
            if name in sub_terrains:
                sub_terrains[name].proportion = proportion
        if LSTM20_HIP_GATE:
            # cl 67b: hips free for sideways commands -> the allground lateral
            # stairs (forward, reverse and sideways crossings) are back.
            sub_terrains["stairs"] = LateralStairsTerrainCfg(proportion=0.10)
        else:
            sub_terrains["stairs"] = BoxPyramidStairsTerrainCfg(
                proportion=0.10, step_height_range=(0.02, 0.10), step_width=0.25, platform_width=3.0)
        sub_terrains["long_slope"] = LongSlopeTerrainCfg(proportion=0.20)
    elif sprint_stage in ("slope", "param6", "param7"):
        # The last column opens into the flat apron along +Y. Each difficulty
        # row gets its own strip without increasing every tile's dimensions.
        proportions = {"flat": 0.50, "mild_rough": 0.10, "random_rough": 0.05}
        sub_terrains = {name: sub_terrains[name] for name in proportions}
        for name, proportion in proportions.items():
            sub_terrains[name].proportion = proportion
        sub_terrains["stairs"] = LateralStairsTerrainCfg(proportion=0.10)
        sub_terrains["long_slope"] = LongSlopeTerrainCfg(proportion=0.25)
    return TerrainGeneratorCfg(
        seed=42,
        size=(TILE_M, TILE_M),
        # The plane is infinite: no box border (box contact is what is slow).
        border_width=0.0 if PLANE_GROUND else TERRAIN_BORDER_M,
        num_rows=20,
        num_cols=10,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains=sub_terrains,
    )


# --------------------------------------------------------------------------- #
# Changelog 65: param7 stage                                                   #
# --------------------------------------------------------------------------- #
def _env_tuple(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    v = os.environ.get(name, "")
    return tuple(float(x) for x in v.replace(",", " ").split()) if v.strip() else default


PARAM7_CMD_RATE = _env_tuple("XTERRA_CMD_RATE", (3.5, 3.0, 4.0))
"""Observed-command slew limit (v_x m/s^2, v_y m/s^2, w_z rad/s^2). A 0 -> 7.5
step becomes a 2.1 s ramp: half the 7.2 m/s^2 rigid-body tipping limit
(g * 0.26 m front lever / 0.354 m COM height)."""
PARAM7_LATERAL_ENVS = float(os.environ.get("XTERRA_LATERAL_ENVS", "") or 0.15)
PARAM7_BARRIER_WEIGHT = float(os.environ.get("XTERRA_BARRIER_WEIGHT", "") or 2.0)
PARAM7_POSTURE_WEIGHT = float(os.environ.get("XTERRA_POSTURE_WEIGHT", "") or 1.0)
PARAM7_SPEED_DROP_WEIGHT = float(os.environ.get("XTERRA_SPEED_DROP_WEIGHT", "") or 1.0)
PARAM7_KNEE_LIMIT = float(os.environ.get("XTERRA_KNEE_LIMIT", "") or -2.45)
PARAM7_HIP_LIMIT = float(os.environ.get("XTERRA_HIP_LIMIT", "") or 0.30)
# cl 65b: directional_progress pays at most this multiple of |command| (0 = off).
PARAM7_PROGRESS_CMD_CAP = float(os.environ.get("XTERRA_PROGRESS_CMD_CAP", "") or 1.0)


def _add_param7_rewards(rewards: dict) -> None:
    """cl 65 joint-space and posture limits plus the speed-drop penalty.

    Thresholds (MuJoCo sweep of the DHAV model and Run A's clean 7.4 m/s
    sprint): the calf touches its hip only at the -2.8 rad knee limit -> knee
    barrier from -2.45; the calf touches the trunk once the hip swings ~0.4 rad
    inward (5.2 cm gap at 0, 1.2 cm at 0.4) -> hip barrier from 0.30 (a 1 m/s
    sideways step uses up to 0.30); base floor 0.38 m (stance 0.44); nose-down
    3.4 deg past the commanded pitch; front axles not behind the hips; track
    0.26-0.48 m (default 0.396; Run A sprints clean at 0.28 rear, the wheels
    only touch below ~0.06).
    """
    legs = SceneEntityCfg("robot", joint_names=tuple(f"{l}_calf_joint" for l in LEG_ORDER),
                          preserve_order=True)
    hips = SceneEntityCfg("robot", joint_names=tuple(f"{l}_hip_joint" for l in LEG_ORDER),
                          preserve_order=True)
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    b, w = PARAM7_BARRIER_WEIGHT, PARAM7_POSTURE_WEIGHT
    rewards["knee_fold_barrier"] = RewardTermCfg(
        func=xr.joint_band_barrier, weight=-b,
        params={"asset_cfg": legs, "lower": PARAM7_KNEE_LIMIT, "scale": 0.10})
    rewards["hip_barrier"] = RewardTermCfg(
        func=xr.joint_band_barrier, weight=-b,
        params={"asset_cfg": hips, "symmetric": PARAM7_HIP_LIMIT, "scale": 0.10})
    rewards["height_floor"] = RewardTermCfg(
        func=xr.height_floor, weight=-b,
        params={"height_sensor_name": "terrain_scan", "pose_command_name": "base_pose",
                "stance_height": STANCE_HEIGHT_M, "floor": 0.38, "margin": 0.06,
                "scale": 0.03})
    rewards["nose_dive_limit"] = RewardTermCfg(
        func=xr.nose_dive_excess, weight=-1.5 * w,
        params={"pose_command_name": "base_pose", "sensor_names": ("terrain_scan",),
                "allow": 0.06, "scale": 0.05, "max_excess": 4.0})
    rewards["front_axle_ahead"] = RewardTermCfg(
        func=xr.front_axle_ahead, weight=-w,
        params={"asset_cfg": axles, "min_ahead": 0.0, "scale": 0.03,
                "command_name": "twist", "min_cmd_x": 1.0, "max_cmd_y": 0.3})
    rewards["track_width_band"] = RewardTermCfg(
        func=xr.track_width_band, weight=-w,
        params={"asset_cfg": axles, "lo": 0.26, "hi": 0.48, "scale": 0.03,
                "command_name": "twist", "min_cmd_x": 2.0, "max_cmd_y": 0.2})
    if PARAM7_SPEED_DROP_WEIGHT != 0.0:
        rewards["speed_drop"] = RewardTermCfg(
            func=xr.speed_drop, weight=-abs(PARAM7_SPEED_DROP_WEIGHT),
            params={"command_name": "twist", "tau_s": 0.5, "tolerance": 0.10,
                    "transition_tolerance": 0.15, "transition_band": (3.0, 4.0),
                    "min_cmd": 1.0, "settle_s": 1.0, "min_age_s": 1.0,
                    "terrain_columns": (0, 1)})
    # big_bad (cl 64) lost sideways tracking: these two charged every lateral
    # step. Self-contact still ends the episode and the track band holds the
    # wheels apart.
    rewards.pop("cross_axis_velocity", None)
    rewards.pop("lateral_wheel_spacing", None)


# ---------------------------------------------------------------------------
# Changelog 66: optimal-gait run. XTERRA_OPTGAIT=<gait json> puts the gait found
# by scripts/optimal_gait.py inside the actor as a fixed feed-forward and
# REPLACES the ~78-term reward table with the short list below (each kept term
# is taken from the full table with its tested parameters).
OPTGAIT_PATH = os.environ.get("XTERRA_OPTGAIT", "").strip()
# cl 66k: the same short reward list WITHOUT the gait feed-forward (free scratch run).
MIN_REWARDS = os.environ.get("XTERRA_MIN_REWARDS", "0").strip() not in ("", "0")
OPTGAIT_RES_WEIGHT = float(os.environ.get("XTERRA_OPTGAIT_RES", "") or 0.02)
OPTGAIT_RATE_WEIGHT = float(os.environ.get("XTERRA_OPTGAIT_RATE", "") or 0.04)
_OPTGAIT_KEEP = {
    # command tracking (x exp + linear, y, yaw); the speed curriculum tunes them
    "track_lin_vel_x": None, "track_lin_vel_x_lin": 0.5, "track_lin_vel_y": None,
    "track_lin_vel_y_lin": None, "track_ang_vel_z": None, "track_ang_vel_z_lin": None,
    # body: level, at stance height, no bouncing
    "flat_orientation": None, "base_height": None, "lin_vel_z": -1.0, "ang_vel_xy": None,
    # failure (falls and self-collision end the episode and pay this)
    "termination_penalty": None,
    # effort / wheels
    "joint_torques": None, "wheel_action_saturation": None,
    # long 15/25 deg ramps (only present when the terrain has them)
    "long_slope_progress": None,
    # knee above 10.3 rad/s (85 % of its zero-torque speed): flipq leaves it no control (cl 54/55)
    "calf_velocity_reserve": None,
    # cl 66p: no sideways drift on straight runs (sustained yaw drift / leaving the line)
    "heading_drift": None, "straight_line_goal": None,
    # cl 66r: stance motor push (only present with XTERRA_STANCE_CEIL_WEIGHT != 0; the
    # G240 fine-tune aims it at the thighs, idle in stance at 7.4 m/s)
    "motor_ceiling_stance": None,
    # cl 66s: progressive speed pay (G240 was trained with them; without them a
    # warm start trades speed for the new penalties: 7.33 -> 5.5-6.2 m/s in 150 it)
    "speed_surplus": None, "speed_bonus": None,
    # cl 66t: leg push in stance as POWER (thigh/knee positive work while the
    # wheel has forward traction; XTERRA_THIGH_KNEE_PROPULSION > 0 only). G240's
    # 7.45 m/s: wheel spin ~2.9 m/s, the rest is the legs sweeping back in stance.
    "thigh_knee_propulsion": None,
}


def _optgait_rewards(full: dict) -> dict:
    from xterra_loco.mjlab.rl.gait_reference import load_gait
    from xterra_loco.mjlab.tasks.velocity.mdp import optgait as og

    gait = load_gait(OPTGAIT_PATH) if OPTGAIT_PATH else None
    if gait is not None and (not GAIT_CLOCK or abs(GAIT_FREQ - gait["freq"]) > 1e-6):
        raise ValueError(f"XTERRA_OPTGAIT needs XTERRA_GAIT_CLOCK=1 and XTERRA_GAIT_FREQ={gait['freq']} "
                         f"(got clock={GAIT_CLOCK}, freq={GAIT_FREQ})")
    out = {}
    for name, weight in _OPTGAIT_KEEP.items():
        if name in full:
            out[name] = copy.deepcopy(full[name])
            if weight is not None:
                out[name].weight = weight
    _add_param7_rewards(out)          # knee / hip barriers, height floor, nose, axle, track, speed drop
    # cl 66g: front_axle_ahead stays ON (the first gate failed "front axle behind
    # the hip": the optimal gait cruises with the front wheels 4-5 cm back);
    # XTERRA_OPTGAIT_FRONT_AXLE=0 drops it again.
    drop = ["track_width_band", "speed_drop"]
    # cl 66o: OFF by default - the user ruled front wheels behind the hips are
    # fine as long as the robot does not tip (nose / orientation / height /
    # termination terms cover that). XTERRA_OPTGAIT_FRONT_AXLE=1 turns it on.
    if os.environ.get("XTERRA_OPTGAIT_FRONT_AXLE", "0") != "1":
        drop.append("front_axle_ahead")
    for extra in drop:
        out.pop(extra, None)          # keep the list short: limits only
    # cl 66g: the first runs did not move sideways at all (vy 0.5 -> 0.00) and
    # under-tracked yaw (0.5 -> 0.32): stronger linear y / yaw tracking.
    for name, env in (("track_lin_vel_y_lin", "XTERRA_OPTGAIT_VY_LIN"), ("track_ang_vel_z_lin", "XTERRA_OPTGAIT_WZ_LIN")):
        v = os.environ.get(env, "").strip()
        if v and name in out:
            out[name].weight = float(v)
    # cl 66i: knee-speed guard shoulder. 0.85 x 9.52 = 8.1 rad/s charged the
    # gait's own ~10 rad/s knee swing; the motor now enforces the 9.52 limit
    # itself, so the guard can start near it (e.g. 0.97 -> 9.2 rad/s).
    v = os.environ.get("XTERRA_OPTGAIT_KNEE_U0", "").strip()
    if v and "calf_velocity_reserve" in out:
        out["calf_velocity_reserve"].params["u0"] = float(v)
        # cl 66w: a guard at/above the no-load speed needs an explicit width
        # (rad/s fraction of 12.17); (1 - u0) would be <= 0 and invert the term.
        if float(v) >= 1.0:
            out["calf_velocity_reserve"].params["width"] = float(
                os.environ.get("XTERRA_OPTGAIT_KNEE_WIDTH", "") or 0.10)
    # cl 66p: walk, don't slide - loaded wheels moving along their axle
    out["wheel_side_slip"] = RewardTermCfg(
        func=og.wheel_side_slip, weight=-float(os.environ.get("XTERRA_OPTGAIT_SLIP", "") or 1.0),
        params={"asset_cfg": SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in LEG_ORDER),
                                            preserve_order=True),
                "sensor_name": "wheels_ground_contact"})
    # cl 66x: pay the legs' share of the stance speed (thigh sweep + knee
    # extension over a planted wheel); XTERRA_STANCE_SWEEP = weight (0 = off).
    sweep_w = float(os.environ.get("XTERRA_STANCE_SWEEP", "") or 0.0)
    if sweep_w > 0.0:
        out["stance_leg_sweep"] = RewardTermCfg(
            func=og.stance_leg_sweep, weight=sweep_w,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(
                        f"{l}_{j}_joint" for l in LEG_ORDER for j in ("thigh", "calf")),
                        preserve_order=True),
                    "sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "cap": float(os.environ.get("XTERRA_STANCE_SWEEP_CAP", "") or 8.0)})
    if gait is not None:
        out["gait_residual"] = RewardTermCfg(
            func=og.gait_residual_l2, weight=-OPTGAIT_RES_WEIGHT,
            params={"gait": gait, "command_name": "twist"})
        out["gait_residual_rate"] = RewardTermCfg(
            func=og.gait_residual_rate_l2, weight=-OPTGAIT_RATE_WEIGHT,
            params={"gait": gait, "command_name": "twist"})
    else:
        # free run: plain action smoothness instead of the residual terms
        for name in ("action_rate", "action_rate_knee", "action_rate_thigh"):
            if name in full:
                out[name] = copy.deepcopy(full[name])
    return out


# ---------------------------------------------------------------------------
# Changelog 67: LSTM-20 run (XTERRA_SPRINT_STAGE=lstm20). Short reward list
# built for the user's rules of 2026-12-02 and the two-stage reward of
# Tao et al. 2026 (arXiv:2609.13289, Table I). Stage I -> II follows the fleet
# speed cap (LSTM20_STAGE2_FROM -> _FULL m/s), see mdp/lstm20.stage_blend.
LSTM20_STAGE2_FROM = float(os.environ.get("XTERRA_STAGE2_FROM", "") or 5.0)
LSTM20_STAGE2_FULL = float(os.environ.get("XTERRA_STAGE2_FULL", "") or 6.0)
LSTM20_NOSE_DEG = float(os.environ.get("XTERRA_NOSE_DEG", "") or 3.0)
LSTM20_WHEEL_MODE_V = float(os.environ.get("XTERRA_WHEEL_MODE_V", "") or 3.0)
LSTM20_SPEED_BONUS = float(os.environ.get("XTERRA_SPEED_BONUS_WEIGHT", "") or 0.6)
_LSTM20_KEEP = {
    # name in the full table: weight (None = keep the table's)
    "track_lin_vel_x": None, "track_lin_vel_x_lin": 0.5,
    "track_lin_vel_y": 0.5,             # cl 67: v_y = 0 pays no side-slip; cl 67b: v_y tracking
    "track_ang_vel_z": None, "track_ang_vel_z_lin": None,
    "lin_vel_z": -2.0,                  # BP2 -2.0
    "termination_penalty": None,        # falls + self-collision end the episode
    "joint_pos_limit": None,            # BP2 -10
    "leg_clearance": None,              # wheels of one side folding into each other
    "calf_velocity_reserve": None,      # knee speed guard (flat torque past 12.17 rad/s is 0)
    "joint_torques": -1.0e-5,
    "action_rate_knee": -0.04, "action_rate_thigh": -0.04,
    "smoothness_knee": -0.02, "smoothness_thigh": -0.02,
    "wheel_action_rate": None, "wheel_action_smoothness": None,
    "wheel_action_saturation": None,
    "cost_of_transport": None,
    "heading_drift": -1.0, "straight_line_goal": None,
    "stand_still": None,
    "speed_surplus": float(os.environ.get("XTERRA_SPEED_SURPLUS_W", "") or 1.0),   # cl 67i switch
    "speed_bonus": LSTM20_SPEED_BONUS,
    "long_slope_progress": None,        # only when the terrain has the 200 m ramps
}


def _unrelaxed(term: RewardTermCfg) -> RewardTermCfg:
    """The plain term behind a ``relax_at_speed`` wrapper (rewards_cfg._relax_fast):
    the LSTM-20 run keeps smoothness, body and effort terms at full strength at
    every speed (review meet: smooth even at high speed)."""
    term = copy.deepcopy(term)
    if term.func is xr.relax_at_speed:
        params = dict(term.params)
        func = params.pop("term")
        for k in ("relax_command_name", "relax", "fast_start", "fast_full"):
            params.pop(k, None)
        term = RewardTermCfg(func=func, weight=term.weight, params=params)
    return term


def _lstm20_rewards(full: dict, columns: list[str]) -> dict:
    from xterra_loco.mjlab.tasks.velocity.mdp import lstm20 as l2

    col = {name: i for i, name in enumerate(columns)}
    flat_like = tuple(col[n] for n in ("flat", "grass_bumps", "mild_rough") if n in col)
    wheel_ground = flat_like + tuple(col[n] for n in ("long_slope",) if n in col)
    out = {}
    for name, weight in _LSTM20_KEEP.items():
        if name in full:
            out[name] = _unrelaxed(full[name])
            if weight is not None:
                out[name].weight = weight

    def staged(name, term, w1, w2):
        """BP2 two-stage weight: w1 in stage I, w2 in stage II."""
        out[name] = RewardTermCfg(
            func=l2.stage_blend, weight=w1,
            params={"term": term.func, "stage2_scale": w2 / w1, "cap_start": LSTM20_STAGE2_FROM,
                    "cap_full": LSTM20_STAGE2_FULL, **term.params})

    # --- body (BP2 Table I: orientation -5 -> -100, base height -10 -> -20,
    # ang vel xy -0.02 -> -0.5; ours starts at -0.05) ------------------------
    ori = _unrelaxed(full["flat_orientation"])
    ori.params["speed_pitch_allow"] = 0.0          # no free nose-down at speed
    # cl 67i: XTERRA_STAGE2_ORI / _ANGVEL override the stage-II weights (BP2: -100 / -0.5);
    # at -100 the pitch / roll a fast gait needs out-weighed all speed pay (17771 collapse).
    staged("flat_orientation", ori, -5.0, float(os.environ.get("XTERRA_STAGE2_ORI", "") or -100.0))
    bh = _unrelaxed(full["base_height"])
    bh.params["speed_crouch_dh"] = 0.0             # natural height at every speed
    staged("base_height", bh, -10.0, -20.0)
    staged("ang_vel_xy", _unrelaxed(full["ang_vel_xy"]), -0.05, float(os.environ.get("XTERRA_STAGE2_ANGVEL", "") or -0.5))
    # nose-down past 3 deg (terrain-relative), always: launch, braking, sprint
    out["nose_dive_limit"] = RewardTermCfg(
        func=xr.nose_dive_excess, weight=-2.0,
        params={"pose_command_name": "base_pose", "sensor_names": ("terrain_scan",),
                "allow": math.radians(LSTM20_NOSE_DEG), "scale": 0.02, "max_excess": 5.0})
    out["height_floor"] = RewardTermCfg(
        func=xr.height_floor, weight=-2.0,
        params={"height_sensor_name": "terrain_scan", "pose_command_name": "base_pose",
                "stance_height": STANCE_HEIGHT_M, "floor": 0.40, "margin": 0.04, "scale": 0.03})
    # --- self-collision margin: knee fold (calf meets hip at -2.8 rad) -------
    out["knee_fold_barrier"] = RewardTermCfg(
        func=xr.joint_band_barrier, weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(f"{l}_calf_joint" for l in LEG_ORDER),
                                            preserve_order=True),
                "lower": -2.45, "scale": 0.10})
    # --- wheels: no slip (BP2 foot slip, stage II only there; here both) -----
    slip = RewardTermCfg(
        func=l2.wheel_slip, weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in LEG_ORDER),
                                            preserve_order=True),
                "sensor_name": "wheels_ground_contact",
                # cl 67g: XTERRA_YAW_FIX=1 -> skid allowance from the commanded yaw too
                "command_name": "twist" if (os.environ.get("XTERRA_YAW_FIX", "0") == "1"
                                            or os.environ.get("XTERRA_SKID_TURN", "0") == "1") else None,
                # cl 67h: XTERRA_SKID_TURN=1 -> no slip charge on turn-on-the-spot commands
                "skid_turn_wz": 0.15 if os.environ.get("XTERRA_SKID_TURN", "0") == "1" else None})
    staged("wheel_slip", slip, -0.2, -0.5)
    # --- wheel-only driving up to +-3 m/s, legs planted, natural height ------
    out["wheel_mode"] = RewardTermCfg(
        func=l2.wheel_mode, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(
                    f"{l}_{j}_joint" for l in LEG_ORDER for j in ("thigh", "calf")), preserve_order=True),
                "command_name": "twist", "sensor_name": "wheels_ground_contact",
                "height_sensor_name": "terrain_scan", "stance_height": STANCE_HEIGHT_M,
                "v_wheel": LSTM20_WHEEL_MODE_V, "v_fade": LSTM20_WHEEL_MODE_V + 0.4,
                "terrain_columns": wheel_ground, "max_vy": 0.05,
                # cl 67g: XTERRA_YAW_FIX=1 -> no wheel-only rule on yaw commands above 0.15 rad/s
                "max_wz": 0.15 if os.environ.get("XTERRA_YAW_FIX", "0") == "1" else None})
    # --- speed: on the command, not above it, not below it -------------------
    # cl 67c: XTERRA_SPEED_BAND_FADE="lo hi" fades the band in with the fleet
    # speed cap (unset = full strength from iteration 0, as jobs 17745 / 17747).
    fade = os.environ.get("XTERRA_SPEED_BAND_FADE", "").replace(",", " ").split()
    out["speed_band"] = RewardTermCfg(
        func=l2.speed_band, weight=-1.0,
        params={"command_name": "twist", "under_columns": flat_like,
                "fade_cap": (float(fade[0]), float(fade[1])) if len(fade) == 2 else None,
                # cl 67i: XTERRA_SPEED_BAND_UNDER_MAX -> no undershoot charge above this command
                "under_max_cmd": float(os.environ["XTERRA_SPEED_BAND_UNDER_MAX"])
                if os.environ.get("XTERRA_SPEED_BAND_UNDER_MAX", "").strip() else None})
    # --- zero drift at a zero command --------------------------------------
    out["standstill_drift"] = RewardTermCfg(
        func=l2.standstill_drift, weight=-2.0, params={"command_name": "twist"})
    # --- cl 67d: posture guard (XTERRA_POSTURE_GUARD=1): natural height at
    # every speed (+-4 cm, flat-type ground, ramps and rough ground) and a small
    # pull of the hips back to 0 after a sideways / yaw move.
    if os.environ.get("XTERRA_POSTURE_GUARD", "0") == "1":
        height_cols = wheel_ground + tuple(col[n] for n in ("random_rough",) if n in col)
        out["height_band"] = RewardTermCfg(
            func=l2.height_band, weight=-1.0,
            params={"height_sensor_name": "terrain_scan", "stance_height": STANCE_HEIGHT_M,
                    "tol": 0.04, "scale": 0.02, "terrain_columns": height_cols})
        if "joint_deviation_hip" in full:
            out["joint_deviation_hip"] = _unrelaxed(full["joint_deviation_hip"])
            out["joint_deviation_hip"].weight = -0.10
    # --- cl 67b: sideways motion and the hips (only with the hip gate) -------
    if LSTM20_HIP_GATE:
        out["track_lin_vel_y"].weight = 1.0
        if "track_lin_vel_y_lin" in full:
            out["track_lin_vel_y_lin"] = _unrelaxed(full["track_lin_vel_y_lin"])
            out["track_lin_vel_y_lin"].weight = 0.5
        for name, w in (("action_rate", -0.04), ("smoothness", -0.02)):   # hip columns
            if name in full:
                out[name] = _unrelaxed(full[name])
                out[name].weight = w
        # calf meets the trunk once a hip swings ~0.4 rad inward (cl 65)
        out["hip_barrier"] = RewardTermCfg(
            func=xr.joint_band_barrier, weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(f"{l}_hip_joint" for l in LEG_ORDER),
                                                preserve_order=True),
                    "symmetric": 0.30, "scale": 0.10})
    # --- cl 67f: no free tracking income for standing still -----------------
    # (XTERRA_PROGRESS_GATE=1): v_y / yaw tracking pay only in proportion to the
    # progress along the commanded planar velocity (v_x tracking likewise on pure
    # sideways commands), and the forward tracking terms are stronger
    # (XTERRA_TRACK_X_W "exp lin", default 1.5 1.0).
    if os.environ.get("XTERRA_PROGRESS_GATE", "0") == "1":
        for name, axis in (("track_lin_vel_y", "y"), ("track_lin_vel_y_lin", "y"),
                           ("track_ang_vel_z", "yaw"), ("track_ang_vel_z_lin", "yaw"),
                           ("track_lin_vel_x", "x"), ("track_lin_vel_x_lin", "x")):
            if name in out:
                t = out[name]
                out[name] = RewardTermCfg(func=l2.progress_gated, weight=t.weight,
                                          params={"term": t.func, "axis": axis, **t.params})
        wx = (os.environ.get("XTERRA_TRACK_X_W", "") or "1.5 1.0").replace(",", " ").split()
        out["track_lin_vel_x"].weight = float(wx[0])
        out["track_lin_vel_x_lin"].weight = float(wx[1])
    # --- cl 67f: constraint curriculum (XTERRA_CONSTRAINT_RAMP "scale lo hi") --
    # The posture / limit barriers start at ``scale`` of their weight and reach
    # full weight as the fleet speed cap goes lo -> hi m/s (Hwangbo et al. 2019's
    # curriculum factor; BP2's mild stage I). At full strength from iteration 0
    # they made every motion of a clumsy early policy expensive while standing
    # cost nothing: jobs 17757 / 17758 learned to stand still. Falls and
    # self-collision still end the episode at full cost.
    ramp = (os.environ.get("XTERRA_CONSTRAINT_RAMP", "") or "").replace(",", " ").split()
    # cl 67m: XTERRA_CONSTRAINT_RAMP_ITERS "scale it_lo it_hi" keys the same ramp on the
    # training iteration instead (fine-tuning a fast donor, G240PH2, into these limits).
    ramp_it = (os.environ.get("XTERRA_CONSTRAINT_RAMP_ITERS", "") or "").replace(",", " ").split()
    if len(ramp_it) == 3:
        scale0, lo, hi = (float(x) for x in ramp_it)
        for name in ("hip_barrier", "knee_fold_barrier", "height_floor", "height_band",
                     "nose_dive_limit", "wheel_mode", "joint_deviation_hip"):
            if name in out:
                t = out[name]
                out[name] = RewardTermCfg(
                    func=l2.iter_blend, weight=t.weight * scale0,
                    params={"term": t.func, "stage2_scale": 1.0 / scale0, "iter_start": lo,
                            "iter_full": hi, **t.params})
        ramp = []
    if len(ramp) == 3:
        scale0, lo, hi = (float(x) for x in ramp)
        for name in ("hip_barrier", "knee_fold_barrier", "height_floor", "height_band",
                     "nose_dive_limit", "wheel_mode", "joint_deviation_hip"):
            if name in out:
                t = out[name]
                out[name] = RewardTermCfg(
                    func=l2.stage_blend, weight=t.weight * scale0,
                    params={"term": t.func, "stage2_scale": 1.0 / scale0, "cap_start": lo,
                            "cap_full": hi, **t.params})
    # --- turning: forward + yaw together (cl 47 terms) -----------------------
    out["turn_yaw_tracking"] = RewardTermCfg(
        func=xr.turn_yaw_tracking, weight=1.0,
        params={"command_name": "twist", "a_start": 0.5, "a_full": 1.5,
                "rel_sigma": 0.3, "abs_sigma": 0.05})
    out["turn_posture"] = RewardTermCfg(
        func=xr.turn_posture, weight=-0.5,
        params={"command_name": "twist", "pose_command_name": "base_pose",
                "a_start": 0.5, "a_full": 1.5, "roll_deadband": 0.07,
                "roll_rate_gain": 0.1, "hip_deadband": 0.15, "max_penalty": 10.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=tuple(f"{l}_hip_joint" for l in LEG_ORDER),
                                            preserve_order=True)})
    return out


def _sensors(base_sensors, include_trunk_guards: bool = False) -> tuple:
    """Wheel contact, base terrain scan, per-wheel terrain patch, trunk contact,
    self-collision."""
    terrain_scan = copy.deepcopy(next(s for s in base_sensors if s.name == "terrain_scan"))
    assert isinstance(terrain_scan.frame, ObjRef)
    terrain_scan.frame.name = "base"
    terrain_scan.debug_vis = False
    trunk_geoms = ("trunk_collision",)
    if include_trunk_guards:
        trunk_geoms += tuple(f"trunk_{end}_{side}_collision"
                             for end in ("front", "rear") for side in ("left", "right"))
    return (
        ContactSensorCfg(
            name="wheels_ground_contact",
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
            # Force history feeds soft_landing (peak impact at first contact).
            # Histories are stored per PHYSICS SUBSTEP; must equal decimation (4)
            # or the first substep's impact peak is dropped.
            history_length=4,
        ),
        terrain_scan,
        TerrainHeightSensorCfg(
            name="foot_terrain_patch",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.2, 0.2), resolution=0.1),
                origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="none",
        ),
        ContactSensorCfg(
            name="trunk_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=trunk_geoms),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
        # Any contact between two bodies of the robot (leg against leg, calf
        # or wheel against the trunk). MuJoCo already excludes parent-child
        # pairs. Read by the ``self_collision`` reward and termination.
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )


def _actions() -> dict:
    actions = {}
    for leg in LEG_ORDER:
        actions[f"Pos_{leg}"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"),
            scale=DHAV1W_ACTION_SCALE,
            use_default_offset=True,
        )
        actions[f"Vel_{leg}"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=DHAV1W_WHEEL_ACTION_SCALE,
            use_default_offset=True,
            # Physical wheel-speed limit, enforced as a clamp on the velocity
            # TARGET (mjlab velocity actuators carry no ctrlrange). Emitted
            # into deploy.yaml's per-joint clip, so sim2sim and the controller
            # clamp identically.
            clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)},
        )
    return actions


def _observations() -> dict:
    T = ObservationTermCfg
    all_joints = SceneEntityCfg("robot")

    def command():
        return T(func=mdp.generated_commands, params={"command_name": "twist"})

    def pose_commands():
        return T(func=mdp.generated_commands, params={"command_name": "base_pose"})

    actor = ObservationGroupCfg(
        terms={
            "command": command(),
            "base_ang_vel": T(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
                noise=Unoise(n_min=-0.2, n_max=0.2),
            ),
            "projected_gravity": T(
                func=mdp.projected_gravity,
                noise=Unoise(n_min=-0.05, n_max=0.05),
            ),
            "joint_pos": T(
                func=xo.joint_pos_rel_without_wheel,
                # The actor sees encoder-calibration-biased joint positions
                # (encoder_bias event); the critic keeps the true values.
                params={"asset_cfg": all_joints, "biased": True},
                noise=Unoise(n_min=-0.01, n_max=0.01),
            ),
            "joint_vel": T(
                func=mdp.joint_vel_rel,
                scale=0.05,
                # +-0.5; a wider +-1.5 band caused a zero-command wheel oscillation.
                noise=Unoise(n_min=-0.5, n_max=0.5),
            ),
            "actions": T(func=mdp.last_action),
            "pose_commands": pose_commands(),
        },
        concatenate_terms=True,
        enable_corruption=True,
        history_length=ACTOR_HISTORY_LEN,
    )
    if GAIT_CLOCK:
        # Changelog 26: internal gait clock, LAST in the frame (models.py).
        # No noise: final.pt computes it exactly from its step counter.
        actor.terms["gait_clock"] = T(func=xo.gait_clock, params={"freq": GAIT_FREQ})
    critic = ObservationGroupCfg(
        terms={
            "command": command(),
            "base_ang_vel": T(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
            ),
            "projected_gravity": T(func=mdp.projected_gravity),
            "joint_pos": T(
                func=xo.joint_pos_rel_without_wheel,
                params={"asset_cfg": all_joints},
            ),
            "joint_vel": T(func=mdp.joint_vel_rel, scale=0.05),
            "actions": T(func=mdp.last_action),
            "pose_commands": pose_commands(),
            "base_lin_vel": T(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
                scale=2.0,
            ),
            "height_scan": T(
                func=envs_mdp.height_scan,
                params={"sensor_name": "terrain_scan"},
            ),
            "foot_air_time": T(
                func=mdp.foot_air_time,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_contact": T(
                func=mdp.foot_contact,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_contact_forces": T(
                func=mdp.foot_contact_forces,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_terrain_history": T(
                func=xo.foot_terrain_height_history,
                params={
                    "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                    "sensor_name": "foot_terrain_patch",
                    "history_len": 4,
                    "stride": 2,
                },
            ),
            # Stage 3: the value net sees the -1..+10 kg payload draw and COM
            # shift directly. Critic only -- the actor stays blind.
            "payload": T(func=xo.payload_system_privileged),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    if GAIT_CLOCK:
        critic.terms["gait_clock"] = T(func=xo.gait_clock, params={"freq": GAIT_FREQ})
    # +-100 on every term: pathological states (robots off the terrain grid
    # with missed rays, solver escapes) must not inject unbounded values into
    # the rollout batch, where a single inf NaNs the PPO update.
    # NaN guard, part 1 of 2 (part 2: the ``nan_detection`` termination).
    # The clip catches inf but NOT NaN (clamp(NaN) = NaN). mjlab runs the
    # terminations BEFORE the step's final sim.forward(), so a constraint solve
    # that goes NaN in that forward reaches the observations with qpos/qvel
    # still finite and no termination fired: the critic-only contact terms
    # carried it and rsl_rl's check_nan killed a run at iteration ~1000 (the
    # condim-6 wheel contact at sprint loads, changelog 17). "sanitize" zeroes
    # the bad values per term, BEFORE the history buffers, so a NaN never
    # enters the actor's 20-frame history; the env is reset on the next step.
    # Each check is one GPU sync: per term where history buffers need it (the
    # actor), once on the concatenated group for the history-free critic.
    actor.nan_policy = critic.nan_policy = "sanitize"
    actor.nan_check_per_term = True
    critic.nan_check_per_term = False
    for group in (actor, critic):
        for term in group.terms.values():
            term.clip = (-100.0, 100.0)
    return {"actor": actor, "critic": critic}


def dhav1w_highspeed_env_cfg(
    play: bool = False, flat_only: bool = False
) -> ManagerBasedRlEnvCfg:
    """The registered high-speed env.

    ``play`` is the viewer/evaluation variant (no DR, no curriculum, fixed
    1 m/s forward command, hardest terrain row). ``flat_only`` keeps the
    terrain grid but makes every tile flat, for quick debugging.
    """
    cfg = make_velocity_env_cfg()
    # cl 65: param7 keeps param6's terrain, episodes and lanes (see below).
    param7 = SPRINT_STAGE == "param7"
    param6_training = SPRINT_STAGE in ("param6", "param7") and not play
    cfg.episode_length_s = 24.0 if param6_training else EPISODE_LENGTH_S

    # ---- simulation ----
    # Contact budgets sized for the cylinder wheel primitives.
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.mujoco.impratio = 10
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None

    # ---- scene ----
    cfg.scene.entities = {"robot": get_dhav1w_robot_cfg(delayed=not play)}
    cfg.scene.sensors = _sensors(cfg.scene.sensors or (), include_trunk_guards=param6_training)
    generator = _terrain_generator(flat_only, "" if play else SPRINT_STAGE)
    if play:
        generator.num_rows = 5
        generator.num_cols = 5
        generator.border_width = 0.0 if PLANE_GROUND else 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = generator
    # Row 0 from scratch; raise it when warm-starting to skip ground a driving
    # policy already holds.
    cfg.scene.terrain.max_init_terrain_level = generator.num_rows - 1 if play else 0

    cfg.viewer.body_name = "base"
    cfg.viewer.distance = 2.0
    cfg.viewer.elevation = -10.0

    # ---- actions & observations ----
    cfg.actions = _actions()
    cfg.observations = _observations()

    # ---- commands ----
    # twist: lin_vel_x is overwritten every step by the `speed_levels`
    # curriculum; the value here only sets where it starts.
    upgrade_twist_command_cfg(cfg)
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.5, 0.5)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    # 10 s = two command segments per 20 s episode. With heading_command a
    # resample is a new heading as well as a new speed.
    twist.resampling_time_range = (10.0, 10.0)
    twist.rel_standing_envs = 0.15
    twist.rel_heading_envs = 0.5
    twist.heading_control_stiffness = 0.5
    # cl 65: XTERRA_PROBE_ENVS > 0 commands that share of moving envs up to
    # min(1.2 cap, cap + 0.5) on one axis (they never certify): a pull past
    # the current cap for the from-scratch param7 runs.
    twist.rel_probe_envs = 0.0 if play else float(os.environ.get("XTERRA_PROBE_ENVS", "") or 0.0)
    # Stage 4 dash lane: 30% of moving envs sit in the top 8% of the forward
    # box (they certify the speed gate), 15% stay in the 0.15-0.5 m/s band so
    # slow precision is not forgotten as the cap climbs.
    twist.rel_lowspeed_envs = 0.15
    # cl 49: XTERRA_ATCAP_ENVS overrides the share (pipeline_speed: 0.45).
    twist.rel_atcap_envs = float(os.environ.get("XTERRA_ATCAP_ENVS", "") or 0.30)
    twist.atcap_band_frac = 0.08
    twist.atcap_straight = param6_training
    twist.max_centripetal_accel = MAX_CENTRIPETAL_ACCEL
    # Turn-in-place lane: 10% of moving envs get v_xy = 0 and |w_z| 0.3-1.0
    # rad/s. Without it the policy never learned to skid-steer on the spot
    # (run 22-11-53: a 1 rad/s spin command gave 0.00 rad/s).
    # cl 67h: XTERRA_SPIN_ENVS overrides the share (yaw-in-place fine-tunes use more)
    twist.rel_spin_envs = float(os.environ.get("XTERRA_SPIN_ENVS", "") or 0.10)
    twist.spin_range = (0.3, 1.0)
    # Changelog 47: turn-at-speed lane -- forward stick + turn stick held:
    # v_x 2 m/s .. cap, v_y 0, |w_z| 35-100 % of the centrifugal cap, half
    # with a mid-leg S-curve flip. XTERRA_TURN_ENVS = share of moving envs
    # (0 = off, the default; pipeline_gtrack sets 0.2).
    twist.rel_turn_envs = float(os.environ.get("XTERRA_TURN_ENVS", "") or 0.0)
    twist.turn_speed_min = 2.0
    twist.turn_accel_frac = (0.35, 1.0)
    twist.turn_flip_prob = 0.5
    # Straight-dash lane: the 20% forward-lane envs (v_y = w_z = 0) leave
    # heading control, so nothing but the policy keeps them on line. They are
    # what the `straight_line_goal` reward scores.
    twist.forward_envs_hold_heading = True
    # Gear-shift lane: 25% of moving envs get one mid-leg step of 0.5-1.5 m/s
    # in v_x (70% up), 2-6 s into the leg -- the transmitter stick moving while
    # the robot is already rolling, e.g. 2.0 -> 3.0.
    twist.rel_shift_envs = 0.25
    # Changelog 51: brake lane = share of at-cap envs stopped mid-leg (0 = off).
    twist.rel_brake_envs = float(os.environ.get("XTERRA_BRAKE_ENVS", "") or 0.0)
    twist.brake_time_range = (4.0, 7.0)
    twist.brake_to_range = (0.0, 1.5)
    # Sprint commands stay on the flat and mild_rough columns.
    twist.terrain_x_caps = dict(SPEED_TERRAIN_X_CAPS)
    if SPRINT_STAGE in ("allground", "lstm20"):   # cl 66: slow only on very rough ground and drops
        _gen_cols = list(getattr(cfg.scene.terrain.terrain_generator, "sub_terrains", {}) or {})
        twist.terrain_x_caps = {_gen_cols.index(n): SPEED_TERRAIN_CAP
                                for n in ("random_rough", "drop2m") if n in _gen_cols}
    _cols = list(getattr(cfg.scene.terrain.terrain_generator, "sub_terrains", {}) or {})
    if "stairs" in _cols:   # cl 57: stairs column, slow commands only
        twist.terrain_x_caps[_cols.index("stairs")] = STAIRS_X_CAP
        if (LATERAL_STAIRS or SPRINT_STAGE in ("slope", "param6", "param7", "allground") or LSTM20_HIP_GATE) and not play:
            twist.lateral_stairs_column = _cols.index("stairs")
            twist.train_reverse_stairs = param6_training or SPRINT_STAGE == "allground" or LSTM20_HIP_GATE
            stairs = generator.sub_terrains["stairs"]
            twist.lateral_stairs_stop_x = stairs.run_up + stairs.num_steps * stairs.step_width + 0.4
            reset = cfg.events["reset_base"]
            reset.func = xdr.reset_root_for_lateral_stairs
            reset.params["column"] = twist.lateral_stairs_column
    if "long_slope" in _cols:
        ramp_column = _cols.index("long_slope")
        twist.long_slope_column = ramp_column
        twist.terrain_x_caps.pop(ramp_column, None)
        reset = cfg.events["reset_base"]
        reset.func = xdr.reset_root_for_long_slopes
        reset.params.update(column=ramp_column, stairs_column=twist.lateral_stairs_column,
                            include_steep_maneuvers=param6_training or SPRINT_STAGE in ("allground", "lstm20"),
                            include_reverse_stairs=twist.train_reverse_stairs)
    twist.shift_time_range = (2.0, 6.0)
    twist.shift_delta_range = (0.5, 1.5)
    twist.shift_up_prob = 0.7
    # Adaptive Command Scheduling (Tao et al. 2026, arXiv:2609.13289, Eq. 8):
    # the forward command is held within +-ACS_DELTA_V (1.0 m/s, the paper's
    # dv) of the robot's current forward speed, so a 9.5 m/s target never
    # arrives as an infeasible jump. 20 % of moving envs keep raw targets so
    # large steps (standstill -> dash) stay in the training distribution. The
    # speed curriculum scores ACS envs against their target (commands.py).
    twist.acs_delta_v = ACS_DELTA_V
    twist.rel_acs_envs = ACS_REL_ENVS
    twist.acs_delta_frac = ACS_DELTA_FRAC
    if SPRINT_STAGE == "allground" and not play:
        # cl 66: reverse / sideways / yaw trained properly on every ground:
        # pure sideways lane (as param7), turn-at-speed lane (cl 47); the spin
        # lane (10 %), standing lane (15 %), heading control (50 %) and reverse
        # commands down to -1.5 m/s stay as above; reverse-uphill and yaw on the
        # 20-25 deg ramps and reverse on stairs are switched on above.
        twist.rel_lateral_envs = float(os.environ.get("XTERRA_LATERAL_ENVS", "") or 0.15)
        twist.lateral_range = (0.3, 1.0)
        if twist.rel_turn_envs == 0.0:
            twist.rel_turn_envs = 0.20
    if SPRINT_STAGE == "lstm20" and not play:
        # cl 67: hips locked at 0 -> no sideways motion exists, so no v_y
        # command anywhere. Turning = forward + yaw command together (the
        # turn-at-speed lane from 1 m/s, the heading envs) or yaw alone (spin
        # lane, a skid turn on the wheels). At-cap sprints run straight.
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.rel_lateral_envs = 0.0
        if LSTM20_HIP_GATE:
            # cl 67b: sideways commands are back (the hip gate opens for them):
            # pure sideways lane as allground / param7.
            twist.ranges.lin_vel_y = (-1.0, 1.0)
            twist.rel_lateral_envs = float(os.environ.get("XTERRA_LATERAL_ENVS", "") or 0.15)
            twist.lateral_range = (0.3, 1.0)
        twist.rel_turn_envs = float(os.environ.get("XTERRA_TURN_ENVS", "") or 0.25)
        twist.turn_speed_min = 1.0
        twist.atcap_straight = True
    if param7:
        # cl 65: the policy observes a rate-limited command (final.pt applies
        # the same limiter), and a fixed share of envs go pure sideways.
        twist.cmd_rate_limit = PARAM7_CMD_RATE
        twist.rel_lateral_envs = 0.0 if play else PARAM7_LATERAL_ENVS
        twist.lateral_range = (0.3, 1.0)

    # base_pose: (height deviation, pitch, roll) around the INIT_STATE stance.
    pose_cmd = UniformBasePoseCommandCfg(
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
        height_sensor_name=None,
        default_height=STANCE_HEIGHT_M,
    )
    pose_cmd.ranges.height = (-0.30, 0.05)
    if SPRINT_STAGE == "lstm20":
        # cl 67: the robot always rides at its natural stance height, level
        # (the obs keeps the 3 pose slots; they are always 0).
        pose_cmd.ranges.height = (0.0, 0.0)
        pose_cmd.ranges.pitch = (0.0, 0.0)
        pose_cmd.ranges.roll = (0.0, 0.0)
        pose_cmd.rel_default_envs = 1.0
    cfg.commands["base_pose"] = pose_cmd

    # ---- events (domain randomization) ----
    cfg.events.pop("base_com", None)
    friction = cfg.events["foot_friction"]
    friction.params["asset_cfg"].geom_names = WHEEL_GEOMS
    friction.params["ranges"] = WHEEL_FRICTION_RANGE
    friction.params["operation"] = "abs"
    # Axis 2 of geom_friction = rolling resistance (only acts at condim 6).
    cfg.events["wheel_rolling_friction"] = EventTermCfg(
        mode="startup",
        func=dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS),
            "operation": "abs",
            "ranges": WHEEL_ROLLING_FRICTION_RANGE,
            "axes": [2],
            "shared_random": True,
        },
    )
    # Payload: mass/COM/inertia re-drawn on ONE global 4-6 s timer for the whole
    # fleet; `fixed_zero` pins the same 20% at nominal across redraws, so there
    # is always a stable unloaded population. Full band from step 0.
    cfg.events["base_inertia"] = EventTermCfg(
        func=xdr.pseudo_inertia_with_zero_frac,
        mode="interval",
        interval_range_s=PAYLOAD_RESAMPLE_S,
        is_global_time=True,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "alpha_range": PAYLOAD_ALPHA_RANGE,
            "t1_range": PAYLOAD_T1_RANGE,
            "t2_range": PAYLOAD_T2_RANGE,
            "t3_range": PAYLOAD_T3_RANGE,
            "zero_frac": PAYLOAD_ZERO_FRAC,
            "fixed_zero": True,
        },
    )
    # `interval_range_s` is a top-level field; setting it inside params is
    # silently ignored.
    push = cfg.events["push_robot"]
    # Spec 250 N x 0.1 s shove (Stage 2), every 2-4 s.
    push.interval_range_s = (2.0, 4.0)
    push.params["velocity_range"] = {
        "y": (-PUSH_VEL_XY, PUSH_VEL_XY),
        "x": (-1.10, 1.10),
        "z": (-0.35, 0.35),
        "roll": (-0.60, 0.60),
        "pitch": (-0.60, 0.60),
        "yaw": (-1.0, 1.0),
    }
    # mjlab's pd_gains raises on the wheel's velocity actuator, so it is
    # limited to the leg actuators (changelog 30, phase 4 only).
    if PD_DR > 0:
        cfg.events["leg_pd_gains"] = EventTermCfg(
            func=dr.pd_gains,
            mode="reset",
            params={
                # dr.pd_gains indexes actuator *groups* (hip/thigh, calf, wheel), not
                # joints, so pick the first two groups = all 12 leg motors.
                "asset_cfg": SceneEntityCfg("robot", actuator_ids=slice(0, 2)),
                "kp_range": (1.0 - PD_DR, 1.0 + PD_DR),
                "kd_range": (1.0 - PD_DR, 1.0 + PD_DR),
                "operation": "scale",
            },
        )

    # ---- rewards ----
    cfg.rewards = dhav1w_rewards()
    if param6_training:
        if "cross_axis_velocity" in cfg.rewards:
            cfg.rewards["cross_axis_velocity"].params["dead_zone_gain"] = 0.02
        cfg.rewards["heading_drift"].weight = -1.0
        cfg.rewards["straight_line_goal"].weight = 1.15
        cfg.rewards["stance_axle_placement"].params["min_speed"] = 1.5
    if param7:
        _add_param7_rewards(cfg.rewards)
        if PARAM7_PROGRESS_CMD_CAP > 0 and "directional_progress" in cfg.rewards:
            cfg.rewards["directional_progress"].params["cmd_cap"] = PARAM7_PROGRESS_CMD_CAP
    if twist.long_slope_column is not None:
        cfg.rewards["flat_orientation"].params.update(
            sensor_names=("terrain_scan",), terrain_column=twist.long_slope_column,
        )
        if param6_training:
            cfg.rewards["flat_orientation"].params["terrain_weight"] = 2.0
        cfg.rewards["long_slope_progress"] = RewardTermCfg(
            func=xr.long_slope_progress, weight=2.0,
            params={"terrain_column": twist.long_slope_column},
        )
    if OPTGAIT_PATH or MIN_REWARDS:
        cfg.rewards = _optgait_rewards(cfg.rewards)
    if SPRINT_STAGE == "lstm20":
        cfg.rewards = _lstm20_rewards(cfg.rewards, list(generator.sub_terrains))
    # Changelog 37: TensorBoard Episode_Metrics/ceiling_thigh, ceiling_calf =
    # share of time at a >= 7 m/s command that those motors spend driving on
    # their torque-speed ceiling (target band XTERRA_CEILING_LO..HI).
    if CEILING_WEIGHT != 0.0:
        from mjlab.managers import MetricsTermCfg
        from xterra_loco.mjlab.tasks.velocity.mdp import rewards as _xr
        for grp in ("thigh", "calf"):
            cfg.metrics[f"ceiling_{grp}"] = MetricsTermCfg(
                func=_xr.motor_ceiling_share, reduce="last",
                params={"key": grp, "command_name": "twist", "min_cmd": 7.0,
                        "asset_cfg": SceneEntityCfg(
                            "robot", joint_names=tuple(f"{leg}_{grp}_joint" for leg in LEG_ORDER),
                            preserve_order=True)},
            )

    # ---- terminations: time_out + trunk contact + divergence guard ----
    for name in ("fell_over", "illegal_contact", "out_of_terrain_bounds"):
        cfg.terminations.pop(name, None)
    cfg.terminations["base_contact"] = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
    )
    # max_lin_vel sits above the command-box corner so a fully tracked command
    # cannot itself terminate the episode.
    cfg.terminations["bad_root_state"] = TerminationTermCfg(
        func=xt.bad_root_state,
        params={"max_ang_vel": 20.0, "max_lin_vel": 15.0},
    )
    # NaN guard, part 2 of 2 (part 1: ``nan_policy`` in _observations). Any
    # NaN/Inf in qpos, qvel, qacc, the solver warm-start or ANY sensor reading
    # (contact forces included) ends the episode. bad_root_state only sees
    # qpos/qvel, so a NaN that sits in qacc or a contact sensor slipped past
    # it. Logged as Episode_Termination/nan_detection: it should stay ~0; a
    # sustained rate means the contact model is unstable somewhere.
    cfg.terminations["nan_detection"] = TerminationTermCfg(
        func=envs_mdp.nan_detection,
    )
    # Changelog 17: self-collision is a failure, as on the leaderboard (one
    # robot-vs-robot contact unranks a run, exactly like a fall). Until now it
    # only cost the wheel-spacing proxies in the reward table.
    # ``XTERRA_SELFCOL_TERM=0`` keeps the sensor and the reward term but does
    # not end the episode.
    if os.environ.get("XTERRA_SELFCOL_TERM", "1").strip().lower() not in ("0", "false", "no", "off"):
        cfg.terminations["self_collision"] = TerminationTermCfg(
            func=mdp.illegal_contact,
            params={"sensor_name": "self_collision",
                    "force_threshold": SELF_COLLISION_FORCE_N},
        )
    # Stage 2: the real run ends at 70 deg pitch/roll. Hard cut at 60 deg, a
    # 10 deg buffer inside the trip.
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(TILT_HARD_DEG)},
    )
    # Stage 7: CaT -- termination probability ramps 40 -> 60 deg, so the
    # approach to the trip is priced smoothly as lost future return.
    cfg.terminations["soft_tilt"] = TerminationTermCfg(
        func=xt.soft_tilt_termination,
        params={"start_deg": TILT_SOFT_START_DEG, "end_deg": TILT_HARD_DEG},
    )

    # ---- curriculum ----
    if os.environ.get("XTERRA_BRAKE_RAMP_ITERS", "").strip():   # cl 67p: start on the old braking law
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _dc
        _dc.BRAKE_BLEND["alpha"] = 0.0 if float(os.environ["XTERRA_BRAKE_RAMP_ITERS"].split()[0]) > 0 else 1.0
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        ),
        # Stage 4: one forward speed cap for the fleet (0.8 -> 9.5 m/s), raised
        # when the fleet tracks near the cap well (pooled high-band relative
        # error < 0.22, loosening to 0.45 at 9.5 m/s above SPEED_FAST_FROM),
        # lowered when it does not (> 0.40 -> 0.65) or falls too often. Independent of terrain level. It
        # also rescales the x tracking std_max and the progress cap with it.
        "speed_levels": CurriculumTermCfg(
            func=speed_from_tracking_performance,
            params={
                "command_name": "twist",
                "x_min": SPEED_X_MIN,
                "x_max": SPEED_X_MAX,
                "reverse_max": SPEED_REVERSE_MAX,
                "fast_from": SPEED_FAST_FROM,
                # Decide on flat + mild_rough only (columns 0 and 1 of
                # _terrain_generator's sub_terrains, 60 % of the fleet): the
                # columns that receive sprint commands.
                "pool_terrain_cols": SPEED_POOL_TERRAIN_COLS,
                "step_up_slow": SPEED_STEP_UP_SLOW,
                "start_cap": _speed_start(),
                # cl 66f: the optgait run walks the cap faster (its feed-forward
                # already carries the gait); defaults = the old 0.05 / 2000.
                "step_up": float(os.environ.get("XTERRA_SPEED_STEP_UP", "") or 0.05),
                "min_band_samples": float(os.environ.get("XTERRA_SPEED_MIN_BAND", "") or 2000.0),
            },
        ),
        **({"brake_blend": CurriculumTermCfg(
            func=__import__("xterra_loco.mjlab.tasks.velocity.mdp.curriculums", fromlist=["brake_blend"]).brake_blend,
            params={"iter_start": float(os.environ["XTERRA_BRAKE_RAMP_ITERS"].split()[0]),
                    "iter_full": float(os.environ["XTERRA_BRAKE_RAMP_ITERS"].split()[1])})}
           if os.environ.get("XTERRA_BRAKE_RAMP_ITERS", "").strip() else {}),   # cl 67p
        # cl 49: read-only top-speed probe -> "[speed-probe]" log line every
        # 50 iterations + Curriculum/speed_probe/* in TensorBoard.
        "speed_probe": CurriculumTermCfg(
            func=speed_probe,
            params={"command_name": "twist", "report_every_steps": 1200},
        ),
    }

    if play:
        _apply_play(cfg, twist, pose_cmd)
    return cfg


def _apply_play(cfg, twist, pose_cmd) -> None:
    """Deterministic viewer/eval variant: no DR, no curriculum, 1 m/s forward."""
    cfg.observations["actor"].enable_corruption = False
    for name in ("push_robot", "base_inertia", "foot_friction"):
        cfg.events.pop(name, None)
    # Stochastic termination would make viewer/eval rollouts non-repeatable.
    cfg.terminations.pop("soft_tilt", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
        func=envs_mdp.randomize_terrain,
        mode="reset",
        params={},
    )
    cfg.curriculum = {}
    twist.ranges.lin_vel_x = (1.0, 1.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.ranges.heading = None
    twist.heading_command = False
    twist.rel_standing_envs = 0.0
    twist.rel_shift_envs = 0.0
    # Viewer/eval commands are applied exactly as given (ACS is a training-time
    # command schedule only; the evaluator's transmitter does not ramp).
    twist.acs_delta_v = None
    pose_cmd.ranges.height = (0.0, 0.0)
    pose_cmd.ranges.pitch = (0.0, 0.0)
    pose_cmd.ranges.roll = (0.0, 0.0)
    pose_cmd.rel_default_envs = 1.0
