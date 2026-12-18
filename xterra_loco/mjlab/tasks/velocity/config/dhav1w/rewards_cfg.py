"""Reward table for the DHAV-1W high-speed velocity task (48 terms).

This is the file to edit when changing reward weights. Implementations live in
``mdp/rewards.py``.

Tracking kernels: ``track_*_percmd_exp`` scores ``exp(-e^2 / std^2)`` with
``std = clip(k * |cmd|, std_min, std_max)``. ``std_max`` MUST scale with the
forward speed ceiling (``speed_levels`` ``x_max`` in ``env_cfg.py``): at a
0.25 cap a 1 m/s error at a 3 m/s command pays ``exp(-16) ~ 1e-7`` with a
gradient of the same order, only the penalties keep slope, and standing still
wins. ``0.4 = k (0.4) * x_max (1.0)`` keeps std proportional to the command;
``std_min`` 0.1 keeps slow and standing commands judged as tightly as before.
``track_lin_vel_y`` and ``track_ang_vel_z`` keep 0.25 -- their ceilings do not
move, and a tight lateral kernel suppresses drift.

The ``std_max`` values below are only the STARTING values: the registered
``speed_from_tracking_performance`` curriculum rewrites ``std_max`` of
``track_lin_vel_x`` / ``track_avg_lin_vel_xy`` and ``max_progress_rate`` of
``directional_progress`` every reset, scaled with the live speed cap.

Research-plan changes (see docs/config_migration.md):

* Stage 5 -- actuator reserve & CoT: ``torque_reserve``,
  ``joint_velocity_reserve``, ``wheel_action_saturation``,
  ``mechanical_power`` (all 16 joints) and ``support_polygon`` are now weighted.
* Stage 7 -- speed-adaptive posture: ``base_height`` lowers its target by up
  to 4 cm and ``flat_orientation`` frees up to 0.08 rad of nose-down pitch as
  the forward command rises from 2.0 to 3.0 m/s.

Changelog 17 (measured on the 5.6 m/s policy, see that entry):

* the fast gait is a flying trot, so ``bound_pair_sync`` / ``bound_phase`` are
  replaced by ``diagonal_gait``;
* the thigh runs on its torque-speed curve at every touchdown and the knee in
  late stance, so the leg reserve terms are lifted fully at fast commands (the
  simulator's DC-motor clip is the constraint, as in Shin et al. 2023);
* the lateral / yaw kernels widen with the forward command above 3.3 m/s;
* a fall costs more at a fast command, and self-collision is a contact term
  (and a termination, ``env_cfg.py``) instead of a wheel-spacing proxy only.

Changelog 20: the knee reserve terms are lifted fully at fast commands again
(``CALF_FAST_RELAX`` 0.25 -> 1.0, i.e. back to entry 17). Entry 18 kept them
75 % on to move the stance stroke from the knee to the thigh. Measured on the
two runs trained with that (param7, params8): the knees did come off their
limit, but the thighs slowed down as well and the gait got slower, not
thigh-driven. See the constant and ``changelog/20_*.md``.

Changelog 22 (``research_notes/reward_function_improvements.md``, P1-P5):

* P1 (``mdp/rewards.py``, ``mdp/commands.py``): ``directional_progress``,
  ``track_avg_lin_vel_xy`` and ``speed_error_closure`` detect a new command
  leg from the command term's ``leg_id``, not from ``cmd != prev_cmd``. Under
  ACS the delivered command moves every step and those terms (and
  ``off_direction``, which reads the progress anchor) paid ~0;
  ``speed_error_closure`` now scores ACS envs against their target.
* P2 heading drift: ``heading_drift`` -0.5 -> -1.5; ``straight_line_goal``
  lookahead scales with speed (0.6 s), heavy-tailed kernel, re-anchor 0.8.
* P3 stance-load taxes lifted at speed: ``joint_torques`` 0 -> 1.0,
  ``ground_reaction_force_moving`` 0.75 -> 1.0, ``soft_landing`` 0.5 -> 0.75
  with an 800 N clamp per wheel.
* P4 stroke taxes: ``action_rate`` / ``smoothness`` split into hip+knee
  (unchanged relax) and thigh (``*_thigh``: 1.0 / 0.9 relax);
  ``joint_pos_penalty`` relax 0.5 -> 0.8.
* P5 removed: ``thigh_stance_power`` (+0.03/s, inert) and the
  ``self_collision`` reward (the termination + ``termination_penalty`` price
  the same step).
"""

import os

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import (
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_VEL_LIMIT,
)
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.rl.models import GAIT_CLOCK, GAIT_FREQ, GAIT_OFFSETS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
# The leg reserves are split in two (entry 18): the knee keeps most of its
# penalty at fast commands, the hip/thigh pair does not.
HIP_THIGH_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint")
CALF_JOINT_NAMES = (".*_calf_joint",)
WHEEL_JOINT_NAMES = (".*_wheel_joint",)
LEG_ORDER = ("FL", "FR", "RL", "RR")
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEG_ORDER)
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEG_ORDER)
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)

# Raw wheel action at which the velocity-target clip saturates:
# 45 rad/s / scale 5.0 = 9.0. Past it no reward can see the action.
WHEEL_ACTION_SATURATION = DHAV1W_WHEEL_VEL_LIMIT / DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"]

# Stage 7 speed-adaptive posture ramp: off below 2.0 m/s, full at 3.0 m/s.
POSTURE_SPEED_START = 2.0
POSTURE_SPEED_FULL = 3.0

# Leg-gait ramp: off below 3.3 m/s (pure rolling up to just under the 3.44 m/s
# wheel ceiling), full at 3.8 m/s. (Named for the Stage 8 bounding terms, which
# changelog 17 replaced with ``diagonal_gait``; every fast-only term uses it.)
BOUND_SPEED_START = 3.3
BOUND_SPEED_FULL = 3.8

# Stage 9 -- legs add propulsion. Measured (eval, flat, model_3000 of run
# 2026-11-07_23-25-58): at 3.4 / 3.8 / 4.0 m/s commands the robot rolls at
# 3.05 / 3.08 / 3.09 m/s with the wheels at 38.35 rad/s delivering 2.07 N.m,
# which IS the DC-motor curve at that speed (14 * (1 - 38.35/45)). Wheels are
# maxed; ~0.21 m/s more is lost to contact slip. Anything faster has to come
# from the legs. Physical limits are untouched; only rewards change, and only
# for commands above BOUND_SPEED_START.
ROLL_CEILING = 3.1
# Wheel RIM speed at that ceiling: 38.35 rad/s x 0.086 m. The body is ~0.2 m/s
# slower (contact slip), so crediting rim speed only up to ROLL_CEILING cut
# the credit off ~2 rad/s before the wheel is actually maxed.
WHEEL_RIM_CEILING = 3.3
# diagonal_gait gate: pay the gait once the robot is moving at this speed,
# rather than at 0.9 x command (3.6 m/s at a 4.0 command -- unreachable by
# rolling, so the term would never fire).
BOUND_MIN_SPEED = 2.9
# Changelog 23: target fore-aft axle offset from the hip pitch axis for a
# loaded wheel at speed (FL, FR, RL, RR), base frame [m]. 0 = stance centred
# under the hip, the optimum of research_notes/top_speed_math.md for both
# ends (front and rear windows came out at xc = 0.00 +- 0.02).
STANCE_X_TARGET = (0.0, 0.0, 0.0, 0.0)
# Changelog 24: the placement target starts at param6's measured stance
# centres (front -0.05, rear -0.10 m; deadband 0.06 covers the rest) and
# reaches STANCE_X_TARGET after XTERRA_PLACE_RAMP_ITERS PPO iterations (24 env
# steps each). 1500 iterations = ~1-sigma steps of the rear thigh mean.
STANCE_X_START = (-0.05, -0.05, -0.10, -0.10)
PLACE_RAMP_STEPS = int(float(os.environ.get("XTERRA_PLACE_RAMP_ITERS", "1500")) * 24)


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name, "")
    return float(v) if v.strip() else default


# Changelog 24 switches (env vars, read when the reward table is built).
# Stance height floor: target = nominal 0.44049 + TALL_DH, 0 = off. 0.005 by
# default (top_speed_math.md §3 + the 2.8 cm train/evaluator height gap:
# training 0.445 ~ evaluator 0.47, the top of the model's best range; 0.03
# would mean ~0.50 m in the evaluator, near full leg extension).
TALL_DH = _env_float("XTERRA_TALL_DH", 0.005)
TALL_WEIGHT = _env_float("XTERRA_TALL_WEIGHT", -8.0)
# Changelog 49: absolute stance-height floor [m, training height] at fast
# commands; overrides TALL_DH when > 0 (pipeline_speed: 0.41). Training reads
# ~2.8 cm below the evaluator (cl 24), so 0.41 here ~ 0.438 there.
STANCE_TARGET = _env_float("XTERRA_STANCE_TARGET", 0.0)
# start_nose_dive allowance [rad] before it charges (default 0.05 = 2.9 deg).
START_NOSE_ALLOW = _env_float("XTERRA_START_NOSE_ALLOW", 0.05)
# cl 50: start_nose_dive only in the first N s after the forward target
# changes (full until N-0.5 s, off at N). 0 = no time gate (as before).
START_NOSE_SECS = _env_float("XTERRA_START_NOSE_SECS", 0.0)
# Changelog 51: smooth braking (0 = term off, the default everywhere).
BRAKE_WEIGHT = _env_float("XTERRA_BRAKE_WEIGHT", 0.0)               # smooth braking
BRAKE_A_MAX = _env_float("XTERRA_BRAKE_A_MAX", 4.0)                 # m/s^2 free decel
# Changelog 52: GALLOP-60 -- gait clock (XTERRA_GAIT_CLOCK=1) with a transverse
# gallop schedule whose pair lag walks from the trot (half a clock cycle) to
# XTERRA_G60_GOAL, plus a heavy penalty for any pair lag beyond the target.
G60_SCHED_WEIGHT = _env_float("XTERRA_G60_SCHED_WEIGHT", 0.0)      # schedule reward
G60_LAG_WEIGHT = _env_float("XTERRA_G60_LAG_WEIGHT", 0.0)          # lag penalty
G60_GOAL = _env_float("XTERRA_G60_GOAL", 0.060)                    # s
G60_START = _env_float("XTERRA_G60_START", 0.0)                    # s; 0 = half a clock cycle
G60_STEP = _env_float("XTERRA_G60_STEP", 0.005)                    # s per promotion
G60_TOL = _env_float("XTERRA_G60_TOL", 0.010)                      # s free above the target
G60_CAP_MIN = _env_float("XTERRA_G60_CAP_MIN", 6.0)                # fleet cap before it moves
G60_PROMOTE = _env_float("XTERRA_G60_PROMOTE", 0.60)
G60_DUTY = _env_float("XTERRA_G60_DUTY", 0.25)
G60_LEAD = (os.environ.get("XTERRA_G60_LEAD", "") or "left").strip().lower()
G60_FAST_START = _env_float("XTERRA_G60_FAST_START", 3.5)
G60_FAST_FULL = _env_float("XTERRA_G60_FAST_FULL", 5.0)
YAW_SMOOTH_WEIGHT = _env_float("XTERRA_YAW_SMOOTH_WEIGHT", 0.0)    # smooth turning
# Changelog 53: the leg action scale is 40/Kp (cl 29), so at Kp 150 the same
# joint motion needs 1.5x the action and the squared action-rate / smoothness
# penalties charge it 2.25x what they charged at Kp 100 (model_3000). This
# multiplies the six LEG action-rate / smoothness weights; (100/Kp)^2 = 0.444
# at Kp 150 prices the same physical leg motion as at Kp 100. 1 = as before.
LEG_ACT_PEN_SCALE = _env_float("XTERRA_LEG_ACT_PEN_SCALE", 1.0)
# Changelog 55: knee speed guard. On the organisers' motor (flipped braking)
# the knee has NO torque either way above its 12.17 rad/s no-load speed; the
# Manish model's scorecard on that motor fails ONLY at >= 8 m/s commands, all
# but one by the calf hitting the hip in swing (the knee cannot stop its swing).
# calf_velocity_reserve (|w|/w_nl above 0.85 = 10.3 rad/s) already prices that,
# but FAST_RELAX switches it off at fast commands. XTERRA_KNEE_GUARD=w > 0
# keeps it ON at every speed with weight w (stance knee speeds stay below
# 0.85: model_3000 6-8.5 rad/s). 0 = as before (weight 0.2, off at speed).
KNEE_GUARD = _env_float("XTERRA_KNEE_GUARD", 0.0)
THIGH_KNEE_PROPULSION = _env_float("XTERRA_THIGH_KNEE_PROPULSION", 0.0)
FRONT_TOUCHDOWN_BRAKE = _env_float("XTERRA_FRONT_TOUCHDOWN_BRAKE", 0.0)
LAUNCH_REAR_HEIGHT = _env_float("XTERRA_LAUNCH_REAR_HEIGHT", 0.0)
# Changelog 58: stance ceiling for the motors run A leaves idle in stance
# (front knees 2-4 %, rear thighs 0-2 % on their curve). 0 = off.
STANCE_CEIL_WEIGHT = _env_float("XTERRA_STANCE_CEIL_WEIGHT", 0.0)
STANCE_CEIL_LO = _env_float("XTERRA_STANCE_CEIL_LO", 0.50)
STANCE_CEIL_HI = _env_float("XTERRA_STANCE_CEIL_HI", 0.60)
STANCE_CEIL_JOINTS = tuple((os.environ.get("XTERRA_STANCE_CEIL_JOINTS", "") or
                            "FL_calf_joint,FR_calf_joint,RL_thigh_joint,RR_thigh_joint").split(","))
# diagonal_gait weight; 0 drops the term (measured +0.04-0.06/s: near inert).
DIAG_GAIT_WEIGHT = _env_float("XTERRA_DIAG_GAIT", 0.3)
# Changelog 25 switches (0 drops the term). boba/model_9999 stances last
# 31-34 ms (1.6 ticks at 50 Hz) and the thigh brakes in the last third of each.
STANCE_DWELL_WEIGHT = _env_float("XTERRA_STANCE_DWELL", 0.05)
THIGH_BRAKE_WEIGHT = _env_float("XTERRA_THIGH_BRAKE", -2.0)
# Changelog 26: gait clock (models.GAIT_CLOCK, XTERRA_GAIT_CLOCK=1) and its
# contact schedule. Duty 0.25 at 3.5 Hz = 71 ms stance (3.6 ticks), swing
# 214 ms (boba: 195), i.e. the nearest gait to boba with a 2x longer stance.
GAIT_SCHEDULE_WEIGHT = _env_float("XTERRA_GAIT_WEIGHT", 1.0)
GAIT_DUTY = _env_float("XTERRA_GAIT_DUTY", 0.25)
# Changelog 32: XTERRA_PAIR_WEIGHT now weights xr.pair_stance_sync (the two
# wheels of a pair loaded at the same time, Jaccard index of their stances),
# which replaces cl 31's pair_load_share. 0 = off. Pairs follow
# XTERRA_PAIR_KIND (bound: front pair / rear pair; trot: diagonals), default =
# the gait clock's kind.
PAIR_WEIGHT = _env_float("XTERRA_PAIR_WEIGHT", 0.0)
# Changelog 32: xr.wheel_support -- average number of loaded wheels S at speed
# (load per loaded wheel = m g / S). 0 = off. SUPPORT_REF = S paid in full.
SUPPORT_WEIGHT = _env_float("XTERRA_SUPPORT_WEIGHT", 0.0)
SUPPORT_REF = _env_float("XTERRA_SUPPORT_REF", 1.2)
# Changelog 33: xr.gait_reference -- follow an offline-optimised gait
# (scripts/gait_opt.py --export-ref). 0 = off.
REF_WEIGHT = _env_float("XTERRA_REF_WEIGHT", 0.0)
REF_SIGMA = _env_float("XTERRA_REF_SIGMA", 0.3)
# Changelog 37: leg motors on their torque-speed CEILING band_lo..band_hi of
# the time at fast commands (xr.motor_ceiling_band). 0 = off (all older runs).
# Joints: thigh + knee (the drive motors). The hip (abduction) motors only
# steer the leg sideways; XTERRA_CEILING_HIP=1 adds them anyway.
CEILING_WEIGHT = _env_float("XTERRA_CEILING_WEIGHT", 0.0)
CEILING_LO = _env_float("XTERRA_CEILING_LO", 0.70)
CEILING_HI = _env_float("XTERRA_CEILING_HI", 0.80)
# Changelog 38: a separate THIGH ceiling term with its own band and weight.
# When it is on, motor_ceiling above covers the knees only.
CEILING_THIGH_WEIGHT = _env_float("XTERRA_CEILING_THIGH_WEIGHT", 0.0)
CEILING_THIGH_LO = _env_float("XTERRA_CEILING_THIGH_LO", 0.50)
CEILING_THIGH_HI = _env_float("XTERRA_CEILING_THIGH_HI", 0.60)
# Changelog 43: fleet gate for the thigh term on the speed curriculum's cap
# (0 = no gate). The term fades in from CAP_START to CAP_FULL m/s of cap.
CEILING_THIGH_CAP_START = _env_float("XTERRA_CEILING_THIGH_CAP_START", 0.0)
CEILING_THIGH_CAP_FULL = _env_float("XTERRA_CEILING_THIGH_CAP_FULL", 0.0)
_CEIL_J = ("thigh", "calf") if CEILING_THIGH_WEIGHT == 0.0 else ("calf",)
if _env_float("XTERRA_CEILING_HIP", 0.0) > 0:
    _CEIL_J = ("hip",) + _CEIL_J
CEILING_JOINTS = tuple(f"{leg}_{j}_joint" for leg in LEG_ORDER for j in _CEIL_J)
# Changelog 38: hip_wobble (sideways leg swing + yaw-rate error) at speed.
WOBBLE_WEIGHT = _env_float("XTERRA_WOBBLE_WEIGHT", 0.0)
# Changelog 47: posture and yaw tracking while TURNING AT SPEED (active only
# when the commanded |v_x * w_z| passes 0.5 -> 1.5 m/s^2). 0 = off.
TURN_POSTURE_WEIGHT = _env_float("XTERRA_TURN_POSTURE_WEIGHT", 0.0)
TURN_TRACK_WEIGHT = _env_float("XTERRA_TURN_TRACK_WEIGHT", 0.0)
# Changelog 48: the four penalties Manish was trained under -- the teammate's
# code (xterra_train_transfer.tar.gz, his changelog 38), copied verbatim:
# nose_down_limit (weight -1, strength `gain` = NOSE_WEIGHT, speed-capped),
# lateral_wheel_spacing, cross_axis_velocity, cross_axis_yaw. On when
# warm-starting Manish; his per-term knobs and defaults are kept.
MANISH_TERMS = _env_float("XTERRA_MANISH_TERMS", 0.0) > 0
NOSE_WEIGHT = _env_float("XTERRA_NOSE_WEIGHT", 2.0)
SPACING_WEIGHT = _env_float("XTERRA_SPACING_WEIGHT", 1.0)
CROSS_XY_WEIGHT = _env_float("XTERRA_CROSS_XY_WEIGHT", 2.0)
CROSS_YAW_WEIGHT = _env_float("XTERRA_CROSS_YAW_WEIGHT", 0.5)
# Changelog 48: nose-dive while getting up to speed (start / upshift). 0 = off.
START_NOSE_WEIGHT = _env_float("XTERRA_START_NOSE_WEIGHT", 0.0)
# Changelog 39: gallop_lag -- price per gallop footfall (front pair / rear pair
# landing 10-60 ms apart). 0 = off.
GALLOP_WEIGHT = _env_float("XTERRA_GALLOP_WEIGHT", 0.0)
GALLOP_LAG_LO = _env_float("XTERRA_GALLOP_LAG_LO", 0.010)
GALLOP_LAG_HI = _env_float("XTERRA_GALLOP_LAG_HI", 0.060)
GALLOP_LAG_FADE = _env_float("XTERRA_GALLOP_LAG_FADE", 0.110)
# Changelog 40: "rotary" | "transverse" | "any"; off-pattern footfalls pay x0.3.
GALLOP_PATTERN = (os.environ.get("XTERRA_GALLOP_PATTERN", "") or "any").strip().lower()
GALLOP_OFF_SCALE = _env_float("XTERRA_GALLOP_OFF_SCALE", 0.3)
# Changelog 41 (option b, off by default): forward command where gallop_lag
# starts / is full (default 5 -> 7 m/s), and how much of the body-tilt
# penalties (flat_orientation, ang_vel_xy) is lifted at fast commands
# (default FAST_RELAX: 0.5 / 0.75; a two-flight gallop pitches 16-20 deg).
GALLOP_FAST_START = _env_float("XTERRA_GALLOP_FAST_START", 5.0)
GALLOP_FAST_FULL = _env_float("XTERRA_GALLOP_FAST_FULL", 7.0)
TILT_RELAX = _env_float("XTERRA_TILT_RELAX", -1.0)
# Changelog 44: gallop_lag_track -- Gaussian pay around a MOVING target lag
# between the two wheels of an end pair; the target walks from the trot's
# lag (LAG_START) to a gallop (LAG_GOAL) as the fleet catches up. 0 = off.
GTRACK_WEIGHT = _env_float("XTERRA_GTRACK_WEIGHT", 0.0)
GTRACK_LAG_START = _env_float("XTERRA_GTRACK_LAG_START", 0.105)
GTRACK_LAG_GOAL = _env_float("XTERRA_GTRACK_LAG_GOAL", 0.035)
GTRACK_LAG_STEP = _env_float("XTERRA_GTRACK_LAG_STEP", 0.005)
GTRACK_SIGMA = _env_float("XTERRA_GTRACK_SIGMA", 0.020)
GTRACK_PROMOTE = _env_float("XTERRA_GTRACK_PROMOTE", 0.65)
GTRACK_CHECK = int(_env_float("XTERRA_GTRACK_CHECK", 1200))
GTRACK_PATTERN = (os.environ.get("XTERRA_GTRACK_PATTERN", "") or "rotary").strip().lower()
GTRACK_OFF_SCALE = _env_float("XTERRA_GTRACK_OFF_SCALE", 0.5)
REF_FILE = (os.environ.get("XTERRA_REF_FILE", "") or str(
    __import__("pathlib").Path(__file__).resolve().parents[5]
    / "mjlab/assets/dhav1w/gaits/gallop_ref.json"))
# Wheel-only rolling ceiling the cl 32 shaping terms are gated on
# (WHEEL_MAX_SPEED 40 rad/s x 0.086 m).
V_ROLL = 3.44
PAIR_KIND = (os.environ.get("XTERRA_PAIR_KIND", "") or os.environ.get("XTERRA_GAIT_KIND", "") or "bound").strip()
PAIR_INDEX = {"bound": ((0, 1), (2, 3)), "trot": ((0, 3), (1, 2)), "pace": ((0, 2), (1, 3)),
              "pronk": ((0, 1), (2, 3)), "gallop": ((0, 1), (2, 3))}.get(PAIR_KIND, ((0, 1), (2, 3)))
# Changelog 31: leg_safe_distance weight (front axles apart sideways).
SAFE_WEIGHT = _env_float("XTERRA_SAFE_WEIGHT", 0.2)
# Changelog 26: XTERRA_LEAN=1 keeps only LEAN_TERMS (speed, safety, posture at
# rest, hardware hygiene). The full table is 55 terms, ~20 of them under
# 0.1/s at a 9 m/s command (reward_budget.py on boba).
LEAN = _env_float("XTERRA_LEAN", 0.0) > 0.0
LEAN_TERMS = (
    # speed and command tracking
    "track_lin_vel_x", "track_lin_vel_x_lin", "track_lin_vel_y",
    "track_ang_vel_z", "track_ang_vel_z_lin", "directional_progress",
    "speed_surplus", "heading_drift",
    # body stability
    "lin_vel_z", "ang_vel_xy", "flat_orientation", "base_height", "stance_height",
    "termination_penalty",
    # hardware hygiene
    "joint_torques", "action_rate", "action_rate_knee", "action_rate_thigh",
    "wheel_action_rate", "wheel_action_saturation", "cost_of_transport",
    "joint_pos_limit", "leg_clearance",
    # stand in the calibrated pose at zero command
    "joint_pos_penalty", "stand_still",
    # gait
    "diagonal_gait", "stance_dwell", "thigh_stance_braking", "gait_schedule",
    "pair_stance_sync", "wheel_support", "gait_reference",
)
# Fall price by the 0.5 s average of the speed reached (P6); 0 = by command.
FALL_BY_SPEED = _env_float("XTERRA_FALL_BY_SPEED", 1.0) > 0.0
# Top of the forward command box (env_cfg.SPEED_X_MAX); the fall penalty
# reaches its full multiple there.
SPEED_BOX_TOP = float(os.environ.get("XTERRA_SPEED_X_MAX", "") or 9.5)   # follows env_cfg.SPEED_X_MAX (cl 66q)
# A failure at a SPEED_BOX_TOP command costs (1 + this) x a failure at walking
# pace: 6 -> 30. See ``termination_penalty``.
FALL_FAST_GAIN = 4.0
# Lateral / yaw kernel std added per m/s of forward command above
# BOUND_SPEED_START: 0.1 -> 0.285 at a 7.0 command, 0.41 at 9.5.
CROSS_STD_FAST_GAIN = 0.05
# Self-collision: any robot-vs-robot contact above this normal force, the
# scorecard's own threshold (eval_scorecard_dhav1w.py --self-force-n).
SELF_COLLISION_FORCE_N = 1.0
# Share of the KNEE reserve penalties lifted at fast commands; the hip/thigh
# share is lifted fully (FAST_RELAX below).
#
# Entry 18 set this to 0.25 (knee penalties 75 % ON at speed) so that the
# stance stroke would move from the saturated knee to the thigh. Entry 20 puts
# it back to 1.0. Measured in the evaluator at a 9 m/s command, steady state:
#
#                         param6 (1.0, 6.20 m/s)   params8 (0.25, 5.42 m/s)
#   knee  p95 speed / no-load     92-109 %               86-88 %
#   front thigh, same             67 %                   38-39 %
#   rear thigh, same              34-40 %                34-38 %
#   stance sweep (axle vs trunk)  2.5-3.3 m/s            2.0-2.4 m/s
#   load per stance wheel, mean   316-430 N              269-310 N
#
# The knee did back off, but the thigh did not take over: the policy bought
# the knee margin with a gentler, slower gait. In stance the REAR knee sits on
# its torque-speed curve 91-98 % of the time while turning at only 38-45 % of
# its no-load speed, because it is holding 400-640 N, not because it is
# sweeping. ``calf_torque_reserve`` prices exactly that, so it taxes the
# stance itself: in the training env the two knee terms cost the 6.2 m/s gait
# -0.38 per second against -0.15 for the 5.4 m/s gait, a fifth of what the
# extra speed earns. The simulator's DC-motor clip still enforces the curve.
CALF_FAST_RELAX = 1.0
# How much of each leg-restraining penalty is lifted at BOUND_SPEED_FULL.
# 0 below BOUND_SPEED_START, so rolling is unchanged.
FAST_RELAX = {
    "lin_vel_z": 0.75,          # a bound has vertical bob
    "ang_vel_xy": 0.75,         # ... and pitch oscillation
    "flat_orientation": 0.5,
    # 0.5 -> 0.8 (entry 22, P4): stroke amplitude grows with speed.
    "joint_pos_penalty": 0.8,   # legs must sweep away from the default pose
    # 0.5 -> 0.75 (entry 13): at a 6.0 command this was still -0.17/step, the
    # largest leg-motion tax left after bound_pair_sync.
    # Entry 22 (P4): these two now cover hip + knee only; the thigh columns
    # are their own terms, lifted further. A thigh-driven stroke needs large
    # target leads (kd = 1 and the DC curve: ~0.67 rad at 12 rad/s) at 3.6 Hz,
    # and the actor's Lipschitz loss already bounds jitter.
    "action_rate": 0.75,        # gait needs fast leg actions
    "smoothness": 0.5,
    "action_rate_thigh": 1.0,
    "smoothness_thigh": 0.9,    # keep a little jerk price on the thigh
    # Changelog 24: the knee columns split out like the thigh (hip keeps
    # action_rate / smoothness above). top_speed_math.md §11: the swing is
    # knee-limited (param6's knee on its DC curve 54-67 % of swing) and the
    # 8 m/s gait needs a 0.6 rad knee fold out and back per swing, which cuts
    # the thigh's swing inertia 0.167 -> ~0.11 kg m^2.
    "action_rate_knee": 1.0,
    "smoothness_knee": 0.9,
    # 0.75 -> 1.0 (entry 22, P3): saturated at any stance wheel over 250 N, so
    # it was a flat tax per wheel-step in contact that pushed toward SHORTER
    # stance, the opposite of what lowers the knee load.
    "ground_reaction_force_moving": 1.0,  # two wheels carry the whole load
    # Entry 22 (P3): was never relaxed; prices the same stance load entry 20
    # stopped taxing through calf_torque_reserve. The DC-motor clip remains.
    "joint_torques": 1.0,
    # Entry 13. A leg gait touches down 4 wheels several times a second; at
    # -0.35/step this was the single largest penalty above 4 m/s.
    # 0.5 -> 0.75 (entry 22, P3), with an 800 N clamp in the term.
    "soft_landing": 0.75,
    # Entry 13: the wheel halves of the two actuator-reserve terms. They price
    # running a wheel motor on its torque-speed curve, which is exactly what
    # top speed needs. The simulator's clip still enforces the curve.
    "wheel_torque_reserve": 1.0,
    "wheel_velocity_reserve": 1.0,
    # Entry 15 lifted the leg halves partly (0.75 / 0.5); entry 17 lifts them
    # fully. Measured over one stride at a 7 m/s command: the thigh delivers
    # 23.4 N.m of the 23.7 the curve allows at touchdown (7.8 rad/s), and the
    # rear knee 5.7 of 5.4 at 8.9 rad/s in late stance. Sweep speed in stance
    # IS the speed above the wheel ceiling, so these terms priced the one
    # thing that adds it. The simulator's DC-motor clip enforces the curve.
    "joint_velocity_reserve": 1.0,
    "torque_reserve": 1.0,
    # Entry 18 split these two into hip/thigh and knee halves and kept the
    # knee halves 75 % ON at speed, to push the stroke onto the thigh. Entry
    # 20 lifts the knee halves fully again (CALF_FAST_RELAX above has the
    # measurement): the thigh did not take over, the gait just got slower.
    "calf_velocity_reserve": CALF_FAST_RELAX,
    "calf_torque_reserve": CALF_FAST_RELAX,
    # Entry 15: alpha 0.08 s is silent only up to 0.2235 / 0.08 = 2.8 m/s.
    # Above it the term grows with speed (clamped from ~5.7 m/s) and is
    # skipped with fewer than 3 wheels down, which biases the gait.
    "support_polygon": 1.0,
}


def _relax_fast(term: RewardTermCfg, relax: float) -> RewardTermCfg:
    """Wrap ``term`` so it is scaled by ``1 - relax`` at fast commands."""
    return RewardTermCfg(
        func=xr.relax_at_speed,
        weight=term.weight,
        params={
            "term": term.func,
            "relax": relax,
            "fast_start": BOUND_SPEED_START,
            "fast_full": BOUND_SPEED_FULL,
            **term.params,
        },
    )


def dhav1w_rewards() -> dict[str, RewardTermCfg]:
    R = RewardTermCfg
    rewards = {
        # --- velocity tracking ---
        "track_lin_vel_x": R(
            func=xr.track_lin_vel_x_percmd_exp,
            weight=1.0,
            params={"command_name": "twist", "k": 0.4, "std_min": 0.1,
                    "std_max": 0.4},
        ),
        "track_lin_vel_x_lin": R(
            func=xr.track_lin_vel_x_lin,
            weight=0.3,
            params={"command_name": "twist", "scale": 5.0},
        ),
        "track_lin_vel_y_lin": R(
            func=xr.track_lin_vel_y_lin,
            weight=0.3,
            params={"command_name": "twist", "scale": 2.5},
        ),
        "track_lin_vel_y": R(
            func=xr.track_lin_vel_y_percmd_exp,
            weight=1.0,
            params={"command_name": "twist", "k": 0.4, "std_min": 0.1,
                    "std_max": 0.25,
                    # Entry 17: a leg gait wobbles the body sideways on every
                    # stride; judged against 0.1 m/s this kernel paid 0.77 at
                    # a 7 m/s command. Unchanged up to 3.3 m/s.
                    "fast_std_gain": CROSS_STD_FAST_GAIN,
                    "fast_start": BOUND_SPEED_START},
        ),
        "track_avg_lin_vel_xy": R(
            func=xr.track_avg_lin_vel_xy_percmd_exp,
            weight=0.5,
            params={"command_name": "twist", "k": 0.4, "std_min": 0.1,
                    "std_max": 0.27, "window_s": 1.0},
        ),
        "track_ang_vel_z": R(
            func=xr.track_ang_vel_z_percmd_exp,
            weight=1.0,
            params={"command_name": "twist", "k": 0.4, "std_min": 0.1,
                    # 0.25 -> 0.5: at 0.25 a robot ignoring a 1 rad/s yaw
                    # command was paid exp(-16) ~ 1e-7, i.e. no gradient.
                    "std_max": 0.5,
                    # Entry 17: same as the lateral kernel (paid 0.48 at a
                    # 7 m/s command against a 0.1 rad/s std).
                    "fast_std_gain": CROSS_STD_FAST_GAIN,
                    "fast_start": BOUND_SPEED_START},
        ),
        # Linear yaw kernel, like the x/y `_lin` terms: constant pull towards
        # the yaw command across the whole range, so turning is discoverable.
        "track_ang_vel_z_lin": R(
            func=xr.track_ang_vel_z_lin,
            weight=0.5,
            params={"command_name": "twist", "scale": 2.0},
        ),
        # --- body stability ---
        "lin_vel_z": R(func=xr.lin_vel_z_l2, weight=-2.0, params={}),
        "ang_vel_xy": R(func=xr.ang_vel_xy_l2, weight=-0.05, params={}),
        "flat_orientation": R(
            func=xr.orientation_command_terrain_relative,
            weight=-2.5,
            params={
                "command_name": "base_pose",
                "sensor_names": (),
                "max_slope_deg": 40.0,
                # Stage 7: up to 0.08 rad (~4.6 deg) nose-down is free at speed.
                "twist_command_name": "twist",
                "speed_pitch_allow": 0.08,
                "speed_start": POSTURE_SPEED_START,
                "speed_full": POSTURE_SPEED_FULL,
            },
        ),
        "base_height": R(
            func=xr.base_height_command,
            weight=-5.0,
            params={
                "command_name": "base_pose",
                # Terrain-relative, NOT absolute world z. With None, standing
                # still on a pedestal/pit/pyramid tile cost ~-15/s against
                # ~+3.3/s of tracking, so the blind policy learned to flip
                # itself over at zero command (dying beat standing).
                "height_sensor_name": "terrain_scan",
                # Bound the square: a 0.25 m error is already a collapsed
                # stance; past it more penalty only adds variance.
                "max_error": 0.25,
                # Stage 7: ride up to 4 cm lower at speed (nominal-height
                # commands only; standstill keeps the calibrated 0.44049 m).
                "twist_command_name": "twist",
                # Changelog 23: 0.04 -> -0.01, i.e. ride ~1 cm ABOVE nominal
                # (0.45 m) at speed. top_speed_math.md §3: a centred stance
                # needs a straighter knee (shorter knee lever) -- infeasible at
                # 0.426 m, best at ~0.446 m; measured, taller stances run
                # faster (corr +0.23 rear, +0.45 front).
                "speed_crouch_dh": _env_float("XTERRA_CROUCH_DH", -0.01),
                "speed_start": POSTURE_SPEED_START,
                "speed_full": POSTURE_SPEED_FULL,
            },
        ),
        # --- failure ---
        # Scaled by step_dt (0.02): -300 -> -6 per fall, ~2 s of good-standing
        # income on top of the lost future return, so a fall is never the
        # cheaper way out of a negative-return state.
        # Entry 17: x (1 + FALL_FAST_GAIN) at a SPEED_BOX_TOP command, i.e.
        # -6 below 3.3 m/s, -20 at 7.0, -30 at 9.5. Self-collision is a
        # termination too (env_cfg.py), so it is charged here as well.
        "termination_penalty": R(
            func=xr.termination_penalty,
            weight=-300.0,
            # Changelog 23-24 (P6): priced by min(target, 0.5 s average of
            # the speed reached); XTERRA_FALL_BY_SPEED=0 -> by command.
            params={"command_name": "twist", "fast_gain": FALL_FAST_GAIN,
                    "fast_start": BOUND_SPEED_START, "fast_full": SPEED_BOX_TOP,
                    "by_reached_speed": FALL_BY_SPEED, "reached_lead": 0.0,
                    "speed_window_s": 0.5},
        ),
        # --- effort & smoothness ---
        "joint_torques": R(
            func=xr.joint_torques_l2,
            weight=-2.0e-5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
        ),
        # Entry 22 (P4): leg action rate / jerk split into hip + knee (local
        # columns 0, 2 of each Pos_{leg} term) and thigh (column 1), same
        # weights, so they can be lifted differently at speed (FAST_RELAX).
        "action_rate": R(
            func=xr.action_rate_l2_term,
            weight=-0.08 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 0},
        ),
        "action_rate_knee": R(
            func=xr.action_rate_l2_term,
            weight=-0.08 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 2},
        ),
        "action_rate_thigh": R(
            func=xr.action_rate_l2_term,
            weight=-0.08 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 1},
        ),
        "smoothness": R(
            func=xr.smoothness_term,
            weight=-0.04 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 0},
        ),
        "smoothness_knee": R(
            func=xr.smoothness_term,
            weight=-0.04 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 2},
        ),
        "smoothness_thigh": R(
            func=xr.smoothness_term,
            weight=-0.04 * LEG_ACT_PEN_SCALE,
            params={"action_term_names": POS_ACTION_TERMS, "local_index": 1},
        ),
        "wheel_action_rate": R(
            func=xr.action_rate_l2_term,
            weight=-0.01,
            params={"action_term_names": VEL_ACTION_TERMS},
        ),
        "wheel_action_smoothness": R(
            func=xr.smoothness_term,
            weight=-0.005,
            params={"action_term_names": VEL_ACTION_TERMS},
        ),
        # --- Stage 5: actuator reserve, saturation & cost of transport ---
        # Shin et al. 2023 / Li et al. 2026: price running a motor at its
        # torque-speed boundary, so the policy keeps margin for slopes,
        # acceleration and pushes at the top of the dash.
        # Split by joint group (entry 13). The two halves sum to the old
        # all-joint term, so nothing changes below BOUND_SPEED_START; above it
        # the wheel half is lifted (FAST_RELAX).
        # Entry 18: the leg half is split again, hip/thigh vs knee, with the
        # same weight, so the sum (and everything below BOUND_SPEED_START) is
        # unchanged. Entry 20: both halves are lifted fully at fast commands
        # again (FAST_RELAX), so above BOUND_SPEED_FULL the split is inert.
        "torque_reserve": R(
            func=xr.torque_reserve,
            weight=-0.15,
            params={"u0": 0.90,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_THIGH_JOINT_NAMES)},
        ),
        "calf_torque_reserve": R(
            func=xr.torque_reserve,
            weight=-0.15,
            params={"u0": 0.90,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=CALF_JOINT_NAMES)},
        ),
        "wheel_torque_reserve": R(
            func=xr.torque_reserve,
            weight=-0.15,
            params={"u0": 0.90,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
        ),
        # 0 below 85% of each joint's own no-load speed (38.25 rad/s wheel,
        # 8.09 rad/s calf), quadratic above.
        "joint_velocity_reserve": R(
            func=xr.joint_velocity_reserve,
            weight=-0.20,
            params={"u0": 0.85, "max_excess": 2.0,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_THIGH_JOINT_NAMES)},
        ),
        "calf_velocity_reserve": R(
            func=xr.joint_velocity_reserve,
            weight=-abs(KNEE_GUARD) if KNEE_GUARD > 0 else -0.20,
            params={"u0": 0.85, "max_excess": 2.0,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=CALF_JOINT_NAMES)},
        ),
        "wheel_velocity_reserve": R(
            func=xr.joint_velocity_reserve,
            weight=-0.20,
            params={"u0": 0.85, "max_excess": 2.0,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
        ),
        # Deadzone on the raw wheel action, 1.0 past the clip (9.0). Not AT
        # the clip (entry 15): the wheel is a velocity servo with gain 0.5, so
        # its torque reaches the curve limit at 38.35 rad/s only for a >= 8.5.
        # The mean has to sit next to the clip while exploration noise (std
        # ~1) straddles it, and a knee at 9.0 pushed the mean back down.
        "wheel_action_saturation": R(
            func=xr.action_saturation_l2_term,
            weight=-0.05,
            params={
                "action_term_names": VEL_ACTION_TERMS,
                "threshold": WHEEL_ACTION_SATURATION + 1.0,
                "max_excess": 10.0,
            },
        ),
        # Changelog 23 (research note P7): mechanical cost of transport over
        # all 16 joints replaces the per-second ``mechanical_power`` (-1e-4 x
        # P+). Measured on param6 (evaluator, flat): P+ ~ 110 W per m/s, so
        # the per-second form was a pure speed tax (0.011/s per m/s) while
        # CoT is ~flat (0.42 at 3 m/s, 0.49 at 6.2). -0.14 matches the old
        # cost at param6's 6.2 m/s (-0.069/s); at 3 m/s it is -0.059 (was
        # -0.028). Speed-neutral for a given efficiency; it prices wasted
        # work (swing folds, fighting joints) per metre instead.
        "cost_of_transport": R(
            func=xr.cost_of_transport,
            weight=-0.14,
            params={"v_min": 0.5, "max_cot": 3.0,
                    "asset_cfg": SceneEntityCfg("robot")},
        ),
        # Look-ahead COM leaving the loaded-wheel polygon (10 kg payload +
        # 250 N shove). alpha 0.08 s keeps it silent in steady fast rolling.
        "support_polygon": R(
            func=xr.com_outside_support_polygon,
            weight=-2.0,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                "alpha": 0.08,
                "safety_margin": 0.02,
                "max_distance": 0.25,
            },
        ),
        # --- wheel contact ---
        "wheel_air_dwell": R(
            func=xr.wheel_air_dwell,
            weight=-1.0,
            params={
                "sensor_name": "wheels_ground_contact",
                "grace": 0.01,
                "ramp": 0.04,
                "command_name": "twist",
                "relax_max": 0.5,
                "vy_ref": 0.7,
                "wz_ref": 2.0,
                # Stage 8: let the wheels swing above the wheel ceiling.
                # Changelog 23 set 0.7 (less air time); changelog 24 puts it
                # back to 0.85. With the swing included (top_speed_math.md
                # §11) duty 0.20 is 0.5-0.6 m/s SLOWER than 0.15 at every
                # stride rate: the swing needs the time, and duty 0.12 is
                # infeasible in stance (knee > 80 N.m). Keep duty ~0.15.
                "fast_relax": 0.85,
                "fast_start": BOUND_SPEED_START,
                "fast_full": BOUND_SPEED_FULL,
            },
        ),
        "wheel_contact_cycles": R(
            func=xr.wheel_touchdown_rate,
            weight=-0.005,
            params={"sensor_name": "wheels_ground_contact",
                    "command_name": "twist",
                    "fast_relax": 0.85,
                    "fast_start": BOUND_SPEED_START,
                    "fast_full": BOUND_SPEED_FULL},
        ),
        # --- self-collision margin ---
        # Changelog 23 (research_notes/top_speed_math.md §2-3): centre each
        # LOADED wheel's stance under its hip at fast commands. param6's rear
        # stance sits 4-16 cm behind the hip, where thigh sweep lifts the axle
        # (7-10 cm per rad) and the loaded knee must extend to cancel it: the
        # knee rides its DC curve and caps the rear thigh at 26-34 % of
        # no-load. Over 461 measured rear stances, +5 cm forward = +0.46 m/s of
        # leg speed (corr 0.59; thigh rate corr 0.69). The model's optimum
        # centres the window on the hip (thigh then DC-limited at ~17 rad/s).
        # Deadband 0.06 = half of a 0.12 m stroke: a centred stroke is free.
        # On param6 in the training env it costs -0.49 / -0.55 per s at 5 / 9
        # m/s commands (reward_budget.py), against ~+1.2/s of speed income per
        # 5 cm forward: a nudge, not the main signal.
        "stance_axle_placement": R(
            func=xr.stance_axle_placement,
            weight=-1.0,
            params={"sensor_name": "wheels_ground_contact",
                    "command_name": "twist",
                    "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                    "target": STANCE_X_TARGET,
                    "target_start": STANCE_X_START,
                    "ramp_steps": PLACE_RAMP_STEPS,
                    "deadband": 0.06, "scale": 0.05, "max_excess": 2.0,
                    "fast_start": BOUND_SPEED_START,
                    "fast_full": BOUND_SPEED_FULL,
                    "min_progress": 0.9,
                    "min_speed": BOUND_MIN_SPEED},
        ),
        # Wheels of the same side folding into each other (fore-aft) or the
        # hips crossing them inward (lateral). Physical self-collision is on
        # too (dhav1w_constants.FULL_COLLISION); this is the early warning.
        "leg_clearance": R(
            func=xr.leg_clearance,
            weight=-50.0,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                    "min_fore_aft": 0.24, "min_lateral": 0.16},
        ),
        # Positive twin of leg_clearance's lateral half: full pay while the
        # two FRONT wheels are >= 0.25 m apart sideways, linear to 0 where
        # they would touch (tread width 0.054 m). The ranked table needs zero
        # self-collision.
        "leg_safe_distance": R(
            func=xr.leg_safe_distance,
            weight=0.2,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                    "contact_dist": 0.054, "safe_dist": 0.25},
        ),
        # --- leg gait above the wheel ceiling ---
        # Exactly 0 below BOUND_SPEED_START, so rolling is unchanged.
        # Entry 17: replaces bound_pair_sync (-0.1) and bound_phase (+0.5).
        # The policy trots above the wheel ceiling and never bounded:
        # bound_phase paid 0.001/step and bound_pair_sync was a -0.09/s tax.
        "diagonal_gait": R(
            func=xr.diagonal_gait,
            weight=DIAG_GAIT_WEIGHT,
            params={"sensor_name": "wheels_ground_contact",
                    "command_name": "twist",
                    "fast_start": BOUND_SPEED_START,
                    "fast_full": BOUND_SPEED_FULL,
                    "min_progress": 0.9,
                    "min_speed": BOUND_MIN_SPEED},
        ),
        # Entry 18: a sustained yaw rate on a straight command. The per-step
        # yaw kernel is widened at speed (CROSS_STD_FAST_GAIN) so the trot's
        # wobble is not taxed, which left a steady -2.2 deg/s drift free
        # (16 deg / 6.5 m off the line in 8 s at a 9 m/s command). A 1 s
        # average passes a bias and drops the 3.6 Hz wobble. -0.5 at
        # 2.9 deg/s, -2.0 at the 5.7 deg/s clamp. Entry 22 (P2): -0.5 -> -1.5;
        # at -0.5 the measured 2 deg/s drift cost only -0.24/s.
        # Changelog 23: -1.5 -> -0.75. param9 (-1.5) cut the drift cost from
        # -0.76 to -0.14/s but evened out the rear calf push (on-curve 91/98 %
        # -> 27/26 %) and lost 0.13 m/s on flat; the leaderboard ranks speed,
        # not straightness.
        "heading_drift": R(
            func=xr.heading_drift,
            weight=-0.75,
            params={"command_name": "twist", "window_s": 1.0, "scale": 0.05,
                    "max_excess": 2.0, "straight_wz": 0.1,
                    "min_speed_cmd": 0.5},
        ),
        # Stage 9: pays the speed gained above the rolling ceiling, 0.5 per
        # m/s at any command (norm 2.0, entry 15; the old fraction-of-gap form
        # paid 1/gap per m/s, fading as the command rose). 0 at or below
        # ROLL_CEILING, so it only rewards speed the wheels cannot produce
        # alone.
        "speed_surplus": R(
            func=xr.forward_speed_surplus,
            weight=1.0,
            params={"command_name": "twist", "v_floor": ROLL_CEILING,
                    "norm": 2.0},
        ),
        # Progressive speed pay: ((v - 3.1) / 2)^2, counted up to the command.
        # 0.25 at 5.1 m/s, 1.0 at 7.1, 2.25 at 9.1 -- each extra m/s is worth
        # more than the last, so the top of the box is the best-paid place.
        "speed_bonus": R(
            func=xr.forward_speed_bonus,
            # cl 49: XTERRA_SPEED_BONUS_WEIGHT (pipeline_speed: 0.65)
            weight=_env_float("XTERRA_SPEED_BONUS_WEIGHT", 0.45),
            params={"command_name": "twist", "v_floor": ROLL_CEILING,
                    "v_ref": 2.0, "power": 2.0},
        ),
        # --- straight-line goal point (pure-forward commands only) ---
        # A goal point 3 m ahead on the line frozen when the forward command
        # began; pays pointing at it while making progress. Simulator state
        # only -- nothing here is observed by the policy.
        # Entry 22 (P2): lookahead max(3 m, 0.6 s x c_x) so a yaw bias gives
        # the same bearing error at any speed, a heavy-tailed (Cauchy) kernel
        # so the pull survives a large bearing error, re-anchor 0.6 -> 0.8.
        "straight_line_goal": R(
            func=xr.straight_line_goal,
            weight=0.75,
            params={"command_name": "twist", "lookahead": 3.0, "sigma": 0.12,
                    "reanchor_angle": 0.8, "min_speed": 0.5,
                    "lookahead_time": 0.6, "kernel": "cauchy"},
        ),
        # --- the 2-3 m/s seam (rolling -> legs) ---
        # Steady state: linear price on running slow between the posture ramp
        # (2.0) and where speed_surplus takes over (ROLL_CEILING).
        "speed_shortfall": R(
            func=xr.speed_shortfall,
            weight=-3.0,
            params={"command_name": "twist",
                    "band_start": 1.5, "band_full": POSTURE_SPEED_START,
                    "band_fade_from": ROLL_CEILING,
                    "band_fade_to": ROLL_CEILING + 0.3,
                    "tolerance": 0.03},
        ),
        # Transient: pays the speed error closed after the stick moves.
        "speed_error_closure": R(
            func=xr.speed_error_closure,
            weight=3.0,
            params={"command_name": "twist", "deadband": 0.15, "a_ref": 3.0},
        ),
        # Entry 13: body speed = wheel rim speed + leg sweep. Pays the rim
        # speed the policy was giving away at fast commands (1.6-2.3 m/s in
        # contact against a 3.1 m/s rolling ceiling).
        "wheel_spin_assist": R(
            func=xr.wheel_spin_assist,
            weight=0.90,
            params={"command_name": "twist",
                    "wheel_radius": DHAV1W_WHEEL_RADIUS,
                    "v_ref": WHEEL_RIM_CEILING,
                    "slip_allow": 0.3,
                    "fast_start": BOUND_SPEED_START,
                    "fast_full": BOUND_SPEED_FULL,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
        ),
        "soft_landing": R(
            func=xr.soft_landing,
            weight=-2.0e-3,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.12,
                # Entry 22 (P3): bound a single hard touchdown.
                "max_force": 800.0,
            },
        ),
        # --- posture & standstill ---
        "joint_deviation_hip": R(
            func=xr.joint_deviation_l1,
            weight=-0.10,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",))},
        ),
        "joint_pos_penalty": R(
            func=xr.joint_pos_penalty,
            weight=-0.50,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
                "stand_still_scale": 3.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        "stand_still": R(
            func=xr.stand_still,
            weight=-0.5,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "velocity_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            },
        ),
        "no_command_motion": R(
            func=xr.no_command_base_velocity,
            weight=-5e-3,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "wheel_asset_cfg": SceneEntityCfg(
                    "robot", joint_names=WHEEL_JOINT_NAMES
                ),
            },
        ),
        # --- world-frame progress ---
        # `directional_progress` pays min(progress, max_progress_rate); keep the
        # cap at or above the forward speed ceiling or the top of the command
        # box goes unpaid.
        "directional_progress": R(
            func=xr.directional_progress,
            weight=1.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                # Starting value; the speed curriculum keeps it at max(1, cap).
                "max_progress_rate": 1.0,
            },
        ),
        "off_direction": R(
            func=xr.off_direction_penalty,
            weight=-0.5,
            params={
                "command_name": "twist",
                "lateral_scale": 0.5,
                "dead_zone": 0.1,
                "max_rate": 1.5,
                "command_threshold": 0.1,
            },
        ),
        "ground_reaction_force_moving": R(
            func=xr.ground_reaction_force_when_moving,
            weight=-2e-5,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.1,
                "reference_force": 100.0,
                "max_excess": 150.0,
            },
        ),
    }
    # Changelog 24: hard-stop margin on the leg joints (Tao et al. 2026 Table
    # I prices joint limits at -10). param6's rear knees pass the -0.86 rad
    # straight-knee stop by up to 74 mrad in 12-14 % of the run.
    rewards["joint_pos_limit"] = R(
        func=xr.joint_pos_limit_margin,
        weight=-10.0,
        params={"margin": 0.05,
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    stance_target = STANCE_TARGET if STANCE_TARGET > 0.0 else (
        0.44049 + TALL_DH if TALL_DH > 0.0 else None)
    if stance_target is not None:
        rewards["stance_height"] = R(
            func=xr.stance_height_deficit,
            weight=TALL_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "target_height": stance_target,
                    "height_sensor_name": "terrain_scan", "max_error": 0.10,
                    "fast_start": BOUND_SPEED_START, "fast_full": BOUND_SPEED_FULL},
        )
        # The Stage 7 crouch may lower base_height's speed target only down
        # to the floor, never below it (the two would pull apart). With the
        # default floor 0.4455 m (> nominal 0.4405) that is 0 as before.
        crouch = float(rewards["base_height"].params["speed_crouch_dh"])
        rewards["base_height"].params["speed_crouch_dh"] = min(
            max(crouch, 0.0), max(0.0, 0.44049 - stance_target))
    # Changelog 25: longer stances and no thigh braking while loaded.
    if STANCE_DWELL_WEIGHT != 0.0:
        rewards["stance_dwell"] = R(
            func=xr.stance_dwell,
            weight=STANCE_DWELL_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "t_min": 0.04, "t_max": 0.08,
                    "fast_start": BOUND_SPEED_START, "fast_full": BOUND_SPEED_FULL},
        )
    if THIGH_BRAKE_WEIGHT != 0.0:
        rewards["thigh_stance_braking"] = R(
            func=xr.thigh_stance_braking,
            weight=THIGH_BRAKE_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "load_threshold": 50.0, "p_ref": 100.0, "sweep_sign": 1.0,
                    "fast_start": BOUND_SPEED_START, "fast_full": BOUND_SPEED_FULL,
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=tuple(f"{leg}_thigh_joint" for leg in LEG_ORDER),
                        preserve_order=True)},
        )
    if GAIT_CLOCK and GAIT_SCHEDULE_WEIGHT != 0.0:
        rewards["gait_schedule"] = R(
            func=xr.gait_schedule,
            weight=GAIT_SCHEDULE_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "freq": GAIT_FREQ, "offsets": GAIT_OFFSETS, "duty": GAIT_DUTY,
                    "kappa": 0.03, "load_threshold": 30.0,
                    "fast_start": BOUND_SPEED_START, "fast_full": BOUND_SPEED_FULL,
                    "min_progress": 0.9, "min_speed": BOUND_MIN_SPEED},
        )
    if PAIR_WEIGHT != 0.0:
        rewards["pair_stance_sync"] = R(
            func=xr.pair_stance_sync,
            weight=PAIR_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "pairs": PAIR_INDEX, "tau": 0.25, "v_roll": V_ROLL,
                    "load_threshold": 30.0},
        )
    if SUPPORT_WEIGHT != 0.0:
        rewards["wheel_support"] = R(
            func=xr.wheel_support,
            weight=SUPPORT_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "support_ref": SUPPORT_REF, "tau": 0.25, "v_roll": V_ROLL,
                    "load_threshold": 30.0},
        )
    if REF_WEIGHT != 0.0:
        rewards["gait_reference"] = R(
            func=xr.gait_reference,
            weight=REF_WEIGHT,
            params={"command_name": "twist", "ref_path": REF_FILE, "sigma": REF_SIGMA,
                    "freq": GAIT_FREQ,
                    "fast_start": BOUND_SPEED_START, "fast_full": BOUND_SPEED_FULL,
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=tuple(f"{leg}_{j}_joint" for leg in LEG_ORDER
                                          for j in ("thigh", "calf")),
                        preserve_order=True)},
        )
    if CEILING_WEIGHT != 0.0:
        rewards["motor_ceiling"] = R(
            func=xr.motor_ceiling_band,
            weight=-abs(CEILING_WEIGHT),
            params={"command_name": "twist", "band_lo": CEILING_LO, "band_hi": CEILING_HI,
                    "u_hit": 0.90, "tau_s": 1.0, "fast_start": 5.0, "fast_full": 7.0,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=CEILING_JOINTS,
                                                preserve_order=True)},
        )
    if CEILING_THIGH_WEIGHT != 0.0:
        rewards["motor_ceiling_thigh"] = R(
            func=xr.motor_ceiling_band,
            weight=-abs(CEILING_THIGH_WEIGHT),
            params={"command_name": "twist", "band_lo": CEILING_THIGH_LO,
                    "band_hi": CEILING_THIGH_HI, "u_hit": 0.90, "tau_s": 1.0,
                    "fast_start": 5.0, "fast_full": 7.0, "key": "_thigh",
                    "cap_start": CEILING_THIGH_CAP_START, "cap_full": CEILING_THIGH_CAP_FULL,
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=tuple(f"{leg}_thigh_joint" for leg in LEG_ORDER),
                        preserve_order=True)},
        )
    if GALLOP_WEIGHT != 0.0:
        rewards["gallop_lag"] = R(
            func=xr.gallop_lag,
            weight=abs(GALLOP_WEIGHT),
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "pairs": ((0, 1), (2, 3)), "lag_lo": GALLOP_LAG_LO, "lag_hi": GALLOP_LAG_HI,
                    "lag_fade": GALLOP_LAG_FADE, "pattern": GALLOP_PATTERN,
                    "off_pattern_scale": GALLOP_OFF_SCALE,
                    "load_threshold": 30.0, "fast_start": GALLOP_FAST_START,
                    "fast_full": GALLOP_FAST_FULL,
                    # cl 42: real footfalls only, and only above rolling speed
                    "min_air": 0.040, "v_roll": V_ROLL},
        )
    if GTRACK_WEIGHT != 0.0:   # cl 44
        rewards["gallop_lag_track"] = R(
            func=xr.gallop_lag_track,
            weight=abs(GTRACK_WEIGHT),
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "pairs": ((0, 1), (2, 3)), "lag_start": GTRACK_LAG_START,
                    "lag_goal": GTRACK_LAG_GOAL, "lag_step": GTRACK_LAG_STEP,
                    "sigma": GTRACK_SIGMA, "promote_score": GTRACK_PROMOTE,
                    "check_every": GTRACK_CHECK, "max_rel_err": 0.40, "max_fall": 0.12,
                    "pattern": GTRACK_PATTERN, "off_pattern_scale": GTRACK_OFF_SCALE,
                    "lead_min": 0.3, "load_threshold": 30.0,
                    "fast_start": GALLOP_FAST_START, "fast_full": GALLOP_FAST_FULL,
                    "min_air": 0.040, "v_roll": V_ROLL},
        )
    if MANISH_TERMS:   # cl 48: teammate's registration, verbatim (his cl 38)
        if NOSE_WEIGHT != 0.0:
            rewards["nose_down_limit"] = R(
                func=xr.nose_down_limit,
                # weight -1: the strength is `gain`, the speed cap is inside the term.
                weight=-1.0,
                params={"command_name": "base_pose", "sensor_names": ("terrain_scan",),
                        "allow": 0.10, "scale": 0.10, "max_excess": 3.0,
                        "gain": abs(NOSE_WEIGHT), "speed_share": 0.5,
                        "speed_floor": 0.5},
            )
        if SPACING_WEIGHT != 0.0:
            rewards["lateral_wheel_spacing"] = R(
                func=xr.lateral_wheel_spacing,
                weight=-abs(SPACING_WEIGHT),
                params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                        "command_name": "twist", "min_gap": 0.30, "scale": 0.10,
                        "max_excess": 2.0, "vy_gain": 1.0, "vy_ref": 1.5},
            )
        if CROSS_XY_WEIGHT != 0.0:
            rewards["cross_axis_velocity"] = R(
                func=xr.cross_axis_velocity_penalty,
                weight=-abs(CROSS_XY_WEIGHT),
                params={"command_name": "twist", "dead_zone": 0.05,
                        "dead_zone_gain": 0.10, "max_excess": 1.0,
                        "command_threshold": 0.1, "back_scale": 0.25},
            )
        if CROSS_YAW_WEIGHT != 0.0:
            rewards["cross_axis_yaw"] = R(
                func=xr.cross_axis_yaw_penalty,
                weight=-abs(CROSS_YAW_WEIGHT),
                params={"command_name": "twist", "dead_zone": 0.10,
                        "free_cmd": 0.30, "max_excess": 1.0,
                        "command_threshold": 0.1},
            )
    if START_NOSE_WEIGHT != 0.0:   # cl 48
        rewards["start_nose_dive"] = R(
            func=xr.start_nose_dive, weight=-abs(START_NOSE_WEIGHT),
            params={"twist_command_name": "twist", "pose_command_name": "base_pose",
                    "sensor_names": ("terrain_scan",), "allow": START_NOSE_ALLOW, "scale": 0.05,
                    "max_excess": 4.0, "rate_gain": 0.5, "gap_start": 0.5, "gap_full": 2.0,
                    "age_on": max(START_NOSE_SECS - 0.5, 0.0), "age_off": START_NOSE_SECS},
        )
    if TURN_POSTURE_WEIGHT != 0.0:   # cl 47
        rewards["turn_posture"] = R(
            func=xr.turn_posture,
            weight=-abs(TURN_POSTURE_WEIGHT),
            params={"command_name": "twist", "pose_command_name": "base_pose",
                    "a_start": 0.5, "a_full": 1.5, "roll_deadband": 0.07,
                    "roll_rate_gain": 0.1, "hip_deadband": 0.15, "max_penalty": 10.0,
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=tuple(f"{leg}_hip_joint" for leg in LEG_ORDER),
                        preserve_order=True)},
        )
    if TURN_TRACK_WEIGHT != 0.0:   # cl 47
        rewards["turn_yaw_tracking"] = R(
            func=xr.turn_yaw_tracking,
            weight=abs(TURN_TRACK_WEIGHT),
            params={"command_name": "twist", "a_start": 0.5, "a_full": 1.5,
                    "rel_sigma": 0.3, "abs_sigma": 0.05},
        )
    if WOBBLE_WEIGHT != 0.0:
        rewards["hip_wobble"] = R(
            func=xr.hip_wobble,
            weight=-abs(WOBBLE_WEIGHT),
            params={"command_name": "twist", "yaw_gain": 4.0,
                    "fast_start": 5.0, "fast_full": 7.0,
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=tuple(f"{leg}_hip_joint" for leg in LEG_ORDER),
                        preserve_order=True)},
        )
    rewards["leg_safe_distance"].weight = SAFE_WEIGHT
    # The clock's schedule supersedes the trot-only diagonal_gait term.
    if DIAG_GAIT_WEIGHT == 0.0 or (GAIT_CLOCK and GAIT_SCHEDULE_WEIGHT != 0.0):
        rewards.pop("diagonal_gait")
    relax_table = dict(FAST_RELAX)
    if KNEE_GUARD > 0:   # cl 55: knee guard stays on at speed
        relax_table.pop("calf_velocity_reserve", None)
    if TILT_RELAX >= 0.0:   # cl 41 option b
        relax_table["flat_orientation"] = TILT_RELAX
        relax_table["ang_vel_xy"] = TILT_RELAX
    for name, relax in relax_table.items():
        rewards[name] = _relax_fast(rewards[name], relax)
    if LEAN:
        rewards = {k: v for k, v in rewards.items() if k in LEAN_TERMS}
    if BRAKE_WEIGHT != 0.0:   # cl 51: smooth braking
        rewards["brake_quality"] = R(
            func=xr.brake_quality, weight=-abs(BRAKE_WEIGHT),
            params={"twist_command_name": "twist", "pose_command_name": "base_pose",
                    "sensor_names": ("terrain_scan",), "allow": 0.05, "scale": 0.05,
                    "max_excess": 4.0, "rate_gain": 0.5, "a_max": BRAKE_A_MAX, "a_scale": 2.0,
                    "a_gain": 1.0, "a_tau": 0.1, "gap_start": 0.5, "gap_full": 1.5},
        )
    if G60_SCHED_WEIGHT != 0.0 or G60_LAG_WEIGHT != 0.0:   # cl 52
        if not GAIT_CLOCK:
            raise ValueError("XTERRA_G60_* needs XTERRA_GAIT_CLOCK=1 (the schedule follows the clock)")
        g60_start = G60_START if G60_START > 0.0 else 0.5 / GAIT_FREQ
        if G60_SCHED_WEIGHT != 0.0:
            rewards["gallop_clock_schedule"] = R(
                func=xr.gallop_clock_schedule, weight=abs(G60_SCHED_WEIGHT),
                params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                        "freq": GAIT_FREQ, "lag_start": g60_start, "lead": G60_LEAD,
                        "duty": G60_DUTY, "kappa": 0.03, "load_threshold": 30.0,
                        "fast_start": G60_FAST_START, "fast_full": G60_FAST_FULL,
                        "min_progress": 0.8, "min_speed": 4.0},
            )
        if G60_LAG_WEIGHT != 0.0:
            rewards["gallop_lag_guard"] = R(
                func=xr.gallop_lag_guard, weight=-abs(G60_LAG_WEIGHT),
                params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                        "lag_start": g60_start, "lag_goal": G60_GOAL, "lag_step": G60_STEP,
                        "tol": G60_TOL, "lag_min": 0.015, "scale": 0.020, "max_excess": 2.0,
                        "sigma": 0.020, "promote_score": G60_PROMOTE, "check_every": 1200,
                        "cap_min": G60_CAP_MIN, "max_rel_err": 0.40, "max_fall": 0.12,
                        "pairs": ((0, 1), (2, 3)), "load_threshold": 30.0,
                        "fast_start": G60_FAST_START, "fast_full": G60_FAST_FULL,
                        "min_air": 0.040, "v_roll": V_ROLL, "stride_ref": 1.0 / GAIT_FREQ},
            )
    if FRONT_TOUCHDOWN_BRAKE > 0.0:
        rewards["front_touchdown_braking"] = R(
            func=xr.front_touchdown_braking, weight=-FRONT_TOUCHDOWN_BRAKE,
            params={"sensor_name": "wheels_ground_contact"},
        )
    if LAUNCH_REAR_HEIGHT > 0.0:
        rewards["launch_rear_height"] = R(
            func=xr.launch_rear_height, weight=-LAUNCH_REAR_HEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("RL_hip_link", "RR_hip_link"))},
        )
    if THIGH_KNEE_PROPULSION > 0.0:
        rewards["thigh_knee_propulsion"] = R(
            func=xr.thigh_knee_propulsion,
            weight=THIGH_KNEE_PROPULSION,
            params={"asset_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_{joint}_joint" for leg in LEG_ORDER
                                           for joint in ("thigh", "calf")),
                preserve_order=True)},
        )
    if STANCE_CEIL_WEIGHT != 0.0:   # cl 58
        sprint_use = os.environ.get("XTERRA_SPRINT_STAGE") == "speed"
        rewards["motor_ceiling_stance"] = R(
            func=xr.motor_ceiling_stance,
            weight=abs(STANCE_CEIL_WEIGHT) if sprint_use else -abs(STANCE_CEIL_WEIGHT),
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "band_lo": STANCE_CEIL_LO, "band_hi": STANCE_CEIL_HI, "u_hit": 0.90,
                    "tau_s": 0.20 if sprint_use else 1.0,
                    "fast_start": 5.0, "fast_full": 7.0, "load_threshold": 30.0,
                    "sprint_use": sprint_use,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=STANCE_CEIL_JOINTS,
                                                preserve_order=True)},
        )
    if os.environ.get("XTERRA_SPRINT_STAGE") == "param6":
        for joint, low, high in (("thigh", 0.60, 1.0), ("calf", 0.70, 0.90)):
            rewards[f"sprint_stance_{joint}"] = R(
                func=xr.motor_ceiling_stance,
                weight=0.5,
                params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                        "band_lo": low, "band_hi": high, "u_hit": 0.90,
                        "tau_s": 0.20, "fast_start": 5.0, "fast_full": 7.0,
                        "sprint_use": True, "key": joint, "terrain_columns": (0, 1),
                        "require_traction": False,
                        "asset_cfg": SceneEntityCfg(
                            "robot", joint_names=tuple(f"{leg}_{joint}_joint" for leg in LEG_ORDER),
                            preserve_order=True)},
            )
    if YAW_SMOOTH_WEIGHT != 0.0:   # cl 52
        rewards["yaw_smooth"] = R(
            func=xr.yaw_smooth, weight=-abs(YAW_SMOOTH_WEIGHT),
            params={"command_name": "twist", "a_free": 2.0, "scale": 2.0, "max_excess": 3.0,
                    "tau": 0.1, "fast_start": 3.0, "fast_full": 5.0},
        )
    return rewards
