#!/usr/bin/env bash
# Changelog 65: param7 training, Kp 40 / Kd 1 on the organisers' motor
# (measured quadratic curve, mirrored braking), command-rate limited
# observations, joint-space / posture limits and the speed-drop penalty.
#
#   VARIANT=A bash scripts/train_param7.sh            # one variant, this GPU
#   VARIANT=C bash scripts/train_param7.sh --check-config
#
# Variants (one per GPU slice, see scripts/launch_param7_fleet.sh):
#   A  warm start param6, seed 1, 4000 iterations       (safe candidate)
#   B  warm start param6, seed 2, speed bonus 0.85      (speed-leaning)
#   C  from scratch, seed 1, 10000 iterations           (gait free on the real motor)
#   D  warm start param6, seed 3, 4000 iterations, speed helpers below + bonus 0.85
#   E  as C with seed 2 (gait discovery is seed-dependent)
#   G  warm start 8_speed/model_3000 (8+ m/s gallop at 100/2) moved to 40/1 flipq
#      (the 8+ attempt from a policy that already runs)
#
# Gait helpers for C and D (no gait is imposed; every fast policy so far found
# its own flying trot, the gait-clock templates stalled at 6.0-6.5 m/s):
#   * exploration: std 1.0 on every joint until iteration 500, then linearly to
#     hip 0.20 / thigh 0.40 / knee 0.40 / wheel 0.15 (mean 0.2875 < 0.3) by 3000;
#   * probe lane: 10 % of moving envs commanded up to min(1.2 cap, cap + 0.5),
#     a pull past the current speed cap that never certifies it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# cl 65h: every Python started from here imports this bundle's xterra_loco
# (the cluster venv does not have it installed; the probes failed without this).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${PY:-}" && -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
export PY="${PY:-python}" FOREGROUND="${FOREGROUND:-1}"
VARIANT="${VARIANT:-A}"

case "$VARIANT" in
  A) warm=1; seed=1; iters=4000;  bonus=0.65; std="0.25";                probe=0.0 ;;
  B) warm=1; seed=2; iters=4000;  bonus=0.85; std="0.25";                probe=0.0 ;;
  C) warm=0; seed=1; iters=10000; bonus=0.65; std="0.20 0.40 0.40 0.15"; probe=0.10 ;;
  E) warm=0; seed=2; iters=10000; bonus=0.65; std="0.20 0.40 0.40 0.15"; probe=0.10 ;;   # C, second seed
  S) warm=0; seed=3; iters=10000; bonus=0.65; std="0.20 0.40 0.40 0.15"; probe=0.10
     # from scratch, wheels kept on the ground below 3.3 m/s from iteration 0
     export XTERRA_POSITIVE_REWARD_EXCLUDE="${XTERRA_POSITIVE_REWARD_EXCLUDE:-termination_penalty speed_error_closure long_slope_progress stance_dwell wheel_air_dwell wheel_contact_cycles}" ;;
  G) warm=1; seed=1; iters=4000;  bonus=0.85; std="0.25";                probe=0.0
     WARM_CKPT="${WARM_CKPT:-8_speed/model_3000.pt}" ;;   # the 8+ m/s gallop (100/2, flat braking) -> 40/1 flipq
  D) warm=1; seed=3; iters=4000;  bonus=0.85; std="0.20 0.40 0.40 0.15"; probe=0.10 ;;
  *) printf 'VARIANT must be A, B, C, D, E, G or S (got %s)\n' "$VARIANT" >&2; exit 2 ;;
esac
seed="${SEED:-$seed}"   # extra seeds of a variant: SEED=3 VARIANTS=C bash submit_param7.sh

export NUM_ENVS="${NUM_ENVS:-4096}" MAX_ITER="${MAX_ITER:-$iters}"
export RUN_NAME="${RUN_NAME:-param7_${VARIANT}_$(date +%Y%m%d_%H%M%S)}"

# ---- robot and motor: exactly the organisers' evaluation ----
export XTERRA_SPRINT_STAGE=param7 XTERRA_HISTORY=20 XTERRA_GAIT_CLOCK=0
export XTERRA_MOTOR=dyno XTERRA_LEG_BRAKE=flipq
# Kp/Kd stay 40/1 for every submitted model; only the G bridge stages
# (scripts/train_g_curriculum.py) pass other gains / a partial braking curve.
export XTERRA_KP="${XTERRA_KP:-40}" XTERRA_KD="${XTERRA_KD:-1}"
if [[ "$XTERRA_KP $XTERRA_KD ${XTERRA_BRAKE_MIX:-1}" != "40 1 1" && "${G_BRIDGE_STAGE:-0}" != 1 ]]; then
  printf 'Kp/Kd must be 40/1 and the braking curve full (got %s/%s, brake mix %s);\n' \
    "$XTERRA_KP" "$XTERRA_KD" "${XTERRA_BRAKE_MIX:-1}" >&2
  printf 'anything else only inside the G curriculum (scripts/train_g_curriculum.py)\n' >&2
  exit 2
fi
export XTERRA_PD_DR=0 XTERRA_PD_RESCALE=1
export XTERRA_DIAG_LEG_TORQUE=1 XTERRA_DIAG_KNEE_SPEED=1 XTERRA_DIAG_WHEEL_SPEED=1
# ---- exploration: fixed action std, mean of the 16 < 0.3, no entropy bonus ----
#      one value = every dimension; four = hip thigh calf wheel (rl_cfg.py)
export XTERRA_FIXED_ACTION_STD="${XTERRA_FIXED_ACTION_STD:-$std}" XTERRA_STD_SCALE=1 XTERRA_ENTROPY=0
export XTERRA_PROBE_ENVS="${XTERRA_PROBE_ENVS:-$probe}"
# From scratch the std starts at 1.0 (as every scratch run that learned did) and
# reaches the targets above linearly over iterations 500-3000 (rl_cfg.py). At a
# fixed 0.15 wheel std from iteration 0, run C (job 17481) stood still for
# 1000 iterations: 0.06 m/s of rolling noise never discovered the wheels.
# ---- ground and lanes ----
export XTERRA_PLANE_GROUND=1 XTERRA_FOOTBALL=1 XTERRA_LEAN=0
export XTERRA_ATCAP_ENVS="${XTERRA_ATCAP_ENVS:-0.35}" XTERRA_ACS_REL=0.2 XTERRA_TURN_ENVS=0.10   # G skills phase: 0.10
export XTERRA_LATERAL_ENVS="${XTERRA_LATERAL_ENVS:-0.15}"
# cl 65c: train on step commands (a slew this large passes any step in one 20 ms
# tick, and keeps cmd_settled_s for speed_drop). Training under the 3.5/3.0/4.0
# slew taught local D to roll forward at every episode start (reverse -1 -> 0).
# The 3.5/3.0/4.0 limiter stays in final.pt: export / gate with --cmd-rate.
export XTERRA_CMD_RATE="${XTERRA_CMD_RATE:-1000 1000 1000}"
export XTERRA_BRAKE_ENVS=0.2 XTERRA_BRAKE_WEIGHT=1.0
# ---- rewards ----
export XTERRA_SPEED_BONUS_WEIGHT="${XTERRA_SPEED_BONUS_WEIGHT:-$bonus}"
export XTERRA_DIAG_GAIT=0 XTERRA_CEILING_WEIGHT=0 XTERRA_STANCE_CEIL_WEIGHT=0
export XTERRA_THIGH_KNEE_PROPULSION=0 XTERRA_KNEE_GUARD=0.35 XTERRA_SELFCOL_TERM=1
export XTERRA_MANISH_TERMS=0
export XTERRA_START_NOSE_WEIGHT="${XTERRA_START_NOSE_WEIGHT:-2.5}" XTERRA_START_NOSE_ALLOW=0.035 XTERRA_START_NOSE_SECS=3.5
export XTERRA_FRONT_TOUCHDOWN_BRAKE=0.6 XTERRA_LAUNCH_REAR_HEIGHT=0.6
export XTERRA_PLACE_RAMP_ITERS=1000 XTERRA_TILT_RELAX=0.70
export XTERRA_BARRIER_WEIGHT="${XTERRA_BARRIER_WEIGHT:-2.0}"
export XTERRA_POSTURE_WEIGHT="${XTERRA_POSTURE_WEIGHT:-1.0}"
export XTERRA_SPEED_DROP_WEIGHT="${XTERRA_SPEED_DROP_WEIGHT:-1.0}"

checkpoint="${WARM_CKPT:-param6/model_11099.pt}"
args=(--seed "$seed")
if [[ "$warm" == 1 ]]; then
  [[ -f "$checkpoint" ]] || { printf 'Missing %s\n' "$checkpoint" >&2; exit 1; }
  export XTERRA_LR="${XTERRA_LR:-1e-4}" XTERRA_SPEED_START="${XTERRA_SPEED_START:-8.0}"
  export XTERRA_ACTOR_FREEZE_ITERS="${XTERRA_ACTOR_FREEZE_ITERS:-150}"
  export XTERRA_POSITIVE_REWARD_ITERS="${XTERRA_POSITIVE_REWARD_ITERS:-0}"
  args+=(--warm_start "$checkpoint")
else
  unset XTERRA_SPEED_START XTERRA_ACTOR_FREEZE_ITERS
  export XTERRA_LR="${XTERRA_LR:-1e-3}"
  export XTERRA_STD_ANNEAL="${XTERRA_STD_ANNEAL:-1.0 500 3000}"
  # Living must pay while the gait forms: the step total is clipped at 0
  # (termination penalty kept) for 3000 iterations. Without it the local check
  # ended every episode by self-collision by iteration 140 (runner.py).
  export XTERRA_POSITIVE_REWARD_ITERS="${XTERRA_POSITIVE_REWARD_ITERS:-3000}"
fi

if [[ "${1:-}" == --check-config ]]; then
  "$PY" - <<'PY'
import os
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import dhav1w_highspeed_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    dhav1w_phase1_ppo_runner_cfg, fixed_action_std_vector)

cfg = dhav1w_highspeed_env_cfg()
actor = dhav1w_phase1_ppo_runner_cfg().actor
vec = fixed_action_std_vector()
std = sum(vec) / len(vec)
assert actor.history_length == 20
assert len(vec) == 16 and std < 0.30, vec
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import std_anneal_schedule
sched = std_anneal_schedule()
hi = max(max(vec), sched[0]) if sched else max(vec)
assert actor.distribution_cfg["std_range"] == (min(vec), hi), actor.distribution_cfg["std_range"]
assert (sched is not None) == (os.environ.get("VARIANT", "A") in ("C", "E", "S")), sched
assert not actor.distribution_cfg["learn_std"]
hip, knee, wheel = cfg.scene.entities["robot"].articulation.actuators
assert (hip.stiffness, hip.damping, hip.effort_limit, hip.velocity_limit, hip.brake_law) == (
    40.0, 1.0, 38.71, 24.3353, "flipq"), hip
assert (knee.stiffness, knee.damping, knee.effort_limit, knee.velocity_limit, knee.brake_law) == (
    40.0, 1.0, 77.42, 12.16765, "flipq"), knee
assert (wheel.stiffness, wheel.damping, wheel.effort_limit, wheel.velocity_limit) == (0., 0.5, 14., 45.)
assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
twist = cfg.commands["twist"]
assert twist.cmd_rate_limit == tuple(float(x) for x in os.environ["XTERRA_CMD_RATE"].split())
assert twist.rel_lateral_envs == float(os.environ["XTERRA_LATERAL_ENVS"]) > 0
assert twist.rel_probe_envs == float(os.environ["XTERRA_PROBE_ENVS"])
cols = tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
assert cols[:2] == ("flat", "mild_rough"), cols          # speed_drop terrain_columns (0, 1)
assert cols[twist.long_slope_column] == "long_slope"
assert cfg.episode_length_s == 24.0
assert "self_collision" in cfg.terminations and "leg_pd_gains" not in cfg.events
need = {"knee_fold_barrier", "hip_barrier", "height_floor", "nose_dive_limit",
        "front_axle_ahead", "track_width_band", "speed_drop", "start_nose_dive",
        "brake_quality", "heading_drift", "long_slope_progress"}
missing = need - cfg.rewards.keys()
assert not missing, missing
gone = {"cross_axis_velocity", "lateral_wheel_spacing", "sprint_stance_thigh",
        "sprint_stance_calf", "nose_down_limit"} & cfg.rewards.keys()
assert not gone, gone
print(f"Param7 variant {os.environ.get('VARIANT', 'A')} verified: 40/1 flipq, "
      f"std {os.environ['XTERRA_FIXED_ACTION_STD']} (mean {std:.4f}, anneal {sched}), probe {twist.rel_probe_envs}, "
      f"cmd rate {twist.cmd_rate_limit}, lateral lane {twist.rel_lateral_envs}, "
      f"{len(cfg.rewards)} reward terms, terrain {cols}.")
PY
  exit 0
fi

if [[ "${1:-}" == --track-probe ]]; then    # fixed commands in the training env (cl 65e)
  shift
  exec "$PY" scripts/param7_track_probe.py "$@"
fi
if [[ "${1:-}" == --reward-probe ]]; then   # same env vars as training
  shift
  exec "$PY" scripts/param7_reward_probe.py "$@"
fi

exec bash scripts/train_hs_dhav1w.sh "${args[@]}" "$@"
