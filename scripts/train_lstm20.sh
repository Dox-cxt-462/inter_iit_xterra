#!/usr/bin/env bash
# Changelog 67: LSTM-20 run, from scratch.
#
#   bash scripts/train_lstm20.sh --check-config        # build env + actor once, print the reward list
#   NUM_ENVS=4096 MAX_ITER=10000 FOREGROUND=1 bash scripts/train_lstm20.sh
#
# What this run is (user, 2026-12-02):
#   * actor = LSTM (1 x 128) over a 20-frame history + velocity/latent estimator + MLP
#     (models.HistoryLSTM); final.pt keeps the 20 frames inside, one 60-d frame in;
#   * leg motors: organisers' quadratic torque-speed curve DRIVING, LINEAR curve
#     BRAKING (XTERRA_LEG_BRAKE=quadlin), in training and in the gate;
#   * Kp 40 / Kd 1 as deployed (unchanged); +-10 % PD randomization in training only;
#   * hips locked at 0 (XTERRA_LOCK_HIPS): no hip motion -> no hip drift; v_y commands off;
#   * wheels only up to a +-3 m/s command, legs planted at natural height (wheel_mode);
#   * nose-down <= 3 deg (nose_dive_limit), no wheel slip (wheel_slip), no over/under
#     speed (speed_band), zero drift at zero command, turning = forward + yaw;
#   * two-stage reward + adaptive command scheduling of Tao et al. 2026 (arXiv:2609.13289);
#   * every ground: flat, football grass, mild/very rough, drops, forward stairs,
#     200 m 15/25 deg ramps (XTERRA_SPRINT_STAGE=lstm20);
#   * progressive speed bonus counted up to the command, speed cap walked to 9 m/s.
# Export with
#   python scripts/export_final_fused.py <run>/model_N.pt --out <dir>/final.pt --cmd-rate 3.5 3.0 4.0
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"

export XTERRA_SPRINT_STAGE=lstm20
export XTERRA_HISTORY=20 XTERRA_HISTORY_ENCODER="${XTERRA_HISTORY_ENCODER:-lstm}"
export XTERRA_LSTM_HIDDEN="${XTERRA_LSTM_HIDDEN:-128}" XTERRA_LSTM_LAYERS="${XTERRA_LSTM_LAYERS:-1}"
# cl 67b (default): hips move only for sideways / yaw commands (command gate inside
# the actor and final.pt), held at 0 on straight forward/backward commands.
# HIPS=lock gives the cl 67 run (hips always 0, no sideways commands).
if [[ "${HIPS:-gate}" == "lock" ]]; then
  export XTERRA_LOCK_HIPS=1 XTERRA_HIP_GATE=0
else
  export XTERRA_LOCK_HIPS=0 XTERRA_HIP_GATE=1
  export XTERRA_HIP_GATE_VY="${XTERRA_HIP_GATE_VY:-0.05 0.20}" XTERRA_HIP_GATE_WZ="${XTERRA_HIP_GATE_WZ:-0.15 0.35}"
fi
export XTERRA_GAIT_CLOCK=0
unset XTERRA_OPTGAIT XTERRA_MIN_REWARDS XTERRA_GAIT_FREQ XTERRA_STAIRS XTERRA_LATERAL_STAIRS
# cl 67d: posture guard (natural height +-4 cm at every speed, hips pulled back
# to 0 after a sideways / yaw move). Job 17747 ran without it (0).
export XTERRA_POSTURE_GUARD="${XTERRA_POSTURE_GUARD:-1}"
export XTERRA_KP=40 XTERRA_KD=1
export XTERRA_MOTOR=dyno XTERRA_LEG_BRAKE="${XTERRA_LEG_BRAKE:-quadlin}"
export XTERRA_SYMMETRY="${XTERRA_SYMMETRY:-1}"
# Action noise: std 1.0 from scratch (cl 65: a low std from iteration 0 stood still),
# annealed to the fixed per-joint targets (hip thigh calf wheel) between iterations
# 500 and 3000; mean of the 16 = 0.30 (user rule: <= 0.30). The hip noise is
# scaled by the hip gate (0 on straight runs).
if [[ "${HIPS:-gate}" == "lock" ]]; then
  export XTERRA_FIXED_ACTION_STD="${XTERRA_FIXED_ACTION_STD:-0.05 0.40 0.40 0.30}"
else
  export XTERRA_FIXED_ACTION_STD="${XTERRA_FIXED_ACTION_STD:-0.20 0.40 0.40 0.20}"
fi
# an explicitly EMPTY value (fine-tunes) means no anneal: fixed std from iteration 0
export XTERRA_STD_ANNEAL="${XTERRA_STD_ANNEAL-1.0 500 3000}"
export XTERRA_PD_DR="${XTERRA_PD_DR:-0.10}"
export XTERRA_KNEE_GUARD="${XTERRA_KNEE_GUARD:-0.5}"
# speed curriculum: to 9 m/s (above the ~8.5 m/s physics ceiling, so the cap never
# stops pulling), walked faster than the default (cl 66f values)
export XTERRA_SPEED_X_MAX="${XTERRA_SPEED_X_MAX:-9.0}"
export XTERRA_SPEED_STEP_UP="${XTERRA_SPEED_STEP_UP:-0.15}"
export XTERRA_SPEED_MIN_BAND="${XTERRA_SPEED_MIN_BAND:-1000}"
export XTERRA_ATCAP_ENVS="${XTERRA_ATCAP_ENVS:-0.5}"
# BP2 adaptive command scheduling (commands.py): +-1 m/s window, 40 % of moving envs
export XTERRA_ACS_DV="${XTERRA_ACS_DV:-1.0}" XTERRA_ACS_REL="${XTERRA_ACS_REL:-0.4}"   # cl 67k: back to 0.4 (0.8 made the CNN fine-tune stall when the command runs ahead)
# cl 67e: no suicide trap. Jobs 17747 / 17748 ran net NEGATIVE from the start
# (-40..-70 per episode; speed_band -1.4..-2.1/s, wheel_mode -0.4..-0.6/s), so
# ending an episode was cheaper than living: tilt endings 20-40 %, self-collision
# endings climbing to 14 % by iteration 550, forward tracking flat at ~0.1. The
# healthy cl 66k scratch run sat at +20..+35 per episode. Fix: the cl 65
# positive-reward clip until iteration 2500 (raw by 3500), with the limits that
# must never be hidden OUTSIDE the clip (termination, wheel-only mode, nose,
# knee / hip barriers, ramp progress), and speed_band faded in with the fleet
# cap 1.5 -> 3.0 m/s.
# cl 67f: the clip is OFF again by default. With it (and the full-strength limits) jobs
# 17757 / 17758 learned to stand still: standing earned +2.74/s, a real driving policy
# -0.09/s (probe). The constraint ramp below keeps early returns positive instead.
export XTERRA_POSITIVE_REWARD_ITERS="${XTERRA_POSITIVE_REWARD_ITERS:-0}"
# cl 67f: limits at 10 % strength until the fleet cap leaves 0.8 m/s, full by 3.0 m/s;
# v_y / yaw tracking paid only with progress along the command; stronger x tracking.
export XTERRA_CONSTRAINT_RAMP="${XTERRA_CONSTRAINT_RAMP:-0.1 0.8 3.0}"
export XTERRA_PROGRESS_GATE="${XTERRA_PROGRESS_GATE:-1}"
export XTERRA_TRACK_X_W="${XTERRA_TRACK_X_W:-1.5 1.0}"
# cl 67g: turning on the spot. Yaw commands above 0.15 rad/s lift the wheel-only rule (the
# legs may step round; the hips open for yaw) and the skid allowance of the no-slip term
# follows the commanded yaw rate too. Jobs 17771 / 17773 ran without it (0).
export XTERRA_YAW_FIX="${XTERRA_YAW_FIX:-1}"
# cl 67h (user, 2026-12-03): turn-on-the-spot commands may skid (no slip charge while
# |w_z| > 0.15 with |v_x| < 0.3, v_y = 0); every other motion keeps the no-slip rule.
export XTERRA_SKID_TURN="${XTERRA_SKID_TURN:-0}"   # cl 67h: OFF -- a forced +-20 rad/s split does not turn this robot (yaw 0.01, self-contacts 71 %)
export XTERRA_SPIN_ENVS="${XTERRA_SPIN_ENVS:-0.20}"
# cl 67i: the CNN run 17771 collapsed after ~4000 (stood still at >= 3 m/s): in its own env
# the collapsed model_6000 out-earned the running model_4000 (+1.29 vs +0.77/s) because the
# stage-II posture weights and the undershoot charge at infeasible commands out-weighed the
# speed pay. Fix (probe after: running +0.63/s over collapsed): speed pay up, stage II at
# sensible strength, no undershoot charge above 3.4 m/s, BP2 command scheduling (0.8 tried in 17797, reverted to 0.4 in cl 67k).
export XTERRA_SPEED_BONUS_WEIGHT="${XTERRA_SPEED_BONUS_WEIGHT:-2.0}"
export XTERRA_SPEED_SURPLUS_W="${XTERRA_SPEED_SURPLUS_W:-2.0}"
export XTERRA_STAGE2_ORI="${XTERRA_STAGE2_ORI:--30}"
export XTERRA_STAGE2_ANGVEL="${XTERRA_STAGE2_ANGVEL:--0.2}"
export XTERRA_SPEED_BAND_UNDER_MAX="${XTERRA_SPEED_BAND_UNDER_MAX:-3.4}"
export XTERRA_POSITIVE_REWARD_EXCLUDE="${XTERRA_POSITIVE_REWARD_EXCLUDE:-termination_penalty long_slope_progress wheel_mode nose_dive_limit knee_fold_barrier hip_barrier}"
export XTERRA_SPEED_BAND_FADE="${XTERRA_SPEED_BAND_FADE:-1.5 3.0}"
# BP2 stage I -> II when the fleet speed cap passes 5 -> 6 m/s
export XTERRA_STAGE2_FROM="${XTERRA_STAGE2_FROM:-5.0}" XTERRA_STAGE2_FULL="${XTERRA_STAGE2_FULL:-6.0}"

ENC_TXT="LSTM ${XTERRA_LSTM_LAYERS} x ${XTERRA_LSTM_HIDDEN}"
[[ "$XTERRA_HISTORY_ENCODER" == "conv" ]] && ENC_TXT="CNN (Conv1d 64/64, k4/k3, s2/s2) + MLP"
echo "[lstm20] actor     : $ENC_TXT over ${XTERRA_HISTORY} frames, posture guard ${XTERRA_POSTURE_GUARD}, hips ${HIPS:-gate} (gate v_y ${XTERRA_HIP_GATE_VY:--}, w_z ${XTERRA_HIP_GATE_WZ:--})"
echo "[lstm20] motor     : Kp $XTERRA_KP / Kd $XTERRA_KD, curve $XTERRA_MOTOR, braking $XTERRA_LEG_BRAKE, PD DR +-$XTERRA_PD_DR"
echo "[lstm20] std       : anneal '$XTERRA_STD_ANNEAL' -> '$XTERRA_FIXED_ACTION_STD'"
echo "[lstm20] speed cap : to $XTERRA_SPEED_X_MAX m/s, +$XTERRA_SPEED_STEP_UP per decision; stage II from $XTERRA_STAGE2_FROM m/s"
echo "[lstm20] early     : positive clip iters $XTERRA_POSITIVE_REWARD_ITERS; constraint ramp '$XTERRA_CONSTRAINT_RAMP'; progress gate $XTERRA_PROGRESS_GATE; x tracking '$XTERRA_TRACK_X_W'; speed band fade $XTERRA_SPEED_BAND_FADE"

if [[ "${1:-}" == "--check-config" ]]; then
  exec "$PY" - <<'PYEOF'
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401  (registers the task)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
task = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
env_cfg = load_env_cfg(task)
rl = load_rl_cfg(task)
print("[lstm20] terrain:", {k: round(v.proportion, 2) for k, v in env_cfg.scene.terrain.terrain_generator.sub_terrains.items()})
tw = env_cfg.commands["twist"]
print(f"[lstm20] commands: vy {tw.ranges.lin_vel_y}, wz {tw.ranges.ang_vel_z}, turn lane {tw.rel_turn_envs}, "
      f"lateral lane {tw.rel_lateral_envs}, ACS dv {tw.acs_delta_v} share {tw.rel_acs_envs}")
pc = env_cfg.commands["base_pose"]
print(f"[lstm20] pose command: height {pc.ranges.height} pitch {pc.ranges.pitch} roll {pc.ranges.roll}")
print("[lstm20] rewards (%d):" % len(env_cfg.rewards))
for n, t in env_cfg.rewards.items():
    extra = f"  (stage II x{t.params['stage2_scale']:g})" if "stage2_scale" in t.params else ""
    print(f"   {n:24s} w={t.weight:+.4g}{extra}")
a = rl.actor
print(f"[lstm20] hip gate: actions {a.gated_actions}, v_y {a.gate_vy}, w_z {a.gate_wz}; lateral stairs column "
      f"{tw.lateral_stairs_column}")
print(f"[lstm20] actor: encoder {a.history_encoder} {a.lstm_layers}x{a.lstm_hidden}, locked {a.locked_actions}, "
      f"conv {a.conv_channels}, hidden {a.hidden_dims}, std {a.distribution_cfg['init_std']:.4f} "
      f"(learn {a.distribution_cfg['learn_std']})")
print("[lstm20] symmetry:", rl.algorithm.symmetry_cfg is not None)
PYEOF
fi

# cl 67f: stand-vs-move reward probe in this exact env (scripts/param7_reward_probe.py)
if [[ "${1:-}" == --track-probe ]]; then   # fixed commands in this exact env, no ACS / lanes
  shift
  exec "$PY" scripts/param7_track_probe.py "$@"
fi
if [[ "${1:-}" == --reward-probe ]]; then
  shift
  exec "$PY" scripts/param7_reward_probe.py "$@"
fi

export RUN_NAME="${RUN_NAME:-lstm20_$(date +%Y%m%d_%H%M%S)}"
export NUM_ENVS="${NUM_ENVS:-4096}"
export MAX_ITER="${MAX_ITER:-10000}"
exec bash scripts/train_hs_dhav1w.sh "$@"
