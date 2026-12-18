#!/usr/bin/env bash
# Train the DHAV-1W high-speed policy from scratch, tensorboard-only logging.
#
#   scripts/train_hs_dhav1w.sh                  # background, nohup
#   FOREGROUND=1 scripts/train_hs_dhav1w.sh     # watch it
#   NUM_ENVS=1024 MAX_ITER=25000 scripts/train_hs_dhav1w.sh
#   scripts/train_hs_dhav1w.sh --seed 7         # extra args pass through
#   scripts/train_hs_dhav1w.sh --warm_start param6/model_11099.pt   # default net = param6's
#
# Task: xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1. Forward command ramps
# 0.5 -> 1.0 m/s via the per-env speed curriculum -- a deliberate starting
# baseline, not the target. Raise it in stages.
#
# ROLLING tops out at WHEEL_MAX_SPEED 40 rad/s x r 0.086 m = 3.44 m/s, where
# the wheel's available torque exactly cancels its own losses. That caps the
# WHEELS, not the robot: the legs can propel it too, so faster than 3.44 m/s
# is a legs problem, not an impossible one. (45 rad/s is the no-load
# intercept, not a reachable wheel speed.)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1}"
DEVICE="${DEVICE:-cuda:0}"
# 1536 sits at ~89% of the laptop RTX 3060's 6 GB with terrain + the full
# sensor set; 2048 OOMs in warp's graph creation. warp and torch contend for
# the same memory, so an OOM here is intermittent rather than deterministic --
# drop to 1024 if it bites.
NUM_ENVS="${NUM_ENVS:-1536}"
# From scratch, not warm-started: the speed curriculum still has to walk x from
# 1.0 to 3.0, so this needs far more than phase1's inherited 5000.
MAX_ITER="${MAX_ITER:-20000}"
RUN_NAME="${RUN_NAME:-hs_scratch_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/highspeed}"

# warp and torch fight over the same ~6 GB; expandable segments reduce
# fragmentation-driven OOMs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG_DIR="$REPO/logs/him_rsl_rl/$EXPERIMENT"
mkdir -p "$LOG_DIR"
STDOUT="$LOG_DIR/${RUN_NAME}.stdout.log"

ARGS=(
  scripts/mjlab/train.py
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --device "$DEVICE"
  --max_iterations "$MAX_ITER"
  --experiment_name "$EXPERIMENT"
  --run_name "$RUN_NAME"
  # Parity mode defaults the logger to wandb, which has no API key here and
  # crashes after the checkpoint loads, leaving an empty run dir.
  --logger tensorboard
  --headless
  "$@"
)

# Actor (rl_cfg.py): strided conv + estimator + MLP over the 20-frame
# (1200-d) history -- the param6 network.
ENCODER="conv + MLP, ${XTERRA_HISTORY:-20} frames"
if [[ "${XTERRA_HISTORY_ENCODER:-conv}" == "lstm" ]]; then   # cl 67
  ENCODER="LSTM (${XTERRA_LSTM_LAYERS:-1} x ${XTERRA_LSTM_HIDDEN:-128}) + estimator + MLP, ${XTERRA_HISTORY:-20} frames"
fi

echo "[hs] task      : $TASK"
echo "[hs] encoder   : $ENCODER"
echo "[hs] envs      : $NUM_ENVS on $DEVICE"
echo "[hs] iterations: $MAX_ITER  (absolute total, not additional)"
echo "[hs] run        : $EXPERIMENT/$RUN_NAME"
echo "[hs] stdout    : $STDOUT"
echo "[hs] tensorboard: tensorboard --logdir $LOG_DIR"

if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi

# No tmux on this box; setsid detaches so the run survives the shell closing.
nohup setsid "$PY" "${ARGS[@]}" >"$STDOUT" 2>&1 &
echo "[hs] pid       : $!"
echo "[hs] follow    : tail -f $STDOUT"
