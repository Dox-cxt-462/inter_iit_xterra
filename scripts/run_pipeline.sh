#!/usr/bin/env bash
# Changelog 30-54: start the speed pipeline with ONE command (FLIP by default).
#
#   scripts/run_pipeline.sh                      # background, log in logs/
#   NUM_ENVS=4096 ITER_SCALE=1.5 scripts/run_pipeline.sh   # big cloud GPU
#   STAMP=<stamp> scripts/run_pipeline.sh        # resume an interrupted run
#   FOREGROUND=1 scripts/run_pipeline.sh         # watch it in this terminal
#
# Results: analysis/pipeline_<stamp>/summary.md, winner in .../FINAL/.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# Python: $PY, else the repo venv, else whatever python/python3 is on PATH.
if [[ -z "${PY:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
echo "[pipeline] python: $PY ($("$PY" --version 2>&1))"
export STAMP="${STAMP:-$(date +%Y%m%d_%H%M)}"
# PIPELINE=flip (default, changelog 54: speed fine-tune of the Manish model
# on the organisers' evaluation motor -- measured quadratic torque curve,
# braking = the flipped curve -- plus smooth braking; SPEED_WARM picks another
# checkpoint), flipfree (cl 54: the FREE recipe from scratch on that motor),
# gallop60 (cl 52/53), speed (cl 49), gtrack (cl 44), gallop (cl 39-43),
# trot (cl 38), free (cl 37), v5 ... v1.
case "${PIPELINE:-flip}" in
  v1) SCRIPT=scripts/pipeline.py ;;
  v2) SCRIPT=scripts/pipeline_v2.py ;;
  v3) SCRIPT=scripts/pipeline_v3.py ;;
  v4) SCRIPT=scripts/pipeline_v4.py ;;
  v5) SCRIPT=scripts/pipeline_v5.py ;;
  free) SCRIPT=scripts/pipeline_free.py ;;
  trot) SCRIPT=scripts/pipeline_trot.py ;;
  gallop) SCRIPT=scripts/pipeline_gallop.py ;;
  gtrack) SCRIPT=scripts/pipeline_gtrack.py ;;
  speed) SCRIPT=scripts/pipeline_speed.py ;;
  gallop60) SCRIPT=scripts/pipeline_g60.py ;;
  flipfree)
      SCRIPT=scripts/pipeline_free.py
      export XTERRA_LEG_BRAKE="${XTERRA_LEG_BRAKE:-flipq}"
      export XTERRA_EVAL_LEG_BRAKE="${XTERRA_EVAL_LEG_BRAKE:-$XTERRA_LEG_BRAKE}"
      export XTERRA_BRAKE_ENVS="${XTERRA_BRAKE_ENVS:-0.2}"
      export XTERRA_BRAKE_WEIGHT="${XTERRA_BRAKE_WEIGHT:-1.0}"
      export XTERRA_MANISH_TERMS="${XTERRA_MANISH_TERMS:-1}"
      echo "[pipeline] FLIPFREE (from scratch): leg motor ${XTERRA_LEG_BRAKE}, brake lane ${XTERRA_BRAKE_ENVS}, Manish terms ${XTERRA_MANISH_TERMS}" ;;
  *)  SCRIPT=scripts/pipeline_speed.py
      export SPEED_WARM="${SPEED_WARM:-manish_ckpt/model_11100.pt}"
      export XTERRA_LEG_BRAKE="${XTERRA_LEG_BRAKE:-flipq}"
      export XTERRA_EVAL_LEG_BRAKE="${XTERRA_EVAL_LEG_BRAKE:-$XTERRA_LEG_BRAKE}"
      export XTERRA_BRAKE_ENVS="${XTERRA_BRAKE_ENVS:-0.2}"
      export XTERRA_BRAKE_WEIGHT="${XTERRA_BRAKE_WEIGHT:-1.0}"
      echo "[pipeline] FLIP: warm ${SPEED_WARM}, leg motor ${XTERRA_LEG_BRAKE}, brake lane ${XTERRA_BRAKE_ENVS}, brake weight ${XTERRA_BRAKE_WEIGHT}" ;;
esac
echo "[pipeline] script: $SCRIPT"

if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "$SCRIPT" "$@"
fi
mkdir -p logs
LOG="logs/pipeline_${STAMP}.log"
# Keep a laptop awake while it runs. Only used if it actually works here:
# on cluster / GPU nodes systemd-inhibit exists but fails (no logind/dbus),
# which used to kill the pipeline at start.
INHIBIT=()
INH=(systemd-inhibit --what=idle:sleep:handle-lid-switch --who="xterra pipeline" --why="RL training" --mode=block)
if command -v systemd-inhibit >/dev/null 2>&1 && "${INH[@]}" true >/dev/null 2>&1; then
  INHIBIT=("${INH[@]}")
fi
nohup setsid "${INHIBIT[@]}" "$PY" "$SCRIPT" "$@" >>"$LOG" 2>&1 &
PID=$!
sleep 15
if ! kill -0 "$PID" 2>/dev/null; then
  echo "[pipeline] FAILED to start. Last lines of $LOG:"
  tail -40 "$LOG"
  exit 1
fi
echo "[pipeline] started, pid $PID, stamp $STAMP"
echo "[pipeline] follow:   tail -f $LOG"
echo "[pipeline] results:  analysis/pipeline_${STAMP}/summary.md"
echo "[pipeline] stop:     pkill -f scripts/pipeline; pkill -f scripts/mjlab/train.py"
echo "[pipeline] resume:   STAMP=$STAMP scripts/run_pipeline.sh"
