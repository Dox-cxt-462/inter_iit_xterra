#!/usr/bin/env bash
# Changelog 66: FRESH run on the mathematically optimal gait.
#
#   bash scripts/train_optgait.sh --check-config     # build the env + actor once, print the reward list
#   NUM_ENVS=4096 MAX_ITER=8000 FOREGROUND=1 bash scripts/train_optgait.sh
#
# What is different from every earlier run:
#   * from scratch, Kp 40 / Kd 1, organisers' motor (flipq), as evaluated;
#   * action = optimal-gait feed-forward (scripts/optimal_gait.py, stored in
#     GAIT) + network: the network only learns the correction;
#   * ~17 reward terms instead of ~78 (env_cfg._optgait_rewards);
#   * mirror loss off (the gait's footfall order is not left/right symmetric).
# The gait clock and the feed-forward live inside final.pt; export with
#   python scripts/export_final_fused.py <run>/model_N.pt --out <dir>/final.pt --cmd-rate 3.5 3.0 4.0
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"

GAIT="${GAIT:-xterra_loco/mjlab/assets/dhav1w/gaits/optimal_gait.json}"
if [[ "$GAIT" == "none" ]]; then
  # cl 66k: free scratch run -- same rewards and fixes, no feed-forward, no clock
  export XTERRA_MIN_REWARDS=1 XTERRA_GAIT_CLOCK=0
  unset XTERRA_OPTGAIT XTERRA_GAIT_FREQ
  FREQ="-"
else
  [[ -f "$GAIT" ]] || { echo "[optgait] no gait file $GAIT (run scripts/optimal_gait.py export)" >&2; exit 2; }
  FREQ="$("$PY" -c "import json,sys; print(repr(float(json.load(open(sys.argv[1]))['params']['freq'])))" "$GAIT")"
  [[ "$GAIT" == /* ]] || GAIT="$REPO/$GAIT"
  export XTERRA_OPTGAIT="$GAIT"
  export XTERRA_GAIT_CLOCK=1
  export XTERRA_GAIT_FREQ="$FREQ"
fi
export XTERRA_KP=40 XTERRA_KD=1
export XTERRA_MOTOR=dyno XTERRA_LEG_BRAKE=flipq
# mirror loss off with the (asymmetric) gait clock; on for the free run
if [[ "$GAIT" == "none" ]]; then export XTERRA_SYMMETRY="${XTERRA_SYMMETRY:-1}"; else export XTERRA_SYMMETRY="${XTERRA_SYMMETRY:-0}"; fi
export XTERRA_INIT_STD="${XTERRA_INIT_STD:-1.0}"   # cl 65 lesson: scratch runs need ~1.0 early
export XTERRA_STAIRS="${XTERRA_STAIRS:-0.10}"
export XTERRA_PD_DR="${XTERRA_PD_DR:-0.10}"
# cl 66: every ground type (flat, football grass, rough, drops, lateral stairs, 200 m 15/25 deg ramps)
export XTERRA_SPRINT_STAGE="${XTERRA_SPRINT_STAGE:-allground}"
# cl 55: knee-speed guard stays on at speed (weight); flipq gives the knee no torque past 12.17 rad/s
export XTERRA_KNEE_GUARD="${XTERRA_KNEE_GUARD:-0.5}"
# cl 66f: faster speed-cap walk (0.15 m/s per decision above 3.4 m/s, a decision
# per 1000 at-cap samples, half the moving fleet at the cap). With the old
# 0.05 / 2000 / 0.30 the first run sat at 1.9 m/s after 1200 iterations and
# would not have reached 8 m/s inside 8000.
export XTERRA_SPEED_STEP_UP="${XTERRA_SPEED_STEP_UP:-0.15}"
export XTERRA_SPEED_MIN_BAND="${XTERRA_SPEED_MIN_BAND:-1000}"
export XTERRA_ATCAP_ENVS="${XTERRA_ATCAP_ENVS:-0.5}"
# cl 66q: the robot cannot track 9.5 m/s (physics edge ~8.0): command box tops at 8.0
export XTERRA_SPEED_X_MAX="${XTERRA_SPEED_X_MAX:-8.0}"

echo "[optgait] gait      : $GAIT  ($FREQ Hz)"
echo "[optgait] gains     : Kp $XTERRA_KP / Kd $XTERRA_KD, motor $XTERRA_MOTOR, braking $XTERRA_LEG_BRAKE"
echo "[optgait] init std  : $XTERRA_INIT_STD   terrain $XTERRA_SPRINT_STAGE   PD DR +-$XTERRA_PD_DR"
echo "[optgait] speed cap : start ${XTERRA_SPEED_START:-0.8}, +$XTERRA_SPEED_STEP_UP per decision, $XTERRA_SPEED_MIN_BAND samples, at-cap share $XTERRA_ATCAP_ENVS"

if [[ "${1:-}" == "--check-config" ]]; then
  exec "$PY" - <<'EOF'
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401  (registers the task)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
task = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
env_cfg = load_env_cfg(task)
rl = load_rl_cfg(task)
print("[optgait] rewards (%d):" % len(env_cfg.rewards))
for n, t in env_cfg.rewards.items():
    print(f"   {n:28s} w={t.weight:+.4g}")
g = getattr(rl.actor, "gait_reference", None)
if g:
    print(f"[optgait] actor feed-forward: {g['freq']:.3f} Hz offsets {[round(o, 3) for o in g['offsets']]} "
          f"blend {g['v_lo']}-{g['v_hi']} m/s; init std {rl.actor.distribution_cfg['init_std']}")
else:
    print(f"[optgait] actor feed-forward: NONE (free run); init std {rl.actor.distribution_cfg['init_std']}")
print("[optgait] symmetry:", rl.algorithm.symmetry_cfg)
EOF
fi

export RUN_NAME="${RUN_NAME:-optgait_$(date +%Y%m%d_%H%M%S)}"
export NUM_ENVS="${NUM_ENVS:-4096}"
export MAX_ITER="${MAX_ITER:-8000}"
exec bash scripts/train_hs_dhav1w.sh "$@"
