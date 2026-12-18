#!/usr/bin/env bash
# Evaluate / watch a DHAV-1W high-speed policy with the CURRENT configuration (updated 2026-12-05):
#   * wheel: actual max speed 33-35 rad/s (organisers, 3 Dec) -> robot XML folder xmls_w$WHEEL
#     (WHEEL=35 default, 33 = worst case, 40 = the old wheel / original xmls/);
#   * motor: whatever the policy's deploy.yaml declares (the submission: organiser quadratic drive + droop
#     braking); XTERRA_EVAL_LEG_BRAKE is cleared so nothing overrides it;
#   * command box: the deploy.yaml twist_command ranges (the submission declares vx up to 8.1 m/s);
#   * the project's .venv python (plain `python` is the system one).
#
#   scripts/eval_hs_dhav1w.sh                          # submission/final.pt: flat battery + figures
#   scripts/eval_hs_dhav1w.sh path/to/final.pt         # another exported policy (deploy.yaml next to it)
#   VIEWER=1 scripts/eval_hs_dhav1w.sh                 # the battery, shown in the MuJoCo viewer
#   WATCH=8.1 scripts/eval_hs_dhav1w.sh                # ONE run in the MuJoCo viewer: dash at 8.1 m/s
#   WATCH="0:8.1,0,0;10:0,0,0" WATCH_S=14 scripts/eval_hs_dhav1w.sh   # viewer, command schedule (t:vx,vy,wz;...)
#   WHEEL=33 TERRAIN=1 scripts/eval_hs_dhav1w.sh       # worst-case wheel + the terrain pass
#   RC=1 scripts/eval_hs_dhav1w.sh                     # drive it in the viewer with the RC transmitter
#   RC=my_rc.json RC_SCALE=0.5 scripts/eval_hs_dhav1w.sh   # own stick layout (rc_teleop.py setup), half top speed
#     (OpenTX/EdgeTX radios need no setup: elevator = forward, aileron = sideways, rudder = turn,
#      no ARM switch; see scripts/rc_teleop.py. The viewer runs until it is closed.)
#
# Speeds: the flat battery holds each command DURATION s (12) and averages after TRANSIENT s (7), the same
# window as the speed9 measurements (12 s runs, t = 7-12 s). The viewer HUD's "peak" is a single tick.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

CKPT="${1:-$REPO/submission/final.pt}"; [[ $# -gt 0 ]] && shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"

PY="${PY:-$REPO/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python
WHEEL="${WHEEL:-35}"
case "$WHEEL" in
  40) XMLDIR=xmls ;;
  33|35) XMLDIR="xmls_w$WHEEL" ;;
  *) echo "WHEEL must be 33, 35 or 40" >&2; exit 2 ;;
esac
[[ -f "xterra_loco/mjlab/assets/dhav1w/$XMLDIR/dhav1w.xml" ]] || { echo "missing robot XML folder $XMLDIR" >&2; exit 2; }
export XTERRA_EVAL_XML_DIR="$XMLDIR" XTERRA_EVAL_WHEEL="$WHEEL" MUJOCO_GL="${MUJOCO_GL:-egl}"
unset XTERRA_EVAL_LEG_BRAKE
DURATION="${DURATION:-12}"; TRANSIENT="${TRANSIENT:-7}"

RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/hs_dhav1w/$RUN/${STEM}_w$WHEEL}"

# deploy.yaml: next to final.pt (submission layout) or the run's params/ (raw checkpoint, exported below)
DEPLOY="$(dirname "$CKPT")/deploy.yaml"
DEPLOY_ARGS=()
RUN_DEPLOY="$(dirname "$CKPT")/params/deploy.yaml"
if [[ "$CKPT" != */final.pt && -f "$RUN_DEPLOY" ]] && grep -q "name: gait_clock" "$RUN_DEPLOY"; then
  echo "[eval] gait-clock checkpoint: exporting to $OUT/export/final.pt (CPU)"
  mkdir -p "$OUT/export"
  CUDA_VISIBLE_DEVICES="" "$PY" scripts/export_final_fused.py "$CKPT" --out "$OUT/export/final.pt" \
    > "$OUT/export/export.log" 2>&1 || { echo "[eval] export failed, see $OUT/export/export.log" >&2; exit 1; }
  CKPT="$OUT/export/final.pt"
  DEPLOY="$OUT/export/deploy.yaml"
fi
[[ -f "$DEPLOY" ]] && DEPLOY_ARGS=(--deploy-cfg "$DEPLOY")

# Viewer: the passive viewer closes itself after ~4 s under Wayland on this laptop; force x11 GLFW.
viewer_env() { export PYGLFW_LIBRARY_VARIANT=x11; unset WAYLAND_DISPLAY; unset MUJOCO_GL; }

echo "[eval] policy : $CKPT"
echo "[eval] deploy : ${DEPLOY:-none}"
echo "[eval] wheel  : $WHEEL rad/s actual max  (robot XML: xterra_loco/mjlab/assets/dhav1w/$XMLDIR/dhav1w.xml)"
echo "[eval] python : $PY"

# --- RC: drive the policy live in the MuJoCo viewer with the transmitter (scripts/rc_teleop.py) ---
if [[ -n "${RC:-}" ]]; then
  viewer_env
  [[ "$RC" == 1 ]] && RC_CFG="rc_config.json" || RC_CFG="$RC"
  exec "$PY" scripts/sim2sim_mujoco_dhav1w.py \
    -m "xterra_loco/mjlab/assets/dhav1w/$XMLDIR/scene_flat.xml" -p "$CKPT" "${DEPLOY_ARGS[@]}" \
    --viewer --rc "$RC_CFG" --rc-device "${RC_DEVICE:-/dev/input/js0}" --rc-max-scale "${RC_SCALE:-1.0}" "$@"
fi

# --- WATCH: one run in the MuJoCo viewer ---
if [[ -n "${WATCH:-}" ]]; then
  viewer_env
  if [[ "$WATCH" == *:* ]]; then CMD=(--cmd-schedule "$WATCH"); else CMD=(--cmd-vel "$WATCH" 0 0); fi
  exec "$PY" scripts/sim2sim_mujoco_dhav1w.py \
    -m "xterra_loco/mjlab/assets/dhav1w/$XMLDIR/scene_flat.xml" -p "$CKPT" "${DEPLOY_ARGS[@]}" \
    "${CMD[@]}" --duration "${WATCH_S:-15}" --viewer "$@"
fi

# Command box from deploy.yaml (twist_command): forward sweep up to the declared max.
read -r VX_LIST VY_LIST WZ_LIST < <("$PY" - "$DEPLOY" <<'PY'
import sys, yaml
tw = (yaml.safe_load(open(sys.argv[1])) or {}).get("twist_command", {}) if sys.argv[1] else {}
x0, x1 = tw.get("lin_vel_x", [-1.5, 3.0]); y0, y1 = tw.get("lin_vel_y", [-1.0, 1.0]); w0, w1 = tw.get("ang_vel_z", [-1.0, 1.0])
vx = sorted({round(v, 3) for v in [x0, x0 / 2, 0.0] + [float(v) for v in range(1, int(x1) + 1)] + [x1] if x0 <= v <= x1})
vy = sorted({round(v, 3) for v in (y0, y0 / 2, 0.0, y1 / 2, y1)}); wz = sorted({round(v, 3) for v in (w0, w0 / 2, 0.0, w1 / 2, w1)})
print(",".join(map(str, vx)), ",".join(map(str, vy)), ",".join(map(str, wz)))
PY
)
VIEW=()
[[ -n "${VIEWER:-}" ]] && { viewer_env; VIEW=(--viewer); }
echo "[eval] vx     : ${VX_LIST//,/ }"
echo "[eval] out    : $OUT"

# --- pass 1: the declared command box + zero-velocity pose sweeps, flat (infinite plane) ---
"$PY" scripts/eval_policy_dhav1w.py \
  --policy "$CKPT" \
  --terrain flat \
  --axes forward lateral yaw pose \
  --vx ${VX_LIST//,/ } \
  --vy ${VY_LIST//,/ } \
  --wz ${WZ_LIST//,/ } \
  --duration "$DURATION" --transient "$TRANSIENT" \
  --out "$OUT/flat" "${DEPLOY_ARGS[@]}" \
  "${VIEW[@]}" "$@"

# --- pass 2: terrain, reduced speed (bounded terrains cannot be driven fast and still measure them) ---
if [[ -n "${TERRAIN:-}" ]]; then
  "$PY" scripts/eval_policy_dhav1w.py \
    --policy "$CKPT" \
    --terrain all \
    --axes forward lateral yaw \
    --vx -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 \
    --vy -1.0 -0.5 0.0 0.5 1.0 \
    --wz -1.0 -0.5 0.0 0.5 1.0 \
    --duration 6 --transient 2.0 \
    --out "$OUT/terrain" "${DEPLOY_ARGS[@]}" \
    "${VIEW[@]}" "$@"
fi

echo
echo "[eval] figures:"
find "$OUT" -name "*.png" | sort | sed 's/^/  /'
echo "[eval] tables : $OUT/*/runs.csv, $OUT/*/summary.csv"
