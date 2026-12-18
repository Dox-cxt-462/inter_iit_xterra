#!/usr/bin/env bash
# Changelog 25/26 speed plan: train the experiments back to back, then score
# each one in the evaluator (flat dash + uneven-ground fall check + gait stats).
#
#   scripts/run_speed_plan.sh                    # A, B, C in the background
#   PLAN="B C" ITERS=3000 scripts/run_speed_plan.sh
#   FOREGROUND=1 scripts/run_speed_plan.sh       # watch it
#   EVAL_ONLY=1 PLAN="A" scripts/run_speed_plan.sh   # re-score finished runs
#
#   A  cl25         warm boba, full table + stance_dwell + thigh_stance_braking
#   B  clock        warm boba (zero-padded), + gait clock and gait_schedule
#   C  clock_lean   warm boba (zero-padded), clock, LEAN reward table
#   D  clock_lean_scratch   from scratch, clock + lean (long: ITERS_SCRATCH)
#
# Changelog 27 "find the wall" (warm boba, boba's own reward table, ITERS_DIAG).
# K/T/W lift ONE motor limit by 1.5x in training AND in the evaluator. They are
# measurements only -- NEVER submit them. G is a legal gait.
#   K  knee no-load speed x1.5
#   T  hip/thigh/knee torque x1.5
#   W  wheel no-load + top speed x1.5
#   G  bound gait clock (front pair, then rear pair), gait weight 2.0
#
# Changelog 28 torque anneal (same STAMP as the T run): T's gait still runs
# 6.76 m/s on the real limits, so walk the torque back to the real robot.
#   Q  torque x1.25, warm from T's last checkpoint, ITERS_DIAG/2 (test only)
#   R  REAL limits, warm from Q's last checkpoint, ITERS  -> submittable
#
# Changelog 29 PD gain sweep (real limits, warm from R's last checkpoint,
# ITERS_DIAG). Kp/Kd are the team's choice; the organisers keep the limits.
#   P80   Kp 80  Kd 1     P80D2  Kp 80 Kd 2     P100D2  Kp 100 Kd 2
#   (warm from R's last checkpoint, or PD_FROM=<ckpt>)
#
# Changelog 29 plane ground (default since cl 29), real limits, ITERS:
#   BASE  boba continued on the plane ground (what the ground fix alone gives)
#   TP    T's gait continued on the plane ground (T_FROM=<ckpt> to override)
#
# Results: analysis/speed_plan_<stamp>/summary.md, one folder per experiment
# (final.pt + deploy.yaml ready to copy into submission/ if it wins).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"

if [[ -z "${_SPEED_PLAN_CHILD:-}" && -z "${FOREGROUND:-}" ]]; then
  mkdir -p logs
  LOG="logs/speed_plan_$(date +%Y%m%d_%H%M%S).log"
  _SPEED_PLAN_CHILD=1 nohup setsid "$0" "$@" >"$LOG" 2>&1 &
  echo "[plan] running in the background, pid $!"
  echo "[plan] follow: tail -f $LOG"
  exit 0
fi

PLAN="${PLAN:-A B C}"
ITERS="${ITERS:-2500}"
ITERS_SCRATCH="${ITERS_SCRATCH:-12000}"
ITERS_DIAG="${ITERS_DIAG:-1500}"
DONOR="${DONOR:-boba/model_9999.pt}"
DONOR_CLOCK="${DONOR%.pt}_clock.pt"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M)}"
OUT="analysis/speed_plan_$STAMP"
SCENE_FLAT=xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml
SCENE_UNEVEN=xterra_loco/mjlab/assets/dhav1w/xmls/scene_uneven.xml
mkdir -p "$OUT"
echo "[plan] $(date)  plan: $PLAN  iters: $ITERS  donor: $DONOR  out: $OUT"

if [[ ! -f "$DONOR_CLOCK" ]]; then
  "$PY" scripts/expand_checkpoint_clock.py "$DONOR" "$DONOR_CLOCK" || exit 1
fi

run_name() { echo "plan_${STAMP}_$1"; }
last_ck() {  # last checkpoint of experiment <tag> in this STAMP
  local dir
  dir=$(find logs/him_rsl_rl -maxdepth 5 \( -type d -o -type l \) -name "*_$(run_name "$1")" | sort | tail -1)
  ls -v "$dir"/model_*.pt 2>/dev/null | tail -1
}

train() {  # train <tag> <iters> <warm-start or ""> <env assignments...>
  local tag=$1 iters=$2 warm=$3; shift 3
  local args=()
  [[ -n "$warm" ]] && args=(--warm_start "$warm")
  echo "[plan] $(date +%H:%M) train $tag ($iters it) env: $*"
  env XTERRA_SPEED_START="${XTERRA_SPEED_START:-9.5}" "$@" \
      FOREGROUND=1 MAX_ITER="$iters" RUN_NAME="$(run_name "$tag")" \
      scripts/train_hs_dhav1w.sh "${args[@]}" >"$OUT/$tag.train.log" 2>&1
  echo "[plan] $(date +%H:%M) train $tag exit $?"
}

evaluate() {  # evaluate <tag>   (diag env vars, if any, already exported)
  local tag=$1 dir ck d="$OUT/$tag"
  local SCENE_FLAT=$SCENE_FLAT SCENE_UNEVEN=$SCENE_UNEVEN
  if [[ -n "${XTERRA_DIAG_KNEE_SPEED:-}${XTERRA_DIAG_LEG_TORQUE:-}${XTERRA_DIAG_WHEEL_SPEED:-}" ]]; then
    "$PY" scripts/make_diag_xml.py flat uneven >/dev/null || return
    SCENE_FLAT=${SCENE_FLAT%.xml}_diag.xml SCENE_UNEVEN=${SCENE_UNEVEN%.xml}_diag.xml
  fi
  dir=$(find logs/him_rsl_rl -maxdepth 5 \( -type d -o -type l \) -name "*_$(run_name "$tag")" | sort | tail -1)
  ck=$(ls -v "$dir"/model_*.pt 2>/dev/null | tail -1)
  if [[ -z "$ck" ]]; then echo "| $tag | no checkpoint | | | | |" >>"$OUT/summary.md"; return; fi
  mkdir -p "$d"
  "$PY" scripts/export_final_fused.py "$ck" --out "$d/final.pt" >"$d/export.log" 2>&1 \
    || { echo "| $tag | export failed ($d/export.log) | | | | |" >>"$OUT/summary.md"; return; }
  "$PY" scripts/sim2sim_mujoco_dhav1w.py -m "$SCENE_FLAT" --policy "$d/final.pt" \
      --deploy-cfg "$d/deploy.yaml" --cmd-vel 9.5 0 0 --duration 12 \
      --analyze --analyze-dir "$d/flat" --analyze-settle 5 --no-analyze-rewards \
      --plot-format none >"$d/flat.log" 2>&1
  "$PY" scripts/sim2sim_mujoco_dhav1w.py -m "$SCENE_UNEVEN" --policy "$d/final.pt" \
      --deploy-cfg "$d/deploy.yaml" --cmd-vel 9.5 0 0 --duration 12 --no-csv \
      --plot-format none >"$d/uneven.log" 2>&1
  "$PY" scripts/stance_stats.py "$d/flat" >"$d/stance_stats.txt" 2>&1
  "$PY" scripts/mjlab/top_speed_math/stance_torque_thirds.py "$d/flat" >"$d/stance_torque.txt" 2>&1
  "$PY" scripts/mjlab/top_speed_math/swing_measure.py "$d/flat" >"$d/swing.txt" 2>&1
  "$PY" - "$tag" "$ck" "$d" >>"$OUT/summary.md" <<'EOF'
import re, sys
tag, ck, d = sys.argv[1:4]
def steady(log):
    v = [float(m.group(2)) for m in re.finditer(r"t=([0-9.]+) h=[0-9.]+ vel=\[([-0-9.]+),", open(log).read())
         if float(m.group(1)) > 5.0]
    return sum(v) / len(v) if v else float("nan")
def low(log):
    h = [float(x) for x in re.findall(r" h=([0-9.]+) ", open(log).read())]
    return min(h) if h else float("nan")
st = open(f"{d}/stance_stats.txt").read()
ms = re.findall(r"^(?:FL|FR|RL|RR)\s+[0-9.]+\s+([0-9]+)\s", st, re.M)
stance = "/".join(ms) if ms else "?"
print(f"| {tag} | {steady(f'{d}/flat.log'):.2f} | {steady(f'{d}/uneven.log'):.2f} | "
      f"{low(f'{d}/uneven.log'):.3f} | {stance} | `{ck}` |")
EOF
  echo "[plan] $(date +%H:%M) scored $tag: $(tail -1 "$OUT/summary.md")"
}

if [[ ! -s "$OUT/summary.md" ]]; then
  cat >"$OUT/summary.md" <<EOF
# Speed plan $STAMP (evaluator, 9.5 m/s command, steady = mean vx for t > 5 s)

boba/model_9999 reference: flat 6.33 m/s, stance 32/34/34/31 ms.
min base height on uneven ground well below ~0.25 m means it fell.

| exp | flat vx | uneven vx | uneven min height | stance ms FL/FR/RL/RR | checkpoint |
|---|---|---|---|---|---|
EOF
fi

NODWELL=(XTERRA_STANCE_DWELL=0 XTERRA_THIGH_BRAKE=0)
envs() {  # env assignments shared by training and scoring
  case $1 in
    A) echo XTERRA_GAIT_CLOCK=0 ;;
    B) echo XTERRA_GAIT_CLOCK=1 ;;
    C|D) echo XTERRA_GAIT_CLOCK=1 XTERRA_LEAN=1 ;;
    K) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_DIAG_KNEE_SPEED=1.5 ;;
    T) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_DIAG_LEG_TORQUE=1.5 ;;
    W) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_DIAG_WHEEL_SPEED=1.5 ;;
    G) echo XTERRA_GAIT_CLOCK=1 "${NODWELL[@]}" XTERRA_GAIT_KIND=bound XTERRA_GAIT_WEIGHT=2.0 ;;
    Q) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_DIAG_LEG_TORQUE=1.25 ;;
    R) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" ;;
    BASE|TP) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" ;;
    P80)    echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_KP=80 XTERRA_KD=1 ;;
    P80D2)  echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_KP=80 XTERRA_KD=2 ;;
    P100D2) echo XTERRA_GAIT_CLOCK=0 "${NODWELL[@]}" XTERRA_KP=100 XTERRA_KD=2 ;;
  esac
}

for tag in $PLAN; do
  read -r -a E <<<"$(envs "$tag")"
  if [[ ${#E[@]} -eq 0 ]]; then echo "[plan] unknown experiment $tag"; continue; fi
  if [[ -z "${EVAL_ONLY:-}" ]]; then
    case $tag in
      A)     train A "$ITERS" "$DONOR" "${E[@]}" ;;
      B|C)   train "$tag" "$ITERS" "$DONOR_CLOCK" "${E[@]}" ;;
      D)     train D "$ITERS_SCRATCH" "" "${E[@]}" XTERRA_SPEED_START= ;;
      K|T|W) train "$tag" "$ITERS_DIAG" "$DONOR" "${E[@]}" ;;
      G)     train G "$ITERS" "$DONOR_CLOCK" "${E[@]}" ;;
      Q)     train Q "$((ITERS_DIAG / 2))" "$(last_ck T)" "${E[@]}" ;;
      R)     train R "$ITERS" "$(last_ck Q)" "${E[@]}" ;;
      P*)    train "$tag" "$ITERS_DIAG" "${PD_FROM:-$(last_ck R)}" "${E[@]}" ;;
      BASE)  train BASE "$ITERS" "$DONOR" "${E[@]}" ;;
      TP)    train TP "$ITERS" "${T_FROM:-$(STAMP=20261119_wall last_ck T)}" "${E[@]}" ;;
    esac
  fi
  ( export "${E[@]}"; evaluate "$tag" )
done
echo "[plan] $(date) done"
cat "$OUT/summary.md"
