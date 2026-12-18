#!/usr/bin/env bash
# Changelog 67: does a cluster run's newest checkpoint actually MOVE?
#
#   bash scripts/check_ckpt_moves.sh <bundle dir on B200> <run-name glob> [cmds...]
#   bash scripts/check_ckpt_moves.sh cnn20f param7_CNN20_17771
#
# Copies the newest model_N.pt (+ params/agent.yaml, deploy.yaml) from
# ~/Inter_IIT/<bundle>/logs/him_rsl_rl/mjlab/highspeed/phase1/*<run>/ on the B200,
# exports it to final.pt (scripts/export_final_fused.py) and runs one short
# evaluator sim per command on flat ground with the run's own motor law
# (deploy.yaml brake_law). Prints the mean body velocity for each command.
# Training logs can look healthy while the policy stands still (cl 67f); this is
# the direct check. Single sims, one at a time (light on the laptop CPU).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-$REPO/.venv/bin/python}"
BUNDLE="${1:?bundle dir under ~/Inter_IIT}"; RUN="${2:?run name glob}"; shift 2
CMDS=("$@")
[[ ${#CMDS[@]} -gt 0 ]] || CMDS=("0.8 0 0" "2.0 0 0" "4.0 0 0" "-0.8 0 0" "0 0.5 0" "0 0 0.5" "2.0 0 0.4")
WORK="${WORK:-/tmp/ckpt_moves_$RUN}"
mkdir -p "$WORK/params"

R="$(ssh -o BatchMode=yes B200 "ls -d ~/Inter_IIT/$BUNDLE/logs/him_rsl_rl/mjlab/highspeed/phase1/*$RUN | head -1")"
M="$(ssh -o BatchMode=yes B200 "ls $R/model_*.pt | sort -V | tail -1")"
echo "[moves] $RUN: $(basename "$M")"
scp -o BatchMode=yes -q "B200:$M" "$WORK/"
scp -o BatchMode=yes -q "B200:$R/params/agent.yaml" "B200:$R/params/deploy.yaml" "$WORK/params/"
CK="$WORK/$(basename "$M")"
"$PY" scripts/export_final_fused.py "$CK" --out "$WORK/export/final.pt" > "$WORK/export.log" 2>&1 \
  || { echo "[moves] export failed, see $WORK/export.log"; exit 1; }
for c in "${CMDS[@]}"; do
  out="$(MUJOCO_GL=egl timeout 300 "$PY" scripts/sim2sim_mujoco_dhav1w.py \
            --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
            --policy "$WORK/export/final.pt" --cmd-vel $c --duration 8 2>&1 || true)"
  # body-frame velocity and yaw rate, averaged over the periodic log lines after 4 s (steady state: a 0 -> 4 m/s launch takes ~4 s)
  stats="$(awk '/^ps=/ { if (match($0, /t=([0-9.]+)/, t) && t[1] + 0 >= 4.0 && match($0, /vel=\[([-0-9.]+),([-0-9.]+)\]/, v) && match($0, /yaw_rate=([-0-9.]+)/, w) && match($0, /h=([0-9.]+)/, h)) { n++; sx += v[1]; sy += v[2]; sw += w[1]; sh += h[1] } }
                END { if (n) printf "%6.2f %6.2f %6.2f %5.3f", sx/n, sy/n, sw/n, sh/n; else print "? ? ? ?" }' <<< "$out")"
  read -r vx vy wz hh <<< "$stats"
  fell="$(grep -qiE "fell|fall detected" <<< "$out" && echo "  FELL" || true)"
  printf "[moves]   cmd (%-12s) -> body v_x %6s  v_y %6s  yaw %6s rad/s  height %s%s\n" "$c" "$vx" "$vy" "$wz" "$hh" "$fell"
done
