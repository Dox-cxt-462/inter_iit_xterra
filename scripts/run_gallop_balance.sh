#!/usr/bin/env bash
# Changelog 34, step 1: can the robot BALANCE the fast gallop on its own?
#
#   scripts/run_gallop_balance.sh              # full run (CPU only, ~2-5 h, see below)
#   SMOKE=1 scripts/run_gallop_balance.sh      # 1-2 min install / crash check
#   START=A scripts/run_gallop_balance.sh      # start from gallop A instead of B
#
# The cl-33 gallops (8.2 / 8.4 m/s) were found with a virtual hand holding the
# trunk level ("assist"). This takes that hand away step by step
# (100 -> 30 -> 10 -> 0 N.m/rad) while CMA-ES tunes the gait AND a richer set
# of balance feedback gains (--balance rich). Every stage starts from the
# previous one. From the assist-30 stage on, each candidate is scored on 3
# variants (nominal, Kp/Kd -10 % with a trunk kick, +10 % with the opposite
# kick), so a gait that only survives one perfect start does not win.
#
# Pure CPU MuJoCo (same physics as the evaluator): the GPU is NOT used. Time
# scales with the number of CPU cores (WORKERS, default = cores SLURM gave the
# job, else nproc).
#
# Result: analysis/gallop_balance_<stamp>/ with one json per stage, the
# final table, a 12 s replay of all 5 variants, and gallop_balanced_ref.json
# (reference table for training). Decision rule (changelog 34):
#   stage a0 holds >= 7.8 m/s, 0 falls, review limits met  -> go to step 2
#   stage a0 < 7.3 m/s or keeps falling                     -> drop the gallop
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
if [[ -z "${PY:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
"$PY" -c "import cma" 2>/dev/null || { echo "installing cma"; "$PY" -m pip install -q cma || exit 1; }

WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M)}"
OUT="analysis/gallop_balance_${STAMP}"
mkdir -p "$OUT"
case "${START:-B}" in
  A) INIT=xterra_loco/mjlab/assets/dhav1w/gaits/gallop_params.json ;;
  *) INIT=xterra_loco/mjlab/assets/dhav1w/gaits/gallop_fast_params.json ;;
esac
export XTERRA_GAIT_HARMONICS=3 XTERRA_GAIT_BALANCE=rich XTERRA_KP=100 XTERRA_KD=2
POP="${POPSIZE:-32}"
# stage: name assist generations robust-variants
STAGES=("a100 100 80 1" "a30 30 80 3" "a10 10 80 3" "a0 0 150 3")
if [[ -n "${SMOKE:-}" ]]; then STAGES=("a30 30 2 1" "a0 0 2 3"); POP=8; fi

echo "[gallop] python $PY | workers $WORKERS | popsize $POP | start $INIT | out $OUT" | tee "$OUT/run.log"
T0=$(date +%s)
for st in "${STAGES[@]}"; do
  read -r name assist gens robust <<<"$st"
  echo "[gallop] ===== stage $name: assist $assist, $gens generations, $robust variant(s)  ($(( ($(date +%s) - T0) / 60 )) min so far)" | tee -a "$OUT/run.log"
  "$PY" scripts/gait_opt.py --gait free --balance rich --init "$INIT" \
      --assist "$assist" --robust "$robust" --gens "$gens" --popsize "$POP" \
      --workers "$WORKERS" --v0 7.0 --duration 6 --t-measure 2.5 --sigma 0.08 \
      --out "$OUT" --name "$name" 2>&1 | tee -a "$OUT/run.log"
  [[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "[gallop] stage $name FAILED" | tee -a "$OUT/run.log"; exit 1; }
  INIT="$OUT/$name.json"
done

echo "[gallop] ===== final check: 12 s, all 5 variants" | tee -a "$OUT/run.log"
"$PY" scripts/gait_opt.py --replay "$INIT" --robust 5 --duration 12 2>&1 | tee "$OUT/final_check.txt"
"$PY" scripts/gait_opt.py --replay "$INIT" --export-ref "$OUT/gallop_balanced_ref.json" 2>&1 | tee -a "$OUT/run.log"
echo "[gallop] done in $(( ($(date +%s) - T0) / 60 )) min. Send me: $OUT (run.log, final_check.txt, *.json)" | tee -a "$OUT/run.log"
