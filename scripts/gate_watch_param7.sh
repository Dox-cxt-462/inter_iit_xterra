#!/usr/bin/env bash
# Changelog 65: gate param7 checkpoints as they appear (CPU, sequential).
#
#   bash scripts/gate_watch_param7.sh <fleet-stamp> [every-N-iterations]
#
# Every 10 minutes it looks for model_<N>.pt in the runs named
# param7_*_<stamp> whose N is a multiple of EVERY (default 1000) and that have
# no analysis/gate_param7/<run>/model_<N>/gate.json yet, and gates them with
# scripts/gate_param7.py (export with the command-rate limiter, launch posture,
# full scorecard on the organisers' motor). Summary: logs/param7_fleet/<stamp>/gates.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stamp="${1:?fleet stamp}"; every="${2:-1000}"
if [[ -z "${PY:-}" && -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
PY="${PY:-python}"
summary="logs/param7_fleet/$stamp/gates.txt"
while true; do
  for ck in $(ls -1 logs/him_rsl_rl/mjlab/highspeed/phase1/*param7_*_"$stamp"/model_*.pt 2>/dev/null | sort -V); do
    n="$(basename "$ck" .pt)"; n="${n#model_}"
    (( n > 0 && (n + 1) % every == 0 || n > 0 && n % every == 0 )) || continue
    run="$(basename "$(dirname "$ck")")"
    [[ -f "analysis/gate_param7/$run/model_$n/gate.json" ]] && continue
    echo "[watch] $(date +%H:%M) gating $ck"
    PY="$PY" "$PY" scripts/gate_param7.py "$ck" ${GATE_ARGS:-} | tail -3 | tee -a "$summary"
  done
  sleep 600
done
