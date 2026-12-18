#!/usr/bin/env bash
# Changelog 65: start the param7 variants side by side, one per GPU (slice).
#
#   bash scripts/launch_param7_fleet.sh 0 1 2 3          # A B C D on GPUs 0..3
#   VARIANTS="A C" bash scripts/launch_param7_fleet.sh 0 1
#   bash scripts/launch_param7_fleet.sh MIG-aaaa MIG-bbbb MIG-cccc MIG-dddd   # MIG UUIDs
#   GATE_WATCH=1 bash scripts/launch_param7_fleet.sh 0 1 2 3   # also gate checkpoints on CPU
#
# Each argument is a CUDA_VISIBLE_DEVICES value; the run sees it as cuda:0.
# Variant i runs on device i. Logs: logs/param7_fleet/<stamp>/<variant>.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[[ $# -ge 1 ]] || { echo "usage: $0 <gpu> [<gpu> ...]   (one per variant)" >&2; exit 2; }
read -r -a variants <<<"${VARIANTS:-A B C D}"
devices=("$@")
(( ${#devices[@]} >= ${#variants[@]} )) || {
  echo "[fleet] ${#variants[@]} variants (${variants[*]}) need ${#variants[@]} devices, got ${#devices[@]}" >&2
  echo "[fleet] pass more devices or set VARIANTS, e.g. VARIANTS=\"A C\"" >&2; exit 2; }

stamp="$(date +%Y%m%d_%H%M%S)"
dir="logs/param7_fleet/$stamp"
mkdir -p "$dir"
for v in "${variants[@]}"; do
  VARIANT=$v bash scripts/train_param7.sh --check-config >/dev/null 2>"$dir/check_$v.err" || {
    echo "[fleet] variant $v failed --check-config:" >&2; tail -5 "$dir/check_$v.err" >&2; exit 1; }
done
echo "[fleet] config verified for: ${variants[*]}"

for i in "${!variants[@]}"; do
  v="${variants[$i]}"; dev="${devices[$i]}"
  run="param7_${v}_${stamp}"
  nohup setsid env CUDA_VISIBLE_DEVICES="$dev" DEVICE=cuda:0 VARIANT="$v" RUN_NAME="$run" \
    bash scripts/train_param7.sh >"$dir/$v.log" 2>&1 &
  echo "$v gpu=$dev pid=$! run=$run log=$dir/$v.log" | tee -a "$dir/fleet.txt"
done

if [[ "${GATE_WATCH:-0}" == 1 ]]; then
  nohup setsid bash scripts/gate_watch_param7.sh "$stamp" >"$dir/gate_watch.log" 2>&1 &
  echo "gate_watch pid=$! log=$dir/gate_watch.log" | tee -a "$dir/fleet.txt"
fi
echo "[fleet] follow: tail -f $dir/*.log    tensorboard --logdir logs/him_rsl_rl"
