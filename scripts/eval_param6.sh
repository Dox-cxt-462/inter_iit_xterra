#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -lt 1 || $# -gt 2 || ! -f "$1" ]]; then
  printf 'Usage: bash scripts/eval_param6.sh <checkpoint.pt> [output-directory]\n' >&2
  exit 2
fi
if [[ -z "${PY:-}" && -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
PY="${PY:-python}"
checkpoint="$1"
stem="$(basename "${checkpoint%.pt}")"
out="${2:-analysis/param6_scorecard/$(basename "$(dirname "$checkpoint")")/$stem}"
mkdir -p "$out/sprint"

"$PY" - "$checkpoint" <<'PY'
import math
import sys
sys.path.insert(0, "scripts")
from sim2sim_mujoco_dhav1w import _resolve_deploy_cfg

cfg = _resolve_deploy_cfg(sys.argv[1], None)
if not cfg:
    raise SystemExit("Missing checkpoint deploy.yaml")
actuators = cfg.get("actuator", {})
for index, name in enumerate(cfg["joint_names"]):
    if name.endswith("_wheel_joint"):
        continue
    knee = name.endswith("_calf_joint")
    parameters = (cfg["stiffness"][index], cfg["damping"][index],
                  cfg["effort_limit"][index], actuators["velocity_limit"][index],
                  actuators.get("brake_law", ["flat"] * len(cfg["joint_names"]))[index])
    saturation = actuators["saturation_effort"][index]
    if (parameters != (40., 1., 77.42 if knee else 38.71,
                       12.16765 if knee else 24.3353, "flipq")
        or actuators["kind"][index] != "dc_motor"
        or not math.isclose(saturation, 130.84 if knee else 65.42, rel_tol=3e-5)):
        raise SystemExit(f"{name}: expected a 40/1 checkpoint with measured flipq limits, got {parameters}")
PY
export XTERRA_EVAL_LEG_BRAKE=flipq
status=0
"$PY" scripts/eval_scorecard_dhav1w.py "$checkpoint" --long-slopes --stress --out "$out" || status=$?
if "$PY" scripts/sim2sim_mujoco_dhav1w.py --policy "$checkpoint" \
    --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --cmd-vel 9.5 0 0 --duration 10 --analyze --analyze-dir "$out/sprint" \
    --analyze-settle 3 --no-analyze-rewards --plot-format none >"$out/sprint/replay.log" 2>&1; then
  "$PY" scripts/stance_stats.py "$out/sprint" --param6-motor-targets --min-speed 7.48 || status=1
else
  tail -30 "$out/sprint/replay.log" >&2
  status=1
fi
exit "$status"
