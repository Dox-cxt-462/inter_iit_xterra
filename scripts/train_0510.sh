#!/usr/bin/env bash
# Warm-start the 05:10 policy on the measured motor and train stance propulsion.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mode=propulsion
case "${1:-}" in
  front-touchdown|lateral-stairs|launch-support|speed|slope|check-speed) mode="$1"; shift ;;
esac
default_iterations=1200
if [[ "$mode" != propulsion ]]; then default_iterations=800; fi

if [[ -z "${PY:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
  else PY=python; fi
fi
export PY

check_speed() {
  local checkpoint="$1"
  local run_dir
  run_dir="$(dirname "$checkpoint")"
  if [[ ! -f "$run_dir/deploy.yaml" && ! -f "$run_dir/params/deploy.yaml" &&
        ! -f "$run_dir/../params/deploy.yaml" ]]; then
    echo "[sprint] missing deploy.yaml for $checkpoint" >&2
    return 1
  fi
  local out
  out="$(mktemp -d "${TMPDIR:-/tmp}/xterra-speed.XXXXXX")"
  echo "[sprint] replay in $out"
  XTERRA_EVAL_LEG_BRAKE=flipq "$PY" scripts/sim2sim_mujoco_dhav1w.py \
    --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --policy "$checkpoint" \
    --cmd-vel 9.5 0 0 --duration 10 --analyze --analyze-dir "$out" \
    --analyze-settle 3 --no-analyze-rewards --plot-format none >"$out/replay.log" 2>&1 || {
      tail -30 "$out/replay.log" >&2
      return 1
    }
  "$PY" scripts/stance_stats.py "$out" --min-motor-use 0.50 --min-speed 7.52
}

if [[ "$mode" == check-speed ]]; then
  [[ $# == 1 && -f "$1" ]] || { echo "Usage: $0 check-speed <training-checkpoint.pt>" >&2; exit 2; }
  check_speed "$1"
  exit
fi
export FOREGROUND=1
export NUM_ENVS="${NUM_ENVS:-4096}"
export MAX_ITER="${MAX_ITER:-$default_iterations}"
export RUN_NAME="${RUN_NAME:-${mode}_0510_$(date +%Y%m%d_%H%M%S)}"

export XTERRA_MOTOR=dyno XTERRA_LEG_BRAKE=flipq XTERRA_KP=100 XTERRA_KD=2
export XTERRA_PLANE_GROUND=1 XTERRA_FOOTBALL=1 XTERRA_PD_DR=0.2
export XTERRA_HISTORY=20 XTERRA_GAIT_CLOCK=0 XTERRA_GAIT_WEIGHT=0 XTERRA_DIAG_GAIT=0
export XTERRA_STANCE_DWELL=0 XTERRA_THIGH_BRAKE=0
export XTERRA_MANISH_TERMS=1 XTERRA_START_NOSE_WEIGHT=2.5 XTERRA_START_NOSE_ALLOW=0.035
export XTERRA_START_NOSE_SECS=3.5 XTERRA_STANCE_TARGET=0.41 XTERRA_CROUCH_DH=0.0305
export XTERRA_TILT_RELAX=0.9 XTERRA_ATCAP_ENVS=0.6 XTERRA_SPEED_BONUS_WEIGHT=0.9
export XTERRA_TURN_ENVS=0.10 XTERRA_TURN_POSTURE_WEIGHT=1.0 XTERRA_TURN_TRACK_WEIGHT=1.0
export XTERRA_BRAKE_ENVS=0.2 XTERRA_BRAKE_WEIGHT=1.0
export XTERRA_CEILING_WEIGHT=0 XTERRA_STANCE_CEIL_WEIGHT=0
export XTERRA_THIGH_KNEE_PROPULSION="${XTERRA_THIGH_KNEE_PROPULSION:-1.5}"
export XTERRA_KNEE_GUARD="${XTERRA_KNEE_GUARD:-0.5}"
export XTERRA_STAIRS="${XTERRA_STAIRS:-0.10}"
export XTERRA_SPEED_START="${XTERRA_SPEED_START:-8.0}"
export XTERRA_LR="${XTERRA_LR:-1e-4}"
export XTERRA_FRONT_TOUCHDOWN_BRAKE=0 XTERRA_LATERAL_STAIRS=0 XTERRA_LAUNCH_REAR_HEIGHT=0
checkpoint=new_flip/pipeline_20261130_0510/params/model_2999.pt
if [[ "$mode" == speed || "$mode" == slope ]]; then
  checkpoint=new_flip/please/model_799.pt
  export XTERRA_SPRINT_STAGE="$mode" XTERRA_FIXED_ACTION_STD=0.28 XTERRA_ENTROPY=0
  export XTERRA_THIGH_KNEE_PROPULSION=0 XTERRA_KNEE_GUARD=0.2
  export XTERRA_FRONT_TOUCHDOWN_BRAKE=1 XTERRA_SPEED_START=9.5
  export XTERRA_SELFCOL_TERM=1
  if [[ "$mode" == speed ]]; then
    export XTERRA_STANCE_CEIL_WEIGHT=1.5 XTERRA_STANCE_CEIL_LO=0.50 XTERRA_STANCE_CEIL_HI=1
    joint_names=()
    for leg in FL FR RL RR; do
      for motor in hip thigh calf wheel; do joint_names+=("${leg}_${motor}_joint"); done
    done
    export XTERRA_STANCE_CEIL_JOINTS="$(IFS=,; echo "${joint_names[*]}")"
  elif [[ "${1:-}" != --check-config ]]; then
    [[ -f "${1:-}" ]] || { echo "Usage: $0 slope <speed-checkpoint.pt>" >&2; exit 2; }
    checkpoint="$1"
    shift
    check_speed "$checkpoint"
  fi
elif [[ "$mode" != propulsion ]]; then
  # Match the 05:10 speed recipe so each pilot changes one target.
  export XTERRA_THIGH_KNEE_PROPULSION=0 XTERRA_KNEE_GUARD=0
  export XTERRA_CEILING_WEIGHT=0.5 XTERRA_SPEED_START=9.5 XTERRA_STAIRS=0
  if [[ "$mode" == lateral-stairs ]]; then
    export XTERRA_STAIRS=0.10 XTERRA_LATERAL_STAIRS=1
  else
    export XTERRA_FRONT_TOUCHDOWN_BRAKE=1.0
    if [[ "$mode" == launch-support ]]; then
      checkpoint=new_flip/please/model_799.pt
      export XTERRA_LAUNCH_REAR_HEIGHT=0.8
    fi
  fi
fi

[[ -f "$checkpoint" ]] || { echo "Missing warm-start checkpoint $checkpoint" >&2; exit 1; }

"$PY" - "$mode" <<'PY'
import sys

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import LEG_BRAKE_LAW
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import dhav1w_highspeed_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_phase1_ppo_runner_cfg

mode = sys.argv[1]
cfg = dhav1w_highspeed_env_cfg()
propulsion = cfg.rewards.get("thigh_knee_propulsion")
knee = cfg.rewards["calf_velocity_reserve"]
stairs = cfg.scene.terrain.terrain_generator.sub_terrains.get("stairs")
touchdown = cfg.rewards.get("front_touchdown_braking")
launch_height = cfg.rewards.get("launch_rear_height")
if LEG_BRAKE_LAW != "flipq":
    raise SystemExit("Expected flipq braking.")
if mode in ("speed", "slope"):
    std = dhav1w_phase1_ppo_runner_cfg().actor.distribution_cfg
    assert std["std_range"] == (0.28, 0.28) and not std["learn_std"]
    terrain = cfg.scene.terrain.terrain_generator.sub_terrains
    assert "self_collision" in cfg.terminations and touchdown is not None
    if mode == "speed":
        target = cfg.rewards["motor_ceiling_stance"].params
        assert len(target["asset_cfg"].joint_names) == 16 and target["sprint_use"]
        assert (target["band_lo"], target["band_hi"]) == (0.50, 1.0)
        assert tuple(terrain) == ("flat", "mild_rough")
        print("[0510] speed: std 0.28, all 16 motors, 50% loaded-stance target")
    else:
        ramp_column = cfg.commands["twist"].long_slope_column
        assert tuple(terrain)[ramp_column] == "long_slope"
        assert "long_slope_progress" in cfg.rewards and "motor_ceiling_stance" not in cfg.rewards
        print("[0510] slope: std 0.28, long ramps, lateral stairs and self-contact termination")
elif mode == "propulsion":
    if propulsion is None or knee.weight >= 0 or "relax" in knee.params or stairs is None:
        raise SystemExit("Expected propulsion, sprint knee guard and stairs.")
    joints = propulsion.params["asset_cfg"].joint_names
    if len(joints) != 8:
        raise SystemExit("Expected four thigh joints and four calf joints.")
    print(f"[0510] propulsion {propulsion.weight}, knee guard {knee.weight}, stairs {stairs.proportion:.0%}")
    print(f"[0510] propulsion joints {', '.join(joints)}")
elif mode in ("front-touchdown", "launch-support"):
    if touchdown is None or propulsion is not None or stairs is not None:
        raise SystemExit("Expected the front touchdown penalty on the original terrain mix.")
    print(f"[0510] front touchdown braking weight {touchdown.weight}")
    if mode == "launch-support":
        if launch_height is None or launch_height.params["asset_cfg"].body_names != ("RL_hip_link", "RR_hip_link"):
            raise SystemExit("Expected the launch clearance penalty on both rear hips.")
        print(f"[0510] launch rear-height weight {launch_height.weight}")
else:
    if (stairs is None or cfg.commands["twist"].lateral_stairs_column is None
            or propulsion is not None or touchdown is not None):
        raise SystemExit("Expected the lateral stair terrain and commands.")
    print(f"[0510] lateral stairs {stairs.proportion:.0%}, rise {stairs.step_height:g} m, "
          f"tread {stairs.step_width:g} m, commands ±1 m/s")
PY

if [[ "${1:-}" == --check-config ]]; then
  exit 0
fi
exec bash scripts/train_hs_dhav1w.sh --warm_start "$checkpoint" "$@"
