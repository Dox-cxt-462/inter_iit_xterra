#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${PY:-}" && -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
export PY="${PY:-python}" FOREGROUND=1
export NUM_ENVS="${NUM_ENVS:-4096}" MAX_ITER="${MAX_ITER:-2400}"
export RUN_NAME="${RUN_NAME:-param6_flipq_$(date +%Y%m%d_%H%M%S)}"

export XTERRA_SPRINT_STAGE=param6 XTERRA_HISTORY=20 XTERRA_GAIT_CLOCK=0
export XTERRA_MOTOR=dyno XTERRA_LEG_BRAKE=flipq XTERRA_KP=40 XTERRA_KD=1
export XTERRA_DIAG_LEG_TORQUE=1 XTERRA_DIAG_KNEE_SPEED=1 XTERRA_DIAG_WHEEL_SPEED=1
export XTERRA_PD_DR=0 XTERRA_PD_RESCALE=1
export XTERRA_FIXED_ACTION_STD=0.30 XTERRA_STD_SCALE=1 XTERRA_ENTROPY=0
export XTERRA_PLANE_GROUND=1 XTERRA_FOOTBALL=1 XTERRA_LEAN=0
export XTERRA_SPEED_START=8.0 XTERRA_ATCAP_ENVS=0.40 XTERRA_SPEED_BONUS_WEIGHT=0.65
export XTERRA_LR="${XTERRA_LR:-1e-4}" XTERRA_DIAG_GAIT=0
export XTERRA_CEILING_WEIGHT=0 XTERRA_STANCE_CEIL_WEIGHT=0 XTERRA_THIGH_KNEE_PROPULSION=0
export XTERRA_KNEE_GUARD=0.35 XTERRA_SELFCOL_TERM=1
export XTERRA_MANISH_TERMS=1 XTERRA_CROSS_XY_WEIGHT=2.0
export XTERRA_START_NOSE_WEIGHT=2.5 XTERRA_START_NOSE_ALLOW=0.035 XTERRA_START_NOSE_SECS=3.5
export XTERRA_FRONT_TOUCHDOWN_BRAKE=0.6 XTERRA_LAUNCH_REAR_HEIGHT=0.6
export XTERRA_PLACE_RAMP_ITERS=1000 XTERRA_TILT_RELAX=0.70
export XTERRA_BRAKE_ENVS=0.2 XTERRA_BRAKE_WEIGHT=1.0 XTERRA_TURN_ENVS=0.10

checkpoint=param6/model_11099.pt
[[ -f "$checkpoint" ]] || { printf 'Missing %s\n' "$checkpoint" >&2; exit 1; }

if [[ "${1:-}" == --check-config ]]; then
  "$PY" - <<'PY'
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import dhav1w_highspeed_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_phase1_ppo_runner_cfg

cfg = dhav1w_highspeed_env_cfg()
actor = dhav1w_phase1_ppo_runner_cfg().actor
assert actor.history_length == 20
assert actor.distribution_cfg["std_range"] == (0.30, 0.30)
assert not actor.distribution_cfg["learn_std"]
hip, knee, wheel = cfg.scene.entities["robot"].articulation.actuators
assert (hip.stiffness, hip.damping, hip.effort_limit, hip.velocity_limit, hip.brake_law) == (
    40.0, 1.0, 38.71, 24.3353, "flipq")
assert (knee.stiffness, knee.damping, knee.effort_limit, knee.velocity_limit, knee.brake_law) == (
    40.0, 1.0, 77.42, 12.16765, "flipq")
assert (wheel.stiffness, wheel.damping, wheel.effort_limit, wheel.velocity_limit) == (0., 0.5, 14., 45.)
assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
twist = cfg.commands["twist"]
columns = tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
assert columns[twist.long_slope_column] == "long_slope"
assert columns[twist.lateral_stairs_column] == "stairs"
assert twist.atcap_straight and twist.train_reverse_stairs
assert cfg.episode_length_s == 24.0
assert "self_collision" in cfg.terminations and "leg_pd_gains" not in cfg.events
assert {"start_nose_dive", "front_touchdown_braking", "launch_rear_height",
        "long_slope_progress", "cross_axis_velocity", "stance_axle_placement"} <= cfg.rewards.keys()
for joint, expected in (("thigh", (0.60, 1.0)), ("calf", (0.70, 0.90))):
    term = cfg.rewards[f"sprint_stance_{joint}"]
    assert (term.params["band_lo"], term.params["band_hi"]) == expected
    assert len(term.params["asset_cfg"].joint_names) == 4
print("Param 6 configuration verified: 40/1, flipq, std 0.30, 24 s episodes, slopes and stairs.")
PY
  exit 0
fi

exec bash scripts/train_hs_dhav1w.sh --warm_start "$checkpoint" "$@"
