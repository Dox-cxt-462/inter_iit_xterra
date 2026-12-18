"""Evaluate one DHAV-1W (wheeled) policy in MuJoCo across command sweeps and terrains.

Runs forward / lateral / yaw velocity sweeps (plus base-pose sweeps for pose-command
policies) on flat, uneven and stairs terrain, or the opt-in ``drop`` cliff, with the
same controller and ``deploy.yaml`` contract as the sim2sim driver. Takes a ``.pt``
checkpoint; writes ``runs.csv`` and terrain-averaged plots to
``analysis/dhav1w_benchmarked/<run>/<checkpoint>/`` (or ``--out``)::

    python scripts/eval_policy_dhav1w.py --policy runA/model_9999.pt --terrain all
    python scripts/eval_policy_dhav1w.py --policy runA/model_9999.pt \\
        --terrain stairs --stair-height 0.12 --axes forward --duration 8
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # headless: save figures, never show

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

# Reuse the driver's loaders + constants so policy loading / obs / control match.
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _actuator import ActuatorModel, add_actuator_args  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from _pose_frame import normalize_pose_command  # noqa: E402
from _hud import VelocityHud, add_hud_args  # noqa: E402

G = 9.81
NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]
SIGMA_LIN = 0.5   # exp-kernel std for the lin-vel tracking score (reported alongside RMSE)
SIGMA_YAW = 0.5   # exp-kernel std for the yaw tracking score


# --------------------------------------------------------------------------- #
# Per-policy runtime (everything needed to roll a policy out, loaded once).
# --------------------------------------------------------------------------- #
@dataclass
class PolicyRuntime:
    label: str
    kind: str                       # 'mlp' | 'jit'
    policy: object = None           # the torch module
    num_one_step_obs: int = 0
    num_obs_history: int = 0
    per_joint_scale: np.ndarray = None
    per_joint_kind: list = field(default_factory=list)
    target_lo: np.ndarray = None
    target_hi: np.ndarray = None
    action_to_joint: np.ndarray = None
    kp: np.ndarray = None
    kd: np.ndarray = None
    effort: np.ndarray = None
    # DC-motor torque-speed law (or a flat cap under --actuator-model ideal).
    # Training clips every joint with mjlab's DcMotorActuator, so a flat
    # magnitude cap would hand the policy torque the motor cannot make at speed.
    actuator: ActuatorModel = None
    ang_vel_scale: float = drv.ANG_VEL_SCALE
    joint_vel_scale: float = drv.JOINT_VEL_SCALE
    default_joint_pos: np.ndarray = None
    spawn_z: float = 0.42
    spawn_yaw: float = 0.0          # spawn heading about world-z [rad]
    # 6-D-command policies (60-d one-step obs): the base-pose command
    # (height, pitch, roll) held constant for the whole battery.
    has_pose_cmd: bool = False
    cmd_pose: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    # Per-term raw clips from deploy.yaml, applied BEFORE the term scale
    # (training obs-manager order: func -> noise -> clip -> scale).
    term_clips: dict = field(default_factory=dict)
    # Schema v2 defines the full per-term clip contract and no global
    # post-scale clip; the ±100 clamp is legacy-only.
    is_v2: bool = False
    # Raw policy-output clamp used in training (mjlab clip_actions). None on a
    # legacy descriptor = feed the unclipped output back.
    raw_action_clip: float | None = None
    # Both trainers seed the obs history with the first live frame on reset.
    backfill_history: bool = True
    policy_dt: float = drv.POLICY_DT
    legacy_jvel_perm: np.ndarray = None
    # Normalized pose_command block from deploy.yaml (nominal_height + the
    # trained height/pitch/roll ranges); None on pre-v2 descriptors.
    pose_meta: dict | None = None
    # How the stacked history is laid out in the policy input vector:
    # 'term_major_oldest_first' (stock mjlab actor) or
    # 'step_major_newest_first' (legacy HIM / IsaacLab export). From
    # deploy.yaml; a wrong value is silent, not an error.
    history_layout: str = drv.LAYOUT_STEP_MAJOR


# Lower bound of the height sweep, as a DEVIATION from nominal_height [m]:
# -0.30 = 30 cm below the nominal stance. It replaces the descriptor's
# height_range[0], so every policy is swept to the same crouch.
HEIGHT_MIN = -0.30


def build_runtime(
    label: str,
    policy_path: str,
    deploy_override: str | None,
    legacy: bool,
    cmd_pose: list[float] | None = None,
    height_min: float | None = HEIGHT_MIN,
    actuator_args=None,
) -> PolicyRuntime:
    """Resolve every per-policy config + load the policy (mirrors driver setup).

    Action layout, per-joint gains, obs scales and per-term clips, the
    raw-action clamp, the history-backfill flag and the 57-vs-60-d command
    layout all come from ``deploy.yaml``, read the way
    :func:`sim2sim_mujoco_dhav1w.main` reads it.
    """
    deploy_cfg = drv._resolve_deploy_cfg(policy_path, deploy_override)
    legacy_jvel_perm = drv._detect_legacy_jvel_split(policy_path, deploy_cfg)

    default_joint_pos = (
        np.asarray(deploy_cfg.get("default_joint_pos", drv.DEFAULT_JOINT_POS), dtype=np.float32)
        if deploy_cfg else drv.DEFAULT_JOINT_POS.copy()
    )
    if default_joint_pos.shape[0] != NUM_JOINTS:
        raise ValueError(
            f"deploy.yaml default_joint_pos has length {default_joint_pos.shape[0]}; "
            f"expected {NUM_JOINTS} for DHAV-1W."
        )
    deploy_joint_names = deploy_cfg.get("joint_names") if deploy_cfg else None
    if deploy_joint_names and list(deploy_joint_names) != drv.POLICY_JOINT_NAMES:
        raise ValueError(
            "deploy.yaml joint_names disagrees with sim2sim POLICY_JOINT_NAMES.\n"
            f"  expected: {drv.POLICY_JOINT_NAMES}\n"
            f"  got:      {list(deploy_joint_names)}"
        )

    layout = drv._resolve_action_layout(deploy_cfg)
    kp, kd, effort = drv._per_joint_gains_from_deploy(
        deploy_cfg, layout["per_joint_kind"], NUM_JOINTS
    )
    actuator = ActuatorModel(
        drv.POLICY_JOINT_NAMES, effort, deploy_cfg, actuator_args
    )
    print(actuator.describe())

    obs_scales, obs_order, term_clips = drv._parse_obs_terms(deploy_cfg)
    # None = no yaml (decide from checkpoint dims); True/False = authoritative.
    yaml_has_pose_cmd = ("pose_commands" in obs_order) if obs_order else None
    if obs_scales:
        ang_vel_scale = float(obs_scales.get("base_ang_vel", drv.ANG_VEL_SCALE))
        joint_vel_scale = float(obs_scales.get("joint_vel_rel", drv.JOINT_VEL_SCALE))
    else:
        print("[WARN] deploy.yaml has no 'observations' block — using hard-coded "
              f"ANG_VEL_SCALE={drv.ANG_VEL_SCALE}, JOINT_VEL_SCALE={drv.JOINT_VEL_SCALE} "
              "(legacy policy?).")
        ang_vel_scale = drv.ANG_VEL_SCALE
        joint_vel_scale = drv.JOINT_VEL_SCALE

    schema_version = deploy_cfg.get("schema_version") if deploy_cfg else None
    if deploy_cfg and schema_version not in (None, 2):
        raise ValueError(
            f"deploy.yaml schema_version={schema_version!r} is not supported by "
            "this evaluation harness (known: 2 and legacy)."
        )
    is_v2 = bool(deploy_cfg) and schema_version == 2

    raw_action_clip = deploy_cfg.get("raw_action_clip") if deploy_cfg else None
    if raw_action_clip is not None:
        raw_action_clip = float(raw_action_clip)
        print(f"[INFO] Raw action clip: ±{raw_action_clip:g} (training wrapper contract)")
    backfill_history = bool(deploy_cfg.get("history_backfill_first_frame", True)) \
        if deploy_cfg else True

    policy_dt = float(deploy_cfg.get("policy_dt", drv.POLICY_DT)) if deploy_cfg else drv.POLICY_DT
    spawn_z = float(deploy_cfg["init_pos_z"]) if (deploy_cfg and "init_pos_z" in deploy_cfg) else 0.42

    rt = PolicyRuntime(
        label=label, kind="", per_joint_scale=layout["per_joint_scale"],
        per_joint_kind=layout["per_joint_kind"], target_lo=layout["per_joint_target_lo"],
        target_hi=layout["per_joint_target_hi"], action_to_joint=layout["action_to_joint"],
        kp=kp, kd=kd, effort=effort, actuator=actuator,
        ang_vel_scale=ang_vel_scale, joint_vel_scale=joint_vel_scale,
        default_joint_pos=default_joint_pos, spawn_z=spawn_z, policy_dt=policy_dt,
        legacy_jvel_perm=legacy_jvel_perm, term_clips=term_clips, is_v2=is_v2,
        raw_action_clip=raw_action_clip, backfill_history=backfill_history,
        history_layout=drv.resolve_history_layout(deploy_cfg),
    )
    print(f"[INFO] {label}: policy history layout: {rt.history_layout}")

    ext = os.path.splitext(policy_path)[1].lower()
    if ext != ".pt":
        raise ValueError(
            f"Unsupported policy format {ext!r} for {policy_path}; "
            "expected a .pt checkpoint."
        )
    kind, policy, n1, hist = drv._build_torch_policy(
        policy_path, legacy=legacy, deploy_cfg=deploy_cfg)
    rt.kind = kind
    rt.policy = policy
    rt.num_one_step_obs = n1
    rt.num_obs_history = hist * n1

    # Resolve the command layout from the (possibly checkpoint-inferred)
    # one-step obs width and cross-check it against deploy.yaml.
    if rt.num_one_step_obs == drv.NUM_ONE_STEP_OBS_POSE:
        rt.has_pose_cmd = True
    elif rt.num_one_step_obs == drv.NUM_ONE_STEP_OBS:
        rt.has_pose_cmd = False
    else:
        raise ValueError(
            f"Checkpoint one-step obs width {rt.num_one_step_obs} matches neither the "
            f"{drv.NUM_ONE_STEP_OBS}-d nor the pose-command {drv.NUM_ONE_STEP_OBS_POSE}-d "
            "dhav1w layout — this harness doesn't know how to build its obs."
        )
    if yaml_has_pose_cmd is not None and yaml_has_pose_cmd != rt.has_pose_cmd:
        raise ValueError(
            f"deploy.yaml says pose_commands={'present' if yaml_has_pose_cmd else 'absent'} "
            f"but the checkpoint's one-step obs width is {rt.num_one_step_obs} — layout "
            "mismatch between the descriptor and the policy weights."
        )

    # Pose command in the frame the policy observes: height is a DEVIATION from
    # the descriptor's nominal_height, so the nominal command (and the default)
    # is all zeros. An explicit --cmd-pose is clamped into the trained ranges.
    try:
        pose_meta = normalize_pose_command(
            deploy_cfg.get("pose_command") if deploy_cfg else None
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if pose_meta and height_min is not None:
        trained_lo = pose_meta["height_range"][0]
        if height_min < trained_lo:
            print(f"[WARN] height minimum {height_min:g} m is below the trained "
                  f"{trained_lo:g} m; the lowest height commands extrapolate.")
        pose_meta["height_range"][0] = float(height_min)
    rt.pose_meta = pose_meta
    cmd_pose_list = (
        [float(v) for v in cmd_pose] if cmd_pose is not None else [0.0, 0.0, 0.0]
    )
    if pose_meta:
        for k, (rng_key, lbl) in enumerate(
            [("height_range", "height"), ("pitch_range", "pitch"), ("roll_range", "roll")]
        ):
            lo, hi = pose_meta[rng_key]
            if not (lo <= cmd_pose_list[k] <= hi):
                clamped = float(np.clip(cmd_pose_list[k], lo, hi))
                print(f"[WARN] --cmd-pose {lbl}={cmd_pose_list[k]:g} outside the trained "
                      f"range [{lo:g}, {hi:g}]; clamping to {clamped:g}.")
                cmd_pose_list[k] = clamped
    rt.cmd_pose = np.asarray(cmd_pose_list, dtype=np.float32)
    if rt.has_pose_cmd:
        nom_h = float((pose_meta or {}).get("nominal_height", float("nan")))
        print("[INFO] 6-D command policy: pose command (height, pitch, roll) = "
              f"({cmd_pose_list[0]:+.2f} m from nominal → "
              f"{nom_h + cmd_pose_list[0]:.2f} m absolute, "
              f"{cmd_pose_list[1]:.2f} rad, {cmd_pose_list[2]:.2f} rad) "
              "— held constant across the battery.")
        if pose_meta is None:
            print("[WARN] deploy.yaml has no pose_command metadata (pre-v2 descriptor); "
                  "pose ranges are unvalidated.")
    elif cmd_pose is not None:
        print("[INFO] --cmd-pose ignored: 57-d policy has no pose command input.")
    return rt


# --------------------------------------------------------------------------- #
# Model indexing (depends only on the terrain's model, recomputed per terrain).
# --------------------------------------------------------------------------- #
@dataclass
class ModelIndex:
    qpos_idx: list
    dof_idx: list
    act_idx: list
    base_id: int
    floating_base_qadr: int
    wheel_radius: float
    mass: float


def index_model(model) -> ModelIndex:
    qpos_idx, dof_idx, act_idx = [], [], []
    for jn, an in zip(drv.POLICY_JOINT_NAMES, drv.POLICY_ACT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise RuntimeError(f"Joint {jn!r} not in scene MJCF.")
        qpos_idx.append(model.jnt_qposadr[jid])
        dof_idx.append(model.jnt_dofadr[jid])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        if aid < 0:
            raise RuntimeError(f"Actuator {an!r} not in scene MJCF.")
        act_idx.append(aid)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, drv.FOOT_GEOM_NAMES[0])
    wheel_radius = float(model.geom_size[gid][0]) if gid >= 0 else 0.0
    return ModelIndex(
        qpos_idx=qpos_idx, dof_idx=dof_idx, act_idx=act_idx, base_id=base_id,
        floating_base_qadr=int(model.jnt_qposadr[bjid]), wheel_radius=wheel_radius,
        mass=float(mujoco.mj_getTotalmass(model)),
    )


# --------------------------------------------------------------------------- #
# Rollout: one policy, one command, fixed duration. Returns logged time series.
# --------------------------------------------------------------------------- #
def rollout(model, data, rt: PolicyRuntime, idx: ModelIndex, cmd_vel, duration: float,
            viewer=None, probe: ContactProbe | None = None, cmd_pose=None,
            spawn_dz: float = 0.0, hud: VelocityHud | None = None,
            cmd_changes=()) -> dict:
    """Roll one command out for ``duration`` s and return the logged time series.

    ``viewer``: a live MuJoCo passive viewer; the rollout is synced to it once
    per policy tick and paced to wall-clock real time.

    ``probe`` samples per-wheel ground reaction forces. Impact peaks last a
    single physics tick, so the probe is read after every ``mj_step`` and
    reduced per policy tick: ``grf_total`` is the tick-mean of the summed
    normal force, ``grf_foot_max`` the tick-max of the largest single-wheel
    normal force.

    ``cmd_pose`` overrides the battery-wide ``rt.cmd_pose`` for this rollout
    (the pose-axis sweeps); None keeps the runtime default.

    ``spawn_dz`` raises the spawn by the height of the surface the robot starts
    on: ``drop`` spawns on a deck ``drop_height`` above z=0, 0 for every
    flat-start terrain.

    ``cmd_changes`` supplies ordered (elapsed seconds, velocity command) switches.
    Each new command takes effect on the first policy tick at or after its time.
    """
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(duration / sim_dt)
    cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
    changes = iter(cmd_changes)
    change = next(changes, None)
    if hud is not None:
        hud.reset()
    # A stateful policy (deploy.yaml ``policy_state``, e.g. the default export
    # that keeps its 20-frame history inside final.pt) must start every rollout
    # from an empty memory: the scorecard reuses ONE policy object for all
    # its rollouts. Stateless policies export a no-op ``reset``.
    _policy_reset = getattr(rt.policy, "reset", None)
    if callable(_policy_reset):
        _policy_reset()
    # Hoisted for the physics-rate torque law: position-controlled joints get a
    # PD term, velocity-controlled (wheel) joints a damping term.
    pos_mask = np.array(
        [k == "position" for k in rt.per_joint_kind], dtype=bool
    )
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    pose_cmd = (rt.cmd_pose if cmd_pose is None
                else np.asarray(cmd_pose, dtype=np.float32))

    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z + spawn_dz
    # Spawn heading (yaw about world-z). The velocity command is body-frame, so
    # rotating the spawn aims a command at a world-fixed terrain feature
    # (yaw=180° → a backward -vx command climbs the +x stairs in reverse).
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = float(np.cos(0.5 * rt.spawn_yaw))   # quat w
    data.qpos[qadr + 4] = 0.0                                  # quat x
    data.qpos[qadr + 5] = 0.0                                  # quat y
    data.qpos[qadr + 6] = float(np.sin(0.5 * rt.spawn_yaw))    # quat z
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    # False until the first post-reset frame: that frame is replicated into
    # every history slot (both trainers' reset semantics), not shifted into
    # zeros the policy never saw in training.
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets

    log = {k: [] for k in (
        "t", "vx", "vy", "yaw", "px", "py", "pz", "gx", "gy", "gz",
        "power", "wheel_speed", "wheel_slip", "leg_tau_abs", "wheel_tau_abs",
        "grf_total", "grf_foot_max",
    )}
    tau_hist, act_hist, grf_foot_hist = [], [], []
    command_hist = []
    # Physics-rate accumulators for the current policy-tick window.
    grf_win_total: list[float] = []
    grf_win_foot_max: list[float] = []
    grf_win_foot_sum = np.zeros(probe.n if probe is not None else 0)

    if rt.kind in ("mlp", "jit"):
        import torch

    wall_start = time.perf_counter()
    sim_anchor = data.time
    step = 0
    while step < max_steps:
        if step % decimation == 0:
            while change is not None and data.time - sim_anchor + 1e-9 >= change[0]:
                cmd_vel = np.asarray(change[1], dtype=np.float32)
                change = next(changes, None)
            command_hist.append(cmd_vel)
            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)

            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            # Per-term processing mirrors the training obs manager:
            # raw -> clip (per-term, from deploy.yaml) -> scale.
            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            # Single-step obs in the trained term order (pose_cmd appended LAST
            # for 6-D-command policies — 57/60-d).
            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                _term("projected_gravity", proj_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed and rt.backfill_history:
                # Every slot holds the first live frame, not zeros.
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([
                    current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs],
                ])
            history_primed = True
            if not rt.is_v2:
                # Legacy-only global clip; schema v2 defines per-term clips
                # (already applied above) and no post-scale global clip.
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            # `obs_history` stays step-major/newest-first; the NET gets the
            # layout deploy.yaml says it was trained on (term-major for the
            # stock mjlab actor — see drv.term_major_from_step_major).
            net_in = drv._policy_input(
                obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                if rt.kind == "mlp":
                    a = rt.policy.act_inference(obs_t)
                else:  # jit
                    a = rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            # mjlab's RslRlVecEnvWrapper clamps the policy output to
            # ±clip_actions BEFORE env.step, so in training both the stored
            # last_action obs and the applied targets saw the clamped value.
            # None (legacy descriptor) = unclipped.
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()

            for a in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            ctrl_targets = targets

            tau_des = np.where(
                pos_mask,
                rt.kp * (targets - jpos) + rt.kd * (-jvel),
                rt.kd * (targets - jvel),
            )
            tau = rt.actuator.clip(tau_des, jvel)[0].astype(np.float32)

            wheel_speed = np.abs(jvel[WHEEL_COLS])
            wheel_surf = jvel[WHEEL_COLS] * idx.wheel_radius
            log["t"].append(float(data.time))
            log["vx"].append(float(lin_vel[0])); log["vy"].append(float(lin_vel[1]))
            log["yaw"].append(float(ang_vel[2]))
            log["px"].append(float(data.xpos[idx.base_id][0]))
            log["py"].append(float(data.xpos[idx.base_id][1]))
            log["pz"].append(float(data.xpos[idx.base_id][2]))
            log["gx"].append(float(proj_grav[0])); log["gy"].append(float(proj_grav[1]))
            log["gz"].append(float(proj_grav[2]))
            log["power"].append(float(np.sum(np.abs(tau * jvel))))
            log["wheel_speed"].append(float(wheel_speed.mean()))
            log["wheel_slip"].append(float(np.mean(np.abs(wheel_surf - lin_vel[0]))))
            log["leg_tau_abs"].append(float(np.abs(tau[LEG_COLS]).mean()))
            log["wheel_tau_abs"].append(float(np.abs(tau[WHEEL_COLS]).mean()))
            tau_hist.append(tau.copy()); act_hist.append(actions.copy())
            if probe is not None:
                if grf_win_total:
                    # Reduce the physics-rate window since the last tick.
                    log["grf_total"].append(float(np.mean(grf_win_total)))
                    log["grf_foot_max"].append(float(np.max(grf_win_foot_max)))
                    grf_foot_hist.append(grf_win_foot_sum / len(grf_win_total))
                    grf_win_total.clear(); grf_win_foot_max.clear()
                    grf_win_foot_sum = np.zeros(probe.n)
                else:
                    # First tick after reset: mj_forward has already solved the
                    # constraints, so a direct read is valid.
                    normal, _, _ = probe.read(model, data)
                    log["grf_total"].append(float(normal.sum()))
                    log["grf_foot_max"].append(float(normal.max()))
                    grf_foot_hist.append(normal.copy())

        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (ctrl_targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mujoco.mj_step(model, data)

        if probe is not None:
            normal, _, _ = probe.read(model, data)
            grf_win_total.append(float(normal.sum()))
            grf_win_foot_max.append(float(normal.max()))
            grf_win_foot_sum += normal

        # Live viewer: sync once per policy tick and pace to real time.
        if viewer is not None and step % decimation == 0:
            if not viewer.is_running():
                break
            if hud is not None:
                hud.update(data, cmd_vel)
                hud.draw(viewer)
            viewer.sync()
            target_wall = wall_start + (data.time - sim_anchor)
            now = time.perf_counter()
            if now < target_wall:
                time.sleep(target_wall - now)
        step += 1

    out ={k: np.asarray(v, dtype=np.float64) for k, v in log.items()}
    out["tau"] = np.asarray(tau_hist, dtype=np.float64)
    out["actions"] = np.asarray(act_hist, dtype=np.float64)
    out["commands"] = np.asarray(command_hist, dtype=np.float64).reshape(-1, 3)
    # Per-wheel tick-mean normal force, (ticks, n_wheels) — empty without a probe.
    out["grf_per_foot"] = (np.asarray(grf_foot_hist, dtype=np.float64)
                           if grf_foot_hist else np.zeros((0, 0)))
    return out


# --------------------------------------------------------------------------- #
# Reduction: time series -> scalar summary for one rollout.
# --------------------------------------------------------------------------- #
def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def summarize(log: dict, cmd, mass: float, wheel_radius: float, policy_dt: float,
              transient_s: float, spawn_yaw: float = 0.0,
              cmd_pose=None, nominal_height: float = float("nan")) -> dict:
    t = log["t"]
    if len(t) < 3:
        return {"fell": True, "alive_frac": 0.0}
    ss = t >= transient_s
    if ss.sum() < 3:
        ss = np.ones_like(t, dtype=bool)

    cx, cy, cw = float(cmd[0]), float(cmd[1]), float(cmd[2])
    vx, vy, yaw = log["vx"], log["vy"], log["yaw"]
    e_vx, e_vy, e_w = vx - cx, vy - cy, yaw - cw

    out = {}
    out["vx_mean"] = float(vx[ss].mean()); out["vy_mean"] = float(vy[ss].mean())
    out["yaw_mean"] = float(yaw[ss].mean())
    out["vx_err_rms"] = _rms(e_vx[ss]); out["vy_err_rms"] = _rms(e_vy[ss]); out["yaw_err_rms"] = _rms(e_w[ss])
    out["track_lin_exp"] = float(np.exp(-(e_vx[ss] ** 2 + e_vy[ss] ** 2) / SIGMA_LIN ** 2).mean())
    out["track_yaw_exp"] = float(np.exp(-(e_w[ss] ** 2) / SIGMA_YAW ** 2).mean())

    speed = np.sqrt(vx ** 2 + vy ** 2)
    out["speed_mean"] = float(speed[ss].mean())

    P = log["power"]
    out["power_mean"] = float(P[ss].mean())
    out["energy_J"] = float(P[ss].sum() * policy_dt)
    out["cot"] = (out["power_mean"] / (mass * G * out["speed_mean"])
                  if out["speed_mean"] > 0.05 else float("nan"))
    tau = log["tau"]
    out["leg_tau_mean"] = float(np.abs(tau[ss][:, LEG_COLS]).mean())
    out["leg_tau_peak"] = float(np.abs(tau[:, LEG_COLS]).max())
    out["wheel_tau_mean"] = float(np.abs(tau[ss][:, WHEEL_COLS]).mean())
    out["wheel_tau_peak"] = float(np.abs(tau[:, WHEEL_COLS]).max())

    dtau = np.diff(tau, axis=0) / policy_dt
    ssd = ss[1:]
    out["leg_tau_rate_mean"] = float(np.abs(dtau[ssd][:, LEG_COLS]).mean()) if ssd.sum() else float("nan")
    out["wheel_tau_rate_mean"] = float(np.abs(dtau[ssd][:, WHEEL_COLS]).mean()) if ssd.sum() else float("nan")

    a = log["actions"]
    da = np.diff(a, axis=0)
    out["action_rate_mean"] = float(np.abs(da[ss[1:]]).mean()) if ss[1:].sum() else float("nan")
    if len(a) > 2:
        jerk = np.diff(a, n=2, axis=0)
        out["jerk_mean"] = float(np.square(jerk[ss[2:]]).sum(axis=1).mean()) if ss[2:].sum() else float("nan")
    else:
        out["jerk_mean"] = float("nan")

    out["wheel_speed_mean"] = float(log["wheel_speed"][ss].mean())
    out["wheel_speed_peak"] = float(log["wheel_speed"].max())
    out["wheel_slip_mean"] = float(log["wheel_slip"][ss].mean())

    # Ground reaction force. grf_total: summed wheel normal force (tick-mean);
    # on flat ground its steady-state mean sits near m·g, and grf_norm is that
    # ratio. grf_foot_peak: largest single-wheel normal force at the PHYSICS
    # rate (impact spikes) — the structural-loading number. grf_asym:
    # coefficient of variation of the per-wheel steady load (0 = even).
    grf = log.get("grf_total")
    if grf is not None and len(grf) == len(t):
        out["grf_total_mean"] = float(grf[ss].mean())
        out["grf_total_std"] = float(grf[ss].std())
        out["grf_norm"] = out["grf_total_mean"] / (mass * G)
        out["grf_foot_peak"] = float(log["grf_foot_max"].max())
        per_foot = log["grf_per_foot"]
        if per_foot.size:
            foot_means = per_foot[ss].mean(axis=0)
            m = foot_means.mean()
            out["grf_asym"] = float(foot_means.std() / m) if m > 1e-6 else float("nan")
        else:
            out["grf_asym"] = float("nan")
    else:
        for k in ("grf_total_mean", "grf_total_std", "grf_norm", "grf_foot_peak", "grf_asym"):
            out[k] = float("nan")

    out["height_mean"] = float(log["pz"][ss].mean())
    out["height_std"] = float(log["pz"][ss].std())
    out["pitch_rms"] = _rms(log["gx"][ss])
    out["roll_rms"] = _rms(log["gy"][ss])

    # Base-pose tracking in the training convention (mdp/rewards.py):
    # g_target = [sin(pitch), −sin(roll)·cos(pitch), −cos(roll)·cos(pitch)]
    # against projected gravity, so pitch = asin(gx), roll = atan2(−gy, −gz).
    # The height command is a DEVIATION from nominal_height on absolute base z.
    # cmd_pose=None (57-d policy) leaves every pose metric NaN.
    if cmd_pose is not None:
        pitch = np.arcsin(np.clip(log["gx"], -1.0, 1.0))
        roll = np.arctan2(-log["gy"], -log["gz"])
        out["pitch_meas"] = float(pitch[ss].mean())
        out["roll_meas"] = float(roll[ss].mean())
        out["pitch_err_rms"] = _rms(pitch[ss] - float(cmd_pose[1]))
        out["roll_err_rms"] = _rms(roll[ss] - float(cmd_pose[2]))
        if np.isfinite(nominal_height):
            out["height_dev_meas"] = out["height_mean"] - nominal_height
            out["height_err_rms"] = _rms(
                log["pz"][ss] - (nominal_height + float(cmd_pose[0])))
        else:
            out["height_dev_meas"] = float("nan")
            out["height_err_rms"] = float("nan")
    else:
        for k in ("pitch_meas", "roll_meas", "pitch_err_rms", "roll_err_rms",
                  "height_dev_meas", "height_err_rms"):
            out[k] = float("nan")

    cmd_xy = np.array([cx, cy])
    if np.linalg.norm(cmd_xy) > 1e-6:
        # Rotate the body-frame command into the world by the spawn yaw, so
        # progress is measured along where the command pointed in the world
        # (toward the terrain feature), not along the body x-axis.
        c, s = np.cos(spawn_yaw), np.sin(spawn_yaw)
        world_dir = np.array([c * cx - s * cy, s * cx + c * cy])
        world_dir /= np.linalg.norm(world_dir)
        disp = np.array([log["px"][-1] - log["px"][0], log["py"][-1] - log["py"][0]])
        out["progress_m"] = float(disp @ world_dir)
        out["progress_speed"] = out["progress_m"] / (t[-1] - t[0]) if t[-1] > t[0] else float("nan")
    else:
        out["progress_m"] = float("nan"); out["progress_speed"] = float("nan")
    out["ascent_m"] = float(log["pz"].max() - log["pz"][0])

    # Uprightness from projected gravity: g_b.z = -cos(tilt), so the old
    # |g_xy| = sin(tilt) < 0.9 test ALSO passes a base past 90 deg -- a robot
    # flat on its back scores g = (0, 0, +1), tilt 0, "upright". Test the
    # signed axis instead: sin(tilt) < 0.9 and tilt < 90 deg together are
    # exactly g_b.z < -sqrt(1 - 0.9^2), so the 0.9 threshold is unchanged.
    upright = log["gz"] < -np.sqrt(1.0 - 0.9 ** 2)
    out["alive_frac"] = float(upright.mean())
    out["fell"] = bool(out["alive_frac"] < 0.95 or out["height_mean"] < 0.1)
    return out


# --------------------------------------------------------------------------- #
# Battery + axis metadata.
# --------------------------------------------------------------------------- #
POSE_AXES = ["height", "pitch", "roll"]


def make_battery(axes, vx_vals, vy_vals, wz_vals, pose_meta=None):
    """Entries are ``(axis, cmd_vel, cmd_pose)``; ``cmd_pose=None`` keeps the
    battery-wide default pose. Pose axes sweep ONE pose component at ZERO
    velocity through [lo, lo/2, 0, hi/2, hi] of the trained range — both
    limits plus the nominal state — with the other two components at nominal.
    """
    cmds = []
    if "forward" in axes:
        cmds += [("forward", (v, 0.0, 0.0), None) for v in vx_vals]
    if "lateral" in axes:
        cmds += [("lateral", (0.0, v, 0.0), None) for v in vy_vals]
    if "yaw" in axes:
        cmds += [("yaw", (0.0, 0.0, v), None) for v in wz_vals]
    if pose_meta:
        for axis, rng_key, k in (("height", "height_range", 0),
                                 ("pitch", "pitch_range", 1),
                                 ("roll", "roll_range", 2)):
            if axis not in axes:
                continue
            lo, hi = pose_meta[rng_key]
            for v in sorted({round(x, 6) for x in (lo, lo / 2, 0.0, hi / 2, hi)}):
                pose = [0.0, 0.0, 0.0]
                pose[k] = v
                cmds.append((axis, (0.0, 0.0, 0.0), tuple(pose)))
    return cmds


AXIS_CMDKEY = {"forward": "cmd_vx", "lateral": "cmd_vy", "yaw": "cmd_wz",
               "height": "cmd_h", "pitch": "cmd_pitch", "roll": "cmd_roll"}
AXIS_RESPKEY = {"forward": "vx_mean", "lateral": "vy_mean", "yaw": "yaw_mean",
                "height": "height_dev_meas", "pitch": "pitch_meas", "roll": "roll_meas"}
AXIS_LABEL = {"forward": "cmd vx [m/s]", "lateral": "cmd vy [m/s]", "yaw": "cmd wz [rad/s]",
              "height": "cmd height dev [m]", "pitch": "cmd pitch [rad]", "roll": "cmd roll [rad]"}

LINE_COLOR = "#1f77b4"
BAND_COLOR = "#1f77b4"


# --------------------------------------------------------------------------- #
# Aggregation across terrain + plotting.
# --------------------------------------------------------------------------- #
def _nanmean(vals):
    """Mean of the finite values, or NaN if there are none (no RuntimeWarning)."""
    a = np.asarray(list(vals), dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _agg_vs_cmd(rows, axis, ykey):
    """Group rows of one axis by command value, aggregate ``ykey`` across terrains.

    Returns (xs, mean, lo, hi) sorted by command. ``lo``/``hi`` are the min/max
    over the terrains run at that command — the terrain-sensitivity band. Groups
    where every terrain's value is NaN (e.g. ``cot`` at zero speed, ``progress_m``
    on the yaw axis) reduce to NaN — plotted as a gap, no warning.
    """
    xkey = AXIS_CMDKEY[axis]
    by = {}
    for r in rows:
        if r["axis"] != axis:
            continue
        by.setdefault(r[xkey], []).append(r.get(ykey, np.nan))
    xs = sorted(by)
    mean, lo, hi = [], [], []
    for x in xs:
        finite = np.asarray(by[x], dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            mean.append(finite.mean()); lo.append(finite.min()); hi.append(finite.max())
        else:
            mean.append(np.nan); lo.append(np.nan); hi.append(np.nan)
    return np.array(xs), np.array(mean), np.array(lo), np.array(hi)


AXIS_ERRKEY = {"forward": "vx_err_rms", "lateral": "vy_err_rms", "yaw": "yaw_err_rms",
               "height": "height_err_rms", "pitch": "pitch_err_rms", "roll": "roll_err_rms"}


def _plot_series(ax, rows, axis, ykey, color, label, ls="-", marker="o", band=True):
    """Plot one metric vs command: mean-over-terrain line + optional min–max band."""
    xs, mean, lo, hi = _agg_vs_cmd(rows, axis, ykey)
    if len(xs) == 0:
        return
    if band:
        d = hi - lo
        if np.any(np.isfinite(d) & (d > 1e-12)):
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(xs, mean, ls=ls, marker=marker, color=color, ms=3, lw=1.5, label=label)


def _finish(ax, axis, is_bottom, title=None):
    ax.axhline(0, color="0.85", lw=0.6); ax.axvline(0, color="0.85", lw=0.6)
    ax.grid(alpha=0.25)
    if title:
        ax.set_title(title, fontsize=10)
    if is_bottom:
        ax.set_xlabel(AXIS_LABEL[axis], fontsize=9)


def _simple_grid(rows, axes, panels, suptitle, outpath, ylim=None):
    """Grid figure: one row per (ykey, ylabel) panel, one column per swept axis."""
    import matplotlib.pyplot as plt
    nrows = len(panels)
    fig, axs = plt.subplots(nrows, len(axes), figsize=(4.7 * len(axes), 3.1 * nrows + 0.4),
                            squeeze=False)
    for ri, (yk, yl) in enumerate(panels):
        for ci, axis in enumerate(axes):
            ax = axs[ri][ci]
            _plot_series(ax, rows, axis, yk, LINE_COLOR, "mean over terrain")
            _finish(ax, axis, ri == nrows - 1, title=axis if ri == 0 else None)
            if ci == 0:
                ax.set_ylabel(yl, fontsize=9)
            if ylim:
                ax.set_ylim(*ylim)
    axs[0][0].legend(fontsize=8)
    fig.suptitle(suptitle); fig.tight_layout(); fig.savefig(outpath, dpi=130); plt.close(fig)


def _safe(s):
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in str(s))


def _pose_figure(rows, pose_axes, title, outdir):
    """Base-pose command tracking at zero velocity: response vs y=x per swept
    pose component (each at the trained limits + nominal), error RMS, survival."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, len(pose_axes), figsize=(4.7 * len(pose_axes), 10.0),
                            squeeze=False)
    for ci, axis in enumerate(pose_axes):
        ax = axs[0][ci]
        _plot_series(ax, rows, axis, AXIS_RESPKEY[axis], LINE_COLOR, "mean over terrain")
        xs, *_ = _agg_vs_cmd(rows, axis, AXIS_RESPKEY[axis])
        if len(xs):
            ax.plot([xs.min(), xs.max()], [xs.min(), xs.max()], "k--", lw=0.9,
                    alpha=0.5, label="ideal (y=x)")
        _finish(ax, axis, False, title=f"{axis} tracking")
        if ci == 0:
            ax.set_ylabel("measured (deviation frame)", fontsize=9)
        axe = axs[1][ci]
        _plot_series(axe, rows, axis, AXIS_ERRKEY[axis], "#d62728", "error RMS")
        _finish(axe, axis, False)
        if ci == 0:
            axe.set_ylabel("tracking error RMS", fontsize=9)
        axa = axs[2][ci]
        _plot_series(axa, rows, axis, "alive_frac", "#2ca02c", "upright fraction")
        axa.set_ylim(-0.03, 1.05)
        _finish(axa, axis, True)
        if ci == 0:
            axa.set_ylabel("upright fraction", fontsize=9)
    axs[0][0].legend(fontsize=8); axs[1][0].legend(fontsize=8)
    fig.suptitle(f"{title} — base-pose tracking at zero velocity "
                 "(swept to the trained limits; 0 = nominal)")
    fig.tight_layout(); fig.savefig(outdir / "pose_tracking.png", dpi=130); plt.close(fig)


def make_figures(rows, ts_logs, axes, title, outdir, effort_limits, pose_axes=()):
    import matplotlib.pyplot as plt
    leg_lim, wheel_lim = effort_limits
    if pose_axes:
        _pose_figure(rows, pose_axes, title, outdir)
    if not axes:
        return

    # 1) Survival. Band lower edge = worst terrain; any dip below 1.0 is a
    #    fall (alive_frac = fraction of the run upright).
    _simple_grid(
        rows, axes, [("alive_frac", "upright fraction\n(1 = no fall)")],
        f"{title} — SURVIVAL vs command  (band: worst→best terrain; dip below 1 = fall)",
        outdir / "survival.png", ylim=(-0.03, 1.05),
    )

    # 2) Tracking: response (top, vs y=x) + on-axis error RMS (bottom), per axis.
    fig, axs = plt.subplots(2, len(axes), figsize=(4.7 * len(axes), 7.4), squeeze=False)
    for ci, axis in enumerate(axes):
        ax = axs[0][ci]
        _plot_series(ax, rows, axis, AXIS_RESPKEY[axis], LINE_COLOR, "mean over terrain")
        xs, *_ = _agg_vs_cmd(rows, axis, AXIS_RESPKEY[axis])
        if len(xs):
            ax.plot([xs.min(), xs.max()], [xs.min(), xs.max()], "k--", lw=0.9, alpha=0.5, label="ideal (y=x)")
        _finish(ax, axis, False, title=f"{axis} tracking")
        if ci == 0:
            ax.set_ylabel("measured (body frame)", fontsize=9)
        axe = axs[1][ci]
        _plot_series(axe, rows, axis, AXIS_ERRKEY[axis], "#d62728", "error RMS")
        _finish(axe, axis, True)
        if ci == 0:
            axe.set_ylabel("tracking error RMS", fontsize=9)
    axs[0][0].legend(fontsize=8); axs[1][0].legend(fontsize=8)
    fig.suptitle(f"{title} — velocity tracking: response (top), error RMS (bottom)")
    fig.tight_layout(); fig.savefig(outdir / "tracking.png", dpi=130); plt.close(fig)

    # 3) Stability: how hard the base is thrown around.
    _simple_grid(
        rows, axes, [("pitch_rms", "pitch RMS (grav-x)"),
                     ("roll_rms", "roll RMS (grav-y)"),
                     ("height_std", "base-height std [m]")],
        f"{title} — body stability vs command", outdir / "stability.png",
    )

    # 4) Torque: leg/wheel mean & peak vs the actuator limit, plus torque-rate.
    fig, axs = plt.subplots(3, len(axes), figsize=(4.7 * len(axes), 10.0), squeeze=False)
    for ci, axis in enumerate(axes):
        al = axs[0][ci]
        _plot_series(al, rows, axis, "leg_tau_mean", LINE_COLOR, "mean")
        _plot_series(al, rows, axis, "leg_tau_peak", "#ff7f0e", "peak", ls="--", marker="", band=False)
        al.axhline(leg_lim, color="0.4", ls=":", lw=1.0, label=f"limit {leg_lim:g}")
        _finish(al, axis, False, title=axis)
        if ci == 0:
            al.set_ylabel("leg |torque| [N·m]", fontsize=9)
        aw = axs[1][ci]
        _plot_series(aw, rows, axis, "wheel_tau_mean", LINE_COLOR, "mean")
        _plot_series(aw, rows, axis, "wheel_tau_peak", "#ff7f0e", "peak", ls="--", marker="", band=False)
        aw.axhline(wheel_lim, color="0.4", ls=":", lw=1.0, label=f"limit {wheel_lim:g}")
        _finish(aw, axis, False)
        if ci == 0:
            aw.set_ylabel("wheel |torque| [N·m]", fontsize=9)
        ar = axs[2][ci]
        _plot_series(ar, rows, axis, "leg_tau_rate_mean", LINE_COLOR, "leg")
        _plot_series(ar, rows, axis, "wheel_tau_rate_mean", "#2ca02c", "wheel", band=False)
        _finish(ar, axis, True)
        if ci == 0:
            ar.set_ylabel("torque-rate [N·m/s]", fontsize=9)
    for a in (axs[0][0], axs[1][0], axs[2][0]):
        a.legend(fontsize=7)
    fig.suptitle(f"{title} — torque: mean & peak vs actuator limit, and torque-rate")
    fig.tight_layout(); fig.savefig(outdir / "torque.png", dpi=130); plt.close(fig)

    # 5) Wheels: speed & slip (wheel torque lives in torque.png).
    _simple_grid(
        rows, axes, [("wheel_speed_mean", "wheel speed |ω| [rad/s]"),
                     ("wheel_slip_mean", "wheel slip |ωr − v| [m/s]")],
        f"{title} — wheel behaviour vs command", outdir / "wheels.png",
    )

    # 6) Effort: power (defined everywhere) and cost of transport (nan at v≈0).
    _simple_grid(
        rows, axes, [("power_mean", "mech power Σ|τ·ω| [W]"),
                     ("cot", "cost of transport [-]")],
        f"{title} — power & efficiency vs command", outdir / "effort.png",
    )

    # 7) Progress / climb.
    _simple_grid(
        rows, axes, [("progress_m", "progress along cmd [m]"),
                     ("ascent_m", "height gained [m]")],
        f"{title} — progress / climb vs command", outdir / "progress.png",
    )

    # 8) Smoothness: sim2real red flags the other plots hide.
    _simple_grid(
        rows, axes, [("action_rate_mean", "action rate |Δa|"),
                     ("jerk_mean", "action jerk Σ(Δ²a)²")],
        f"{title} — action smoothness vs command (sim2real)", outdir / "smoothness.png",
    )

    # 9) GRF: weight-normalized total (~1 in steady state), single-wheel
    #    PHYSICS-rate peak (structural loading), variability, load asymmetry.
    fig, axs = plt.subplots(4, len(axes), figsize=(4.7 * len(axes), 12.8), squeeze=False)
    grf_panels = [("grf_norm", "total GRF / weight [-]"),
                  ("grf_foot_peak", "per-wheel peak GRF [N]"),
                  ("grf_total_std", "GRF std [N]"),
                  ("grf_asym", "wheel-load asymmetry [-]")]
    for ri, (yk, yl) in enumerate(grf_panels):
        for ci, axis in enumerate(axes):
            ax = axs[ri][ci]
            _plot_series(ax, rows, axis, yk, LINE_COLOR, "mean over terrain")
            if yk == "grf_norm":
                ax.axhline(1.0, color="0.4", ls=":", lw=1.0, label="static weight")
            _finish(ax, axis, ri == len(grf_panels) - 1, title=axis if ri == 0 else None)
            if ci == 0:
                ax.set_ylabel(yl, fontsize=9)
    axs[0][0].legend(fontsize=8)
    fig.suptitle(f"{title} — ground reaction force: total vs weight, per-wheel peak, asymmetry")
    fig.tight_layout(); fig.savefig(outdir / "grf.png", dpi=130); plt.close(fig)

    # 10) Time series: nominal vs peak forward command (clean vs edge).
    kinds = [k for k in ("nominal", "peak") if any(k in v for v in ts_logs.values())]
    if kinds:
        fig, axs = plt.subplots(4, len(kinds), figsize=(5.6 * len(kinds), 10.4),
                                squeeze=False, sharex=True)
        series = [("vx", "vx [m/s]"), ("wheel_speed", "wheel |ω| [rad/s]"),
                  ("leg_tau_abs", "|torque| [N·m]"), ("grf_total", "total GRF [N]")]
        for ci, kind in enumerate(kinds):
            recs = [v[kind] for v in ts_logs.values() if kind in v]
            logs = [r["log"] for r in recs]
            n = min(len(lg["t"]) for lg in logs)
            t = logs[0]["t"][:n]
            cvx = recs[0]["cmd_vx"]
            for ri, (k, yl) in enumerate(series):
                ax = axs[ri][ci]
                stack = np.vstack([lg[k][:n] for lg in logs])
                ax.plot(t, stack.mean(0), color=LINE_COLOR, lw=1.4, label="mean over terrain")
                if stack.shape[0] > 1:
                    ax.fill_between(t, stack.min(0), stack.max(0), color=BAND_COLOR, alpha=0.15, lw=0)
                ax.grid(alpha=0.25)
                if ci == 0:
                    ax.set_ylabel(yl, fontsize=9)
            ws = np.vstack([lg["wheel_tau_abs"][:n] for lg in logs])
            axs[2][ci].plot(t, ws.mean(0), color="#d62728", lw=1.0, ls="--", label="wheel |torque|")
            axs[0][ci].axhline(cvx, color="k", ls="--", lw=0.8, label=f"cmd vx={cvx:g}")
            axs[0][ci].set_title(f"{kind} — forward vx={cvx:g} m/s", fontsize=10)
            axs[3][ci].set_xlabel("time [s]", fontsize=9)
        axs[2][0].set_ylabel("|torque| [N·m]\n(blue=leg, red=wheel)", fontsize=9)
        axs[0][0].legend(fontsize=7); axs[2][0].legend(fontsize=7)
        fig.suptitle(f"{title} — time series: nominal vs peak forward command (mean over terrain ± band)")
        fig.tight_layout(); fig.savefig(outdir / "timeseries.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# CSV.
# --------------------------------------------------------------------------- #
def write_runs_csv(rows, path):
    if not rows:
        return
    keys = ["terrain", "axis", "cmd_vx", "cmd_vy", "cmd_wz", "cmd_h", "cmd_pitch", "cmd_roll"]
    keys += [k for k in rows[0] if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


SUMMARY_KEYS = ["vx_err_rms", "yaw_err_rms", "track_lin_exp", "leg_tau_mean", "wheel_tau_mean",
                "leg_tau_rate_mean", "wheel_tau_rate_mean", "wheel_speed_mean", "wheel_slip_mean",
                "cot", "power_mean", "pitch_rms", "height_std", "progress_m", "ascent_m",
                "height_err_rms", "pitch_err_rms", "roll_err_rms",
                "grf_norm", "grf_foot_peak", "grf_asym", "alive_frac"]


def write_summary_csv(rows, terrains, path):
    """Per-terrain means (raw data) + an aggregate-over-terrain row."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["terrain", "n_runs"] + [f"{k}_mean" for k in SUMMARY_KEYS])
        per_terr = []
        for terr in terrains:
            sub = [r for r in rows if r["terrain"] == terr]
            if not sub:
                continue
            vals = [_nanmean([r.get(k, np.nan) for r in sub]) for k in SUMMARY_KEYS]
            per_terr.append(vals)
            w.writerow([terr, len(sub)] + [f"{v:.5g}" for v in vals])
        # aggregate: mean over the per-terrain means (matches the graph band's centre)
        if per_terr:
            agg = [_nanmean([row[i] for row in per_terr]) for i in range(len(SUMMARY_KEYS))]
            w.writerow(["AGG(mean over terrain)", len(rows)] + [f"{v:.5g}" for v in agg])


# --------------------------------------------------------------------------- #
# Terrain resolution.
# --------------------------------------------------------------------------- #
def terrain_to_token(name, stair_height, uneven_height, drop_height=scenebuild.DROP_HEIGHT,
                     stair_angle=None):
    if name == "flat":
        return "flat"
    if name == "stairs":
        if stair_angle is not None:
            return f"stairs:{stair_height}:{stair_angle:g}"
        return "stairs" if abs(stair_height - 0.08) < 1e-9 else f"stairs:{stair_height}"
    if name == "uneven":
        return "uneven" if abs(uneven_height - 0.06) < 1e-9 else f"uneven:{uneven_height}"
    if name == "drop":
        return ("drop" if abs(drop_height - scenebuild.DROP_HEIGHT) < 1e-9
                else f"drop:{drop_height}")
    raise ValueError(name)


def terrain_spawn_dz(name, drop_height):
    """Height of the surface the robot spawns on, above the world floor [m].

    Only ``drop`` starts off the floor: its deck top sits ``drop_height`` up.
    """
    return float(drop_height) if name == "drop" else 0.0


def expand_terrains(selected):
    # 'all' is the steady-state battery only. 'drop' is excluded deliberately:
    # it is a discrete landing probe, and folding a fall into the
    # mean-over-terrain aggregate would poison the steady-state tracking /
    # torque / CoT numbers. Ask for it explicitly (`--terrain all drop`).
    order = ["flat", "uneven", "stairs"]
    out = []
    for t in selected:
        for name in (order if t == "all" else [t]):
            if name not in out:
                out.append(name)
    return out


# --------------------------------------------------------------------------- #
# Live viewer.
# --------------------------------------------------------------------------- #
def _setup_viewer_cam(viewer, model, base_id):
    """Lock the viewer camera onto the robot (MJCF 'tracking' cam, else track base)."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "tracking")
    if cam_id >= 0:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = cam_id
    else:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_id
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="One .pt checkpoint.")
    ap.add_argument("--label", default=None, help="Display label (default: policy filename stem).")
    ap.add_argument("--terrain", nargs="+", default=["all"],
                    choices=["flat", "uneven", "stairs", "drop", "all"],
                    help="Terrains to run each command on (graphs aggregate over them). "
                         "'all' = flat+uneven+stairs; 'drop' is opt-in (a landing "
                         "probe, not a steady-state terrain) — e.g. '--terrain all drop'.")
    ap.add_argument("--stair-height", type=float, default=0.08, help="Step rise for the stairs terrain [m].")
    ap.add_argument("--stair-angle", "--stair_angle", type=float, default=None,
                    help="Stair pitch [deg]. The tread follows from the riser and "
                         "this angle, so --stair-height 0.35 --stair-angle 30 is a "
                         "35 cm riser on a 30 deg staircase. Unset (default) keeps "
                         f"the fixed {scenebuild.STAIR_RUN:g} m tread, which makes a "
                         "tall riser very steep (0.35 m -> 60.3 deg).")
    ap.add_argument("--payload-kg", type=float, default=0.0,
                    help="Rigidly mount this much extra mass (kg) on the base, on "
                         "every terrain. 0 (default) disables. CoT / GRF are "
                         "normalised by the loaded total mass.")
    ap.add_argument("--payload-com-z", type=float, default=0.10,
                    help="Payload COM height above the base origin, base frame [m] "
                         "(default 0.10, the top of the training payload band).")
    ap.add_argument("--uneven-height", type=float, default=0.06, help="Peak bump height for the uneven terrain [m].")
    ap.add_argument("--drop-height", type=float, default=scenebuild.DROP_HEIGHT,
                    help="Cliff height for the 'drop' terrain [m] (default "
                         f"{scenebuild.DROP_HEIGHT:g}, the landing probe's drop).")
    ap.add_argument("--axes", nargs="+", default=["forward", "lateral", "yaw", "pose"],
                    choices=["forward", "lateral", "yaw", "pose"],
                    help="Swept axes. 'pose' adds zero-velocity base-pose sweeps "
                         "(height / pitch / roll, each to the trained limits plus "
                         "the nominal state) for 6-D-command policies; it is "
                         "skipped with a note for 57-d policies.")
    # Defaults span the high-speed task's trained envelope: lin_vel_x ramps to
    # 3.0 m/s forward with reverse fixed at -2.0, lin_vel_y to +-1.5, ang_vel_z
    # to +-2.0. The forward ceiling is the plant's: 40 rad/s * 0.086 m =
    # 3.44 m/s is free-spin, where no propulsive torque is left, so commands
    # above ~3 only measure how a policy fails past its cap.
    ap.add_argument("--vx", type=float, nargs="+",
                    default=[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--vy", type=float, nargs="+", default=[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ap.add_argument("--wz", "--vyaw", type=float, nargs="+",
                    default=[-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--spawn-yaw", type=float, default=None,
                    help="Force a FIXED spawn heading in degrees about world-z. By DEFAULT "
                         "(unset) each command is auto-oriented toward +x (the stairs) via "
                         "-atan2(vy, vx) so every command drives into the terrain feature — "
                         "+vx climbs forward, -vx climbs in reverse, ±vy climbs sideways. "
                         "Pass a number (e.g. 0) to pin the heading instead of auto-aiming.")
    ap.add_argument("--duration", type=float, default=6.0, help="Seconds per command.")
    # 2.5 s, not 1.5: reaching 3 m/s inside 1.5 s needs a sustained 2 m/s^2, so
    # a shorter transient leaks acceleration into the steady-state means.
    ap.add_argument("--transient", type=float, default=2.5, help="Seconds discarded before steady-state stats.")
    ap.add_argument("--deploy-cfg", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--cmd-pose", "--cmd_pose", type=float, nargs=3, default=None,
                    help="Base-pose command (height_dev_m, pitch_rad, roll_rad) held "
                         "constant across the whole battery, for policies trained "
                         "with the 6-D command (60-d one-step obs). Ignored (with "
                         "a note) for 57-d policies. HEIGHT IS A DEVIATION from the "
                         "descriptor's nominal_height (0 = nominal, negative = "
                         "crouch). Default: [0, 0, 0] (nominal pose); values outside "
                         "the trained ranges are clamped with a warning.")
    ap.add_argument("--height-min", type=float, default=HEIGHT_MIN,
                    help="Lowest height command, as a deviation from nominal_height [m] "
                         f"(default {HEIGHT_MIN:g} = 30 cm below nominal). Replaces the "
                         "descriptor's height_range[0] for the pose sweep and the "
                         "--cmd-pose clamp.")
    ap.add_argument("--viewer", action="store_true",
                    help="Open the live MuJoCo viewer and play each rollout in real time, "
                         "one at a time (needs a display). Metrics + figures are still written. "
                         "Close the window to stop early.")
    ap.add_argument("--out", type=str, default=None,
                    help="Output dir (default analysis/dhav1w_benchmarked/<run-dir-name>/<checkpoint>).")
    add_actuator_args(ap)
    add_hud_args(ap)
    args = ap.parse_args()

    label = args.label or Path(args.policy).stem
    terrains = expand_terrains(args.terrain)

    if args.out:
        out = Path(args.out)
    else:
        # Name the output dir after the training run (the checkpoint's parent)
        # plus the checkpoint, e.g. .../<run>/model_9999.pt ->
        # analysis/dhav1w_benchmarked/<run>/model_9999. Falls back to the stem.
        run_name = _safe(Path(args.policy).resolve().parent.name) or _safe(Path(args.policy).stem)
        ckpt_name = _safe(Path(args.policy).stem)
        if args.payload_kg:
            # Keep a loaded run from overwriting the unloaded one.
            ckpt_name += f"_payload{args.payload_kg:g}kg"
        out = _SCRIPT_DIR.parent / "analysis" / "dhav1w_benchmarked" / run_name / ckpt_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[eval] policy {label!r}  terrains={terrains}  -> {out}")
    if args.payload_kg:
        print(f"[eval] payload {args.payload_kg:g} kg at base z+{args.payload_com_z:g} m")

    terrain_paths = {}
    for name in terrains:
        tok = terrain_to_token(name, args.stair_height, args.uneven_height,
                               args.drop_height, args.stair_angle)
        terrain_paths[name] = scenebuild.resolve_scene(tok)
        print(f"[eval] terrain {name!r} ({tok}) -> {terrain_paths[name]}")
    if "drop" in terrains:
        # The lip is at a fixed x, so a command too slow to cover the run-up
        # inside one rollout never leaves the deck and grades as flat ground.
        v_min = scenebuild.DROP_RUN_UP / max(args.duration, 1e-9)
        print(f"[eval] drop terrain: a {args.drop_height:g} m cliff at "
              f"x={scenebuild.DROP_RUN_UP:g} m, robot spawns on the deck. Commands "
              f"below ~{v_min:.2f} m/s cannot reach the lip in {args.duration:g} s "
              "and just measure the deck.")

    print(f"\n[eval] loading policy from {args.policy}")
    rt = build_runtime(label, args.policy, args.deploy_cfg, args.legacy, args.cmd_pose,
                       height_min=args.height_min, actuator_args=args)
    if args.actuator_report:
        return
    auto_yaw = args.spawn_yaw is None
    rt.spawn_yaw = 0.0 if auto_yaw else float(np.radians(args.spawn_yaw))
    if auto_yaw:
        print("[eval] auto-orienting each command toward +x (the terrain feature): "
              "forward/backward/lateral all drive into the stairs.")
    elif args.spawn_yaw:
        print(f"[eval] fixed spawn yaw = {args.spawn_yaw:g}° (commands are body-frame; "
              "this aims them in the world)")

    vel_axes = [a for a in args.axes if a != "pose"]
    pose_axes = []
    if "pose" in args.axes:
        if not rt.has_pose_cmd:
            print("[eval] pose axis skipped: 57-d policy has no pose command input.")
        elif not rt.pose_meta:
            print("[WARN] pose axis skipped: deploy.yaml has no pose_command "
                  "metadata, so the trained ranges are unknown.")
        else:
            pose_axes = list(POSE_AXES)
            pm = rt.pose_meta
            print("[eval] pose axes: zero-velocity sweeps to the trained limits — "
                  f"height {pm['height_range']} m (dev), pitch {pm['pitch_range']} rad, "
                  f"roll {pm['roll_range']} rad, nominal included.")
    nominal_h = (float(rt.pose_meta["nominal_height"])
                 if (rt.has_pose_cmd and rt.pose_meta) else float("nan"))

    battery = make_battery(vel_axes + pose_axes, args.vx, args.vy, args.wz,
                           rt.pose_meta if pose_axes else None)
    print(f"[eval] battery: {len(battery)} commands × {len(terrains)} terrains "
          f"= {len(battery) * len(terrains)} rollouts")

    if args.viewer:
        est_min = len(battery) * len(terrains) * args.duration / 60.0
        print(f"[eval] --viewer ON: rollouts play in real time (~{est_min:.1f} min total). "
              "Close the window to stop early.")

    # Representative forward commands for the contrast time-series: a nominal
    # cruising speed and the peak (edge-of-range) speed.
    pos_vx = sorted(v for v in args.vx if v > 0) if "forward" in args.axes else []
    peak_vx = pos_vx[-1] if pos_vx else None
    nominal_vx = None
    if pos_vx:
        below = [v for v in pos_vx if v <= 0.75 * peak_vx]
        nominal_vx = below[-1] if below else pos_vx[0]
        if abs(nominal_vx - peak_vx) < 1e-9:
            nominal_vx = None  # only one positive forward command
    rows = []
    ts_logs = {}  # ts_logs[terrain][kind] = {"log":..., "cmd_vx":...}, kind in {nominal, peak}
    stop = False
    for name in terrains:
        if stop:
            break
        model = load_model(str(terrain_paths[name]), args.payload_kg, args.payload_com_z)
        spawn_dz = terrain_spawn_dz(name, args.drop_height)
        data = mujoco.MjData(model)
        idx = index_model(model)
        probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
        print(f"\n[eval] === terrain {name!r} (mass={idx.mass:.2f} kg, wheel_r={idx.wheel_radius:.3f} m) ===")

        viewer = None
        if args.viewer:
            from mujoco import viewer as _mjviewer
            viewer = _mjviewer.launch_passive(model, data)
            _setup_viewer_cam(viewer, model, idx.base_id)
        hud = (VelocityHud(model, idx.base_id, window_s=args.hud_window)
               if viewer is not None and not args.no_hud else None)

        falls = done = 0
        try:
            for axis, cmd, pose in battery:
                if viewer is not None and not viewer.is_running():
                    stop = True
                    break
                if auto_yaw:
                    rt.spawn_yaw = (float(-np.arctan2(cmd[1], cmd[0]))
                                    if (abs(cmd[0]) > 1e-9 or abs(cmd[1]) > 1e-9) else 0.0)
                pose_used = (np.asarray(pose, dtype=np.float32) if pose is not None
                             else rt.cmd_pose)
                if args.viewer:
                    print(f"    [viewer] {name}: {axis} cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f})"
                          + (f" pose=({pose_used[0]:+.2f}, {pose_used[1]:+.2f}, {pose_used[2]:+.2f})"
                             if rt.has_pose_cmd else "")
                          + (f"  yaw={np.degrees(rt.spawn_yaw):+.0f}°" if auto_yaw else ""))
                log = rollout(model, data, rt, idx, cmd, args.duration, viewer=viewer,
                              probe=probe, cmd_pose=pose, spawn_dz=spawn_dz,
                              hud=hud)
                s = summarize(log, cmd, idx.mass, idx.wheel_radius, rt.policy_dt,
                              args.transient, rt.spawn_yaw,
                              cmd_pose=(pose_used if rt.has_pose_cmd else None),
                              nominal_height=nominal_h)
                rows.append({"terrain": name, "axis": axis,
                             "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_wz": cmd[2],
                             "cmd_h": float(pose_used[0]), "cmd_pitch": float(pose_used[1]),
                             "cmd_roll": float(pose_used[2]), **s})
                falls += int(s.get("fell", False)); done += 1
                if axis == "forward":
                    rec = {"log": log, "cmd_vx": cmd[0]}
                    if peak_vx is not None and abs(cmd[0] - peak_vx) < 1e-9:
                        ts_logs.setdefault(name, {})["peak"] = rec
                    if nominal_vx is not None and abs(cmd[0] - nominal_vx) < 1e-9:
                        ts_logs.setdefault(name, {})["nominal"] = rec
        finally:
            if viewer is not None:
                viewer.close()
        print(f"  {done}/{len(battery)} runs done ({falls} with falls)"
              + (" — viewer closed, stopping" if stop else ""))

    write_runs_csv(rows, out / "runs.csv")
    write_summary_csv(rows, terrains, out / "summary.csv")
    print(f"\n[eval] wrote {out/'runs.csv'} and {out/'summary.csv'}")

    title = f"{label}  [{'+'.join(terrains)}]" + ("" if auto_yaw else f"  yaw={args.spawn_yaw:g}°")
    effort_limits = (float(np.max(rt.effort[LEG_COLS])), float(np.max(rt.effort[WHEEL_COLS])))
    try:
        make_figures(rows, ts_logs, vel_axes, title, out, effort_limits,
                     pose_axes=pose_axes)
        print(f"[eval] figures written under {out}")
    except Exception as e:
        import traceback
        print(f"[WARN] figure generation failed: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
