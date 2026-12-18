"""Sim2sim driver for DHAV-1W (wheeled) PPO policies in MuJoCo.

Also imported as a library by ``eval_policy_dhav1w.py``, which calls into its
constants and ``_resolve_*`` / ``_build_*`` helpers.

Wire formats (losing an ordering silently corrupts every rollout):

* **16-d action**, per-leg interleaved in leg order ``FL → FR → RL → RR``::

      [FL_h, FL_t, FL_c, FL_w,
       FR_h, FR_t, FR_c, FR_w,
       RL_h, RL_t, RL_c, RL_w,
       RR_h, RR_t, RR_c, RR_w]

* **57/60-d single-step obs**: ``[vel_cmd(3), ang_vel*0.25(3), proj_grav(3),
  joint_pos_rel(16, wheels zeroed), joint_vel*0.05(16), last_action(16)]``,
  plus — for policies trained with the 6-D command (mjlab dhav1w minimal
  recipe) — the 3-d base-pose command ``(height, pitch, roll)`` appended as
  the LAST term (60-d). Every 16-wide joint block is in per-leg interleaved
  POLICY_JOINT_NAMES order (hip → thigh → calf → wheel within each leg,
  FL → FR → RL → RR across legs).
* Per-joint scale, kind (position vs velocity) and target clip come from
  ``deploy.yaml.actions``, which records the full contract per action term;
  no fallback constants are used when a descriptor is present.
* Leg actuators apply position-target PD (``tau = kp*(target - q) +
  kd*(-dq)``); wheel actuators apply velocity-target damping
  (``tau = wheel_kd * (target - dq)``), matching the training-side wheel
  actuator (``stiffness=0, damping=5.0``).

* **History layout**: the policy input stacks ``history_size`` frames of the
  single-step obs. Two layouts exist and ``deploy.yaml``'s ``history_layout``
  says which one a policy wants:

  - ``term_major_oldest_first`` (current, mjlab stock actor-critic): each TERM
    carries its own oldest->newest history contiguously, i.e.
    ``[cmd_t0..cmd_t5, angvel_t0..angvel_t5, ...]``. This is what mjlab's obs
    manager hands the actor, so the trained MLP eats it verbatim.
  - ``step_major_newest_first`` (legacy, the deleted HIM estimator and the
    IsaacLab exports): whole frames newest-first,
    ``[frame_t, frame_t-1, ...]``.

  A descriptor with no ``history_layout`` field is assumed legacy/step-major.
  Getting this wrong is SILENT — the widths match either way.

For ``.pt`` checkpoints, ``num_one_step_obs`` and ``history_length`` come from
``deploy.yaml``, falling back to divisibility of the actor input width.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Offscreen rendering (--video-out) needs an OpenGL context; a headless session
# has no DISPLAY for the default GLFW backend, so fall back to EGL (GPU) before
# importing mujoco. An explicit MUJOCO_GL wins.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _actuator import ActuatorModel, add_actuator_args  # noqa: E402
from _analytics import Analytics, add_analytics_args  # noqa: E402
from _analytics import default_dir as default_analysis_dir  # noqa: E402
from _rewards import RewardRecomputer  # noqa: E402
from _scene_load import add_scene_args, load_model, set_spawn_yaw  # noqa: E402
from _chase_cam import AutoChaseCam, add_auto_cam_args  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402
from _hud import VelocityHud, add_hud_args  # noqa: E402
from _replay_recorder import ReplayRecorder  # noqa: E402


# --- Joint / actuator naming (must match the training cfg) --------------
# Per-leg interleaved 16-joint order: hip -> thigh -> calf -> wheel within a
# leg, FL -> FR -> RL -> RR across legs. This is the wire format for every
# 16-wide action and obs block.
POLICY_JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FR_wheel_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RL_wheel_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_wheel_joint",
]
# Matching MJCF actuator names (``<joint>_joint`` → ``<joint>``).
POLICY_ACT_NAMES = [n.replace("_joint", "") for n in POLICY_JOINT_NAMES]
# Wheel collision geoms (FL, FR, RL, RR order) — the ground-contact elements;
# used by the decoder viz for the ground-truth raycast.
FOOT_GEOM_NAMES = ["FL_wheel_collision", "FR_wheel_collision",
                   "RL_wheel_collision", "RR_wheel_collision"]

NUM_JOINTS = len(POLICY_JOINT_NAMES)         # 16
# Wheel columns in the 16-wide joint vector (every fourth slot). Used by the
# obs-side wheel zero-mask, mirroring :func:`mdp.joint_pos_rel_without_wheel`.
WHEEL_COLUMN_IDX = [i for i, n in enumerate(POLICY_JOINT_NAMES) if n.endswith("_wheel_joint")]
NUM_WHEEL_JOINTS = len(WHEEL_COLUMN_IDX)     # 4

# Defaults (used only as a last resort if deploy.yaml is missing).
DEFAULT_JOINT_POS = np.array(
    [0.0, 0.65, -1.44, 0.0,   # FL
     0.0, 0.65, -1.44, 0.0,   # FR
     0.0, 1.0, -1.44, 0.0,    # RL
     0.0, 1.0, -1.44, 0.0],   # RR
    dtype=np.float32,
)
DEFAULT_LEG_KP = 40.0
DEFAULT_LEG_KD = 1.0
# Wheel damping torque coefficient; must match the training-side wheel actuator
# (stiffness=0, damping=5.0). Last resort only: deploy.yaml's per-joint
# ``damping`` overrides it whenever a descriptor is present.
DEFAULT_WHEEL_KD = 5.0
# Leg actuator plateau 38.71 N.m (organiser dyno curve, changelog 36). Mirrors EFFORT_HIP in dhav1w_constants.py.
DEFAULT_LEG_EFFORT = 38.71
DEFAULT_WHEEL_EFFORT = 14.0
DEFAULT_WHEEL_VEL_CLIP = 8.0
# Wheel radius [m] of the vendored MJCF (go2w geometry). Used only to print
# rad/s clamps as m/s.
WHEEL_RADIUS = 0.086

ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05

# Observation term order the driver constructs; must match the training
# PolicyCfg field declaration order.
EXPECTED_OBS_ORDER = [
    "velocity_commands",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
]
# Legacy variant (runs before commit ``d5d634a``): joint_vel was split into
# per-DOF-type terms.
EXPECTED_OBS_ORDER_LEGACY_SPLIT = [
    "velocity_commands",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos_rel",
    "joint_vel_rel_legs",
    "joint_vel_rel_wheels",
    "last_action",
]

# 6-D-command policies append the 3-d base-pose command (height, pitch, roll)
# as the LAST policy obs term.
EXPECTED_OBS_ORDER_POSE = EXPECTED_OBS_ORDER + ["pose_commands"]

# Width of each single-step obs term, in EXPECTED_OBS_ORDER_POSE order. Used to
# re-lay the stacked history term-major; must stay in step with the `parts`
# list the rollout builds.
ONE_STEP_TERM_DIMS = {
    "velocity_commands": 3,
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "joint_pos_rel": NUM_JOINTS,
    "joint_vel_rel": NUM_JOINTS,
    "last_action": NUM_JOINTS,
    "pose_commands": 3,
}

# deploy.yaml history_layout values (see the module docstring).
LAYOUT_TERM_MAJOR = "term_major_oldest_first"
LAYOUT_STEP_MAJOR = "step_major_newest_first"

HISTORY_LEN = 6           # 1 current + 5 prior, matches history_length=5 in cfg
NUM_ONE_STEP_OBS = 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS + NUM_JOINTS  # 57
NUM_ONE_STEP_OBS_POSE = NUM_ONE_STEP_OBS + 3  # 60 (with pose_commands)
NUM_OBS_HISTORY = HISTORY_LEN * NUM_ONE_STEP_OBS  # 342
POLICY_DT = 0.02


def _rot_from_quat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def root_link_lin_vel_b(data, base_id, rot):
    """Body-frame linear velocity of the BASE LINK ORIGIN (m/s).

    ``data.cvel`` is COM-REFERENCED: its linear part is the velocity of the
    point sitting at ``subtree_com[root]``, not at the body frame origin. mjlab
    removes that offset in ``entity/data.py::compute_velocity_from_cvel``
    (``lin - w x (subtree_com - xpos)``) and every velocity-tracking reward and
    metric in training reads the corrected quantity
    (``root_link_lin_vel_b``). Dropping the correction reports
    ``root_com_lin_vel_b`` instead: identical while the base is not rotating,
    but a tumbling or fallen-and-spinning base picks up a phantom ``w x r``
    term worth several m/s, which is how a robot lying still on its back came
    out of the eval at ``vy_mean`` 9.9 m/s.
    """
    cvel = data.cvel[base_id]
    offset = data.subtree_com[base_id] - data.xpos[base_id]
    lin_w = cvel[3:6] - np.cross(cvel[0:3], offset)
    return (rot.T @ lin_w).astype(np.float32)


def _rpy_from_rot(rot):
    """Roll/pitch/yaw (ZYX) from a world-from-body rotation matrix."""
    return np.array([
        np.arctan2(rot[2, 1], rot[2, 2]),
        -np.arcsin(np.clip(rot[2, 0], -1.0, 1.0)),
        np.arctan2(rot[1, 0], rot[0, 0]),
    ], dtype=np.float64)


def _parse_obs_terms(
    deploy_cfg: dict,
) -> tuple[dict[str, float], list[str], dict[str, tuple[float, float]]]:
    """Extract per-term obs scales + clips from deploy.yaml, validate order.

    Returns ``(scales_by_name, ordered_names, clips_by_name)``. Clips are the
    training-side per-term bounds applied to the RAW value BEFORE scaling
    (manager order: func -> noise -> clip -> scale). A legacy yaml with no
    ``observations`` block returns ``({}, [], {})`` and the caller falls back to
    the hard-coded scales with a warning.
    """
    obs_list = deploy_cfg.get("observations") if deploy_cfg else None
    if not obs_list:
        return {}, [], {}
    ordered_names = [t["name"] for t in obs_list]
    if ordered_names in (EXPECTED_OBS_ORDER, EXPECTED_OBS_ORDER_POSE):
        layout = "current"
    elif ordered_names == EXPECTED_OBS_ORDER_LEGACY_SPLIT:
        layout = "legacy_split"
    else:
        raise ValueError(
            "deploy.yaml observation order does not match what sim2sim "
            "expects.\n"
            f"  expected (current):       {EXPECTED_OBS_ORDER}\n"
            f"  or (6-D command):         {EXPECTED_OBS_ORDER_POSE}\n"
            f"  expected (legacy split):  {EXPECTED_OBS_ORDER_LEGACY_SPLIT}\n"
            f"  got:                      {ordered_names}\n"
            "The policy was trained against a different obs layout."
        )
    scales: dict[str, float] = {}
    clips: dict[str, tuple[float, float]] = {}
    for t in obs_list:
        scale = t.get("scale")
        scales[t["name"]] = float(scale) if scale is not None else 1.0
        clip = t.get("clip")
        if clip is not None:
            clips[t["name"]] = (float(clip[0]), float(clip[1]))
    # Collapse the legacy split into the canonical ``joint_vel_rel`` key; the
    # per-block permutation is handled by ``_detect_legacy_jvel_split``.
    if layout == "legacy_split":
        leg_s = scales.get("joint_vel_rel_legs")
        wheel_s = scales.get("joint_vel_rel_wheels")
        if leg_s is not None and wheel_s is not None and abs(leg_s - wheel_s) > 1e-6:
            print(f"[WARN] Legacy split jvel has different leg/wheel scales "
                  f"({leg_s} vs {wheel_s}); the unified jvel block can only "
                  "carry one — using the leg scale.")
        scales["joint_vel_rel"] = leg_s if leg_s is not None else wheel_s
        if "joint_vel_rel_legs" in clips:
            clips["joint_vel_rel"] = clips["joint_vel_rel_legs"]
    return scales, ordered_names, clips


def _per_joint_gains_from_deploy(
    deploy_cfg: dict, per_kind: list[str], n_joints: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve per-joint kp / kd / effort_limit from deploy.yaml.

    Wheel (velocity-action) joints record ``kp=0`` (``stiffness=0`` on the
    implicit velocity actuator) and a nonzero ``kd`` that tracks the velocity
    target; the PD loop ignores ``pos_err`` for velocity terms, so kp=0 is
    consistent. A legacy yaml with no stiffness/damping/effort_limit fields
    falls back to the hard-coded constants.
    """
    fallback_kp = np.array(
        [DEFAULT_LEG_KP if k == "position" else 0.0 for k in per_kind],
        dtype=np.float32,
    )
    fallback_kd = np.array(
        [DEFAULT_LEG_KD if k == "position" else DEFAULT_WHEEL_KD for k in per_kind],
        dtype=np.float32,
    )
    fallback_effort = np.array(
        [DEFAULT_LEG_EFFORT if k == "position" else DEFAULT_WHEEL_EFFORT for k in per_kind],
        dtype=np.float32,
    )

    if not deploy_cfg:
        return fallback_kp, fallback_kd, fallback_effort

    def _pull(key: str, fallback: np.ndarray, label: str) -> np.ndarray:
        if key not in deploy_cfg:
            print(f"[WARN] deploy.yaml has no '{key}' field — using "
                  f"hard-coded {label} (legacy policy?).")
            return fallback
        arr = np.asarray(deploy_cfg[key], dtype=np.float32)
        if arr.shape[0] != n_joints:
            raise ValueError(
                f"deploy.yaml '{key}' has length {arr.shape[0]}; expected {n_joints}."
            )
        return arr

    return (
        _pull("stiffness", fallback_kp, "leg/wheel kp defaults"),
        _pull("damping", fallback_kd, "leg/wheel kd defaults"),
        _pull("effort_limit", fallback_effort, "leg/wheel effort defaults"),
    )


def _detect_legacy_jvel_split(
    policy_path: str, deploy_cfg: dict | None = None,
) -> np.ndarray | None:
    """Detect a legacy split ``joint_vel`` obs layout.

    Pre-``d5d634a`` runs emitted two joint-vel terms: ``joint_vel_rel_legs``
    (12 leg joints, leg-grouped) and ``joint_vel_rel_wheels`` (4 wheels,
    leg-grouped). The current driver builds one 16-d ``jvel*scale`` block in
    per-leg interleaved POLICY_JOINT_NAMES order; feeding that to a
    split-layout policy scrambles 12 of the 16 jvel slots.

    Looks for the split in ``params/env.yaml`` next to the policy first, then
    ``deploy_cfg["observations"]`` (the deploy descriptor records the term list,
    so it is self-sufficient).

    Returns a length-16 permutation into POLICY_JOINT_NAMES so ``jvel[perm]``
    reproduces the training-time ordering, or ``None`` for the current layout.
    """
    def _term_joint_names(term) -> list[str]:
        if term is None:
            return []
        if isinstance(term, dict):
            params = term.get("params") or {}
            if "joint_names" in term and not params:
                return list(term["joint_names"] or [])
            asset_cfg = params.get("asset_cfg", {})
        else:
            return []
        if hasattr(asset_cfg, "joint_names"):
            return list(asset_cfg.joint_names or [])
        if isinstance(asset_cfg, dict):
            return list(asset_cfg.get("joint_names") or [])
        return []

    leg_names: list[str] | None = None
    wheel_names: list[str] | None = None
    source: str | None = None

    for env_path in (
        Path(policy_path).parent / "params" / "env.yaml",
        Path(policy_path).parent.parent / "params" / "env.yaml",
    ):
        if not env_path.exists():
            continue
        import yaml
        try:
            with open(env_path) as f:
                env_cfg = yaml.unsafe_load(f)
        except Exception as exc:
            print(f"[WARN] Could not parse {env_path} for legacy obs detection: {exc}")
            break
        obs_policy = (env_cfg or {}).get("observations", {}).get("policy", {}) or {}
        if "joint_vel_rel_legs" in obs_policy and "joint_vel_rel_wheels" in obs_policy:
            leg_names = _term_joint_names(obs_policy["joint_vel_rel_legs"])
            wheel_names = _term_joint_names(obs_policy["joint_vel_rel_wheels"])
            source = env_path.name
        break

    if leg_names is None and deploy_cfg:
        obs_list = deploy_cfg.get("observations") or []
        by_name = {t.get("name"): t for t in obs_list if isinstance(t, dict)}
        if "joint_vel_rel_legs" in by_name and "joint_vel_rel_wheels" in by_name:
            leg_names = _term_joint_names(by_name["joint_vel_rel_legs"])
            wheel_names = _term_joint_names(by_name["joint_vel_rel_wheels"])
            source = "deploy.yaml.observations"

    if leg_names is None or wheel_names is None:
        return None

    name_to_joint_idx = {n: i for i, n in enumerate(POLICY_JOINT_NAMES)}
    try:
        perm = np.array(
            [name_to_joint_idx[n] for n in (leg_names + wheel_names)],
            dtype=np.int32,
        )
    except KeyError as exc:
        raise ValueError(
            f"Legacy joint_vel obs references unknown joint {exc!s}; "
            f"expected names from POLICY_JOINT_NAMES."
        ) from exc
    if perm.shape[0] != NUM_JOINTS:
        raise ValueError(
            f"Legacy joint_vel obs covers {perm.shape[0]} joints; "
            f"expected {NUM_JOINTS}."
        )
    print(
        f"[INFO] Detected legacy split joint_vel obs layout in {source} "
        f"(joint_vel_rel_legs + joint_vel_rel_wheels). Permuting jvel block to "
        f"training-time order: {len(leg_names)} legs leg-grouped + "
        f"{len(wheel_names)} wheels."
    )
    return perm


def _resolve_deploy_cfg(policy_path: str, override: str | None) -> dict:
    """Read deploy.yaml next to the training run, if present."""
    if override:
        cfg_path = Path(override)
    else:
        candidates = [
            # Bundled next to the policy file.
            Path(policy_path).parent / "deploy.yaml",
            # Training run: deploy.yaml sits under params/.
            Path(policy_path).parent / "params" / "deploy.yaml",
            Path(policy_path).parent.parent / "params" / "deploy.yaml",
        ]
        cfg_path = next((p for p in candidates if p.exists()), candidates[-1])

    if not cfg_path.exists():
        print(f"[WARN] No deploy.yaml found (looked at {cfg_path}); using DHAV1W_SPEC defaults — "
              "this only works for very old checkpoints.")
        return {}

    import yaml
    print(f"[INFO] Reading deploy descriptor: {cfg_path}")
    with open(cfg_path) as f:
        return yaml.unsafe_load(f)


def _resolve_action_layout(deploy_cfg: dict) -> dict:
    """Build the per-joint kind / scale / clip arrays from deploy.yaml.

    The descriptor's ``actions`` block records each term in declaration order;
    the concatenation of every term's ``joint_names`` is the action-vector
    layout the policy trained against. Walking it in order gives arrays indexed
    by position in :data:`POLICY_JOINT_NAMES`, plus an ``action_to_joint``
    permutation mapping action index → joint index when the two differ.

    Returns a dict with keys:
        per_joint_scale: float[16]
        per_joint_kind: list[str] of 'position' / 'velocity'
        per_joint_target_lo, per_joint_target_hi: float[16]
        action_to_joint: int[16]  (maps action[i] → POLICY_JOINT_NAMES[j])
    """
    actions = deploy_cfg.get("actions") if deploy_cfg else None
    if not actions:
        # No descriptor — fall back to the in-repo DHAV1W defaults.
        per_scale = np.array(
            [0.125, 0.25, 0.25, 2.5,
             0.125, 0.25, 0.25, 2.5,
             0.125, 0.25, 0.25, 2.5,
             0.125, 0.25, 0.25, 2.5],
            dtype=np.float32,
        )
        per_kind = ["position" if not n.endswith("_wheel_joint") else "velocity"
                    for n in POLICY_JOINT_NAMES]
        target_lo = np.array(
            [-0.60, 0.02, -2.29, -DEFAULT_WHEEL_VEL_CLIP,
             -0.40, 0.02, -2.29, -DEFAULT_WHEEL_VEL_CLIP,
             -0.60, 0.15, -2.29, -DEFAULT_WHEEL_VEL_CLIP,
             -0.40, 0.15, -2.29, -DEFAULT_WHEEL_VEL_CLIP],
            dtype=np.float32,
        )
        target_hi = np.array(
            [0.40, 1.72, -0.59, DEFAULT_WHEEL_VEL_CLIP,
             0.60, 1.72, -0.59, DEFAULT_WHEEL_VEL_CLIP,
             0.40, 1.85, -0.59, DEFAULT_WHEEL_VEL_CLIP,
             0.60, 1.85, -0.59, DEFAULT_WHEEL_VEL_CLIP],
            dtype=np.float32,
        )
        action_to_joint = np.arange(NUM_JOINTS, dtype=np.int32)
        return {
            "per_joint_scale": per_scale,
            "per_joint_kind": per_kind,
            "per_joint_target_lo": target_lo,
            "per_joint_target_hi": target_hi,
            "action_to_joint": action_to_joint,
        }

    name_to_joint_idx = {n: i for i, n in enumerate(POLICY_JOINT_NAMES)}

    per_scale = np.zeros(NUM_JOINTS, dtype=np.float32)
    per_kind: list[str | None] = [None] * NUM_JOINTS
    target_lo = np.full(NUM_JOINTS, -np.inf, dtype=np.float32)
    target_hi = np.full(NUM_JOINTS, +np.inf, dtype=np.float32)
    action_to_joint: list[int] = []

    for term_name, block in actions.items():
        kind = block.get("kind")
        if kind not in {"position", "velocity"}:
            raise ValueError(
                f"deploy.yaml actions.{term_name}: missing or unknown 'kind' (got {kind!r}); "
                "expected 'position' or 'velocity'."
            )
        joint_names = list(block["joint_names"])
        scale = block["scale"]
        if isinstance(scale, (int, float)):
            scale = [float(scale)] * len(joint_names)
        if len(scale) != len(joint_names):
            raise ValueError(
                f"deploy.yaml actions.{term_name}: scale len {len(scale)} != "
                f"joint_names len {len(joint_names)}."
            )
        clip = block.get("clip", {}) or {}

        for slot, jn in enumerate(joint_names):
            if jn not in name_to_joint_idx:
                raise ValueError(
                    f"deploy.yaml mentions joint {jn!r} which is not in POLICY_JOINT_NAMES."
                )
            j = name_to_joint_idx[jn]
            per_scale[j] = float(scale[slot])
            per_kind[j] = kind
            action_to_joint.append(j)
            if jn in clip:
                lo, hi = clip[jn]
                target_lo[j] = float(lo)
                target_hi[j] = float(hi)
            elif kind == "velocity":
                # No explicit per-joint clip. Under schema v2 that means NO
                # target clip: the raw ±clip_actions clamp already bounds the
                # target at raw_action_clip × scale, and a null raw clip means
                # genuinely unbounded. Legacy descriptors derive one below.
                is_v2_desc = deploy_cfg.get("schema_version") == 2 if deploy_cfg else False
                raw_clip = deploy_cfg.get("raw_action_clip") if deploy_cfg else None
                if is_v2_desc:
                    pass  # target_lo/hi stay infinite
                elif raw_clip:
                    # Legacy descriptor that recorded the raw clamp: derive the
                    # trained envelope (e.g. 12 x 2.5 = 30 rad/s).
                    bound = float(raw_clip) * float(scale[slot])
                    target_lo[j] = -bound
                    target_hi[j] = +bound
                else:
                    bound = DEFAULT_WHEEL_VEL_CLIP
                    print(
                        f"[WARN] deploy.yaml has no per-joint clip for {jn!r} and no "
                        f"raw_action_clip — falling back to the legacy "
                        f"±{DEFAULT_WHEEL_VEL_CLIP} rad/s wheel target clamp "
                        f"(~{DEFAULT_WHEEL_VEL_CLIP * WHEEL_RADIUS:.2f} m/s). mjlab "
                        "policies trained with clip_actions will be speed-capped; "
                        "regenerate deploy.yaml with a current runner."
                    )
                    target_lo[j] = -bound
                    target_hi[j] = +bound

    if len(action_to_joint) != NUM_JOINTS:
        raise ValueError(
            f"deploy.yaml actions block covers {len(action_to_joint)} action slots, "
            f"expected {NUM_JOINTS}."
        )
    if any(k is None for k in per_kind):
        missing = [POLICY_JOINT_NAMES[i] for i, k in enumerate(per_kind) if k is None]
        raise ValueError(f"deploy.yaml does not assign a kind to joints: {missing}")

    return {
        "per_joint_scale": per_scale,
        "per_joint_kind": [str(k) for k in per_kind],
        "per_joint_target_lo": target_lo,
        "per_joint_target_hi": target_hi,
        "action_to_joint": np.asarray(action_to_joint, dtype=np.int32),
    }


def resolve_history_layout(deploy_cfg: dict | None) -> str:
    """Which stacked-history layout the policy input wants.

    ``deploy.yaml`` is authoritative. A descriptor with no ``history_layout``
    predates the field and is a legacy step-major (HIM / IsaacLab) export.
    """
    layout = (deploy_cfg or {}).get("history_layout")
    if layout is None:
        return LAYOUT_STEP_MAJOR
    layout = str(layout)
    if layout not in (LAYOUT_TERM_MAJOR, LAYOUT_STEP_MAJOR):
        raise ValueError(
            f"deploy.yaml history_layout={layout!r} is unknown "
            f"(expected {LAYOUT_TERM_MAJOR!r} or {LAYOUT_STEP_MAJOR!r})."
        )
    return layout


def term_major_from_step_major(
    hist: np.ndarray, num_one_step_obs: int, has_pose_cmd: bool,
) -> np.ndarray:
    """Re-lay a step-major/newest-first history as term-major/oldest-first.

    ``hist`` is ``[frame_t, frame_t-1, ..., frame_t-H+1]``, each frame the
    single-step obs in ``EXPECTED_OBS_ORDER[_POSE]``. The result holds, per
    term, that term's H frames oldest->newest and nothing else — exactly what
    mjlab's observation manager concatenates for the actor group, so the
    trained MLP's input layout is reproduced slot for slot.

    This is the inverse of the permutation the deleted HIM runner applied in
    the other direction (``him_runner._step_major_history_permutation``).
    """
    order = EXPECTED_OBS_ORDER_POSE if has_pose_cmd else EXPECTED_OBS_ORDER
    dims = [ONE_STEP_TERM_DIMS[n] for n in order]
    if sum(dims) != num_one_step_obs:
        raise ValueError(
            f"one-step term widths {dims} sum to {sum(dims)}, not "
            f"num_one_step_obs={num_one_step_obs}"
        )
    history = hist.shape[0] // num_one_step_obs
    # Frames oldest -> newest; `hist` stores them newest-first.
    frames = [
        hist[i * num_one_step_obs:(i + 1) * num_one_step_obs]
        for i in range(history - 1, -1, -1)
    ]
    out = np.empty_like(hist)
    w = 0
    off = 0
    for d in dims:
        for f in frames:
            out[w:w + d] = f[off:off + d]
            w += d
        off += d
    return out


def _policy_input(
    obs_history: np.ndarray, layout: str, num_one_step_obs: int, has_pose_cmd: bool,
) -> np.ndarray:
    """``obs_history`` (step-major, newest first) in the layout the net wants."""
    if layout == LAYOUT_TERM_MAJOR:
        return term_major_from_step_major(
            obs_history, num_one_step_obs, has_pose_cmd)
    return obs_history


class _MlpActor:
    """Inference-only wrapper around a stock rsl-rl ``MLPModel`` actor.

    At inference an rsl-rl Gaussian actor is just its MLP: ``obs_normalization``
    is off for these runs (no normalizer buffers in the checkpoint) and
    ``GaussianDistribution.deterministic_output`` is the identity on the MLP
    output, so the mean action is ``mlp(obs)``. ``distribution.std_param`` is
    carried for reporting only.
    """

    def __init__(self, mlp, action_std=None):
        self.mlp = mlp
        self.action_std = action_std

    def act_inference(self, obs):
        return self.mlp(obs)

    def __call__(self, obs):
        return self.mlp(obs)


def _actor_activation_from_run(policy_path: str) -> str:
    """Actor nonlinearity recorded in the run's ``params/agent.yaml``.

    The weights cannot encode it, and rebuilding an elu-trained actor as relu
    keeps every weight and changes the function. Defaults to ``elu``.
    """
    for cand in (
        Path(policy_path).parent / "params" / "agent.yaml",
        Path(policy_path).parent / "agent.yaml",
        Path(policy_path).parent.parent / "params" / "agent.yaml",
    ):
        if not cand.exists():
            continue
        import yaml
        try:
            with open(cand) as f:
                agent = yaml.unsafe_load(f) or {}
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] could not parse {cand} for the actor activation: {exc}")
            return "elu"
        act = ((agent.get("actor") or {}) or {}).get("activation")
        if act:
            return str(act)
        return "elu"
    print("[WARN] no params/agent.yaml next to the policy — assuming the actor "
          "activation is 'elu'.")
    return "elu"


def _build_torch_policy(
    policy_path: str, legacy: bool = False, deploy_cfg: dict | None = None,
):
    """Load a checkpoint and return ``(kind, actor, num_one_step_obs, history_length)``.

    Kinds: ``"mlp"`` for a stock rsl-rl actor-critic checkpoint
    (``actor_state_dict`` with ``mlp.N.weight`` keys, written by
    ``xterra_loco/mjlab/rl/runner.py``), ``"jit"`` for a TorchScript module.

    ``legacy`` is accepted and ignored: it selected a HIM estimator-shape
    inference path that no longer exists.
    """
    import torch
    import torch.nn as nn

    ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "actor_state_dict" not in ckpt:
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            raise ValueError(
                f"{policy_path} is a legacy HIM/IsaacLab checkpoint "
                "('model_state_dict' with estimator.* keys). The HIM stack was "
                "removed from this branch, so it can no longer be rebuilt — "
                "retrain with the stock actor-critic runner."
            )
        scripted = torch.jit.load(policy_path, map_location="cpu")
        scripted.eval()
        print(f"[INFO] Loaded TorchScript policy: {policy_path}")
        n1, hist = _resolve_obs_split(None, deploy_cfg)
        return ("jit", scripted, n1, hist)

    sd = ckpt["actor_state_dict"]
    lin = sorted(
        {int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")}
    )
    if not lin:
        raise ValueError(
            f"{policy_path} has an 'actor_state_dict' with no 'mlp.N.weight' "
            f"keys (got {sorted(sd)[:6]}...) — not a stock rsl-rl MLP actor."
        )
    activation = _actor_activation_from_run(policy_path)

    # A HistoryEstimatorModel checkpoint (estimator.* / history_conv.* /
    # obs_normalizer.* beside mlp.*) stores only the policy TRUNK under mlp.*:
    # its first layer takes newest frames + estimator output, not the
    # observation. Fold the normalizer, conv stack and estimator into one flat
    # obs_dim -> 16 MLP with the exporter's (verified-exact) fusion, so the
    # evaluator runs the same network that export_final_fused.py submits.
    if any(k.startswith(("estimator.", "history_conv.", "obs_normalizer."))
           for k in sd):
        _scripts = str(Path(__file__).resolve().parent)
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        from export_final_fused import fuse_actor

        sd, dims, _ = fuse_actor(sd, activation, deploy_cfg or {})
        print(f"[INFO] fused HistoryEstimatorModel actor for eval: "
              f"{' -> '.join(map(str, dims))}")
        lin = sorted(
            {int(k.split(".")[1]) for k in sd
             if k.startswith("mlp.") and k.endswith(".weight")}
        )

    in_dim = int(sd[f"mlp.{lin[0]}.weight"].shape[1])
    out_dim = int(sd[f"mlp.{lin[-1]}.weight"].shape[0])
    hidden = [int(sd[f"mlp.{i}.weight"].shape[0]) for i in lin[:-1]]
    if out_dim != NUM_JOINTS:
        raise ValueError(
            f"{policy_path} actor outputs {out_dim} dims; expected {NUM_JOINTS} "
            "for DHAV-1W."
        )
    act_mod = {
        "elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh,
        "crelu": nn.ReLU, "lrelu": nn.LeakyReLU, "selu": nn.SELU,
        "sigmoid": nn.Sigmoid, "gelu": nn.GELU, "silu": nn.SiLU,
        "softsign": nn.Softsign,
    }.get(activation.lower())
    if act_mod is None:
        raise ValueError(f"unsupported actor activation {activation!r}")

    # rsl-rl's MLP is a flat nn.Sequential: Linear, act, Linear, act, ...,
    # Linear. Rebuilding it that way makes the checkpoint's "mlp.<idx>." keys
    # land on the same submodules.
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden[0]), act_mod()]
    for a, b in zip(hidden[:-1], hidden[1:]):
        layers += [nn.Linear(a, b), act_mod()]
    layers.append(nn.Linear(hidden[-1], out_dim))
    mlp = nn.Sequential(*layers)

    mlp_sd = {k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")}
    missing, unexpected = mlp.load_state_dict(mlp_sd, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"actor rebuild does not match {policy_path}: missing={list(missing)} "
            f"unexpected={list(unexpected)}"
        )
    mlp.eval()
    for prm in mlp.parameters():
        prm.requires_grad_(False)

    std = sd.get("distribution.std_param")
    if std is None and "distribution.log_std_param" in sd:
        std = sd["distribution.log_std_param"].exp()
    actor = _MlpActor(mlp, action_std=std)

    n1, hist = _resolve_obs_split(in_dim, deploy_cfg)
    std_txt = (
        f", action std min/median/max "
        f"{std.min():.3f}/{std.median():.3f}/{std.max():.3f}"
        if std is not None else ""
    )
    print(
        f"[INFO] Loaded actor-critic checkpoint: {policy_path} "
        f"(iter {ckpt.get('iter')}, actor {in_dim}->{'->'.join(map(str, hidden))}"
        f"->{out_dim} {activation}, num_one_step_obs={n1}, "
        f"history_length={hist}{std_txt})"
    )
    return ("mlp", actor, n1, hist)


def _resolve_obs_split(
    in_dim: int | None, deploy_cfg: dict | None,
) -> tuple[int, int]:
    """Split the policy input width into (one-step width, frame count).

    ``deploy.yaml`` is authoritative (``num_one_step_obs`` / ``history_size``);
    without it, fall back to divisibility of the input width, which separates
    the 57-d and 60-d dhav1w layouts unambiguously at history 6.
    """
    cfg = deploy_cfg or {}
    n1 = cfg.get("num_one_step_obs")
    if n1 is None and cfg.get("observations"):
        order = [t["name"] for t in cfg["observations"]]
        n1 = sum(ONE_STEP_TERM_DIMS[n] for n in order if n in ONE_STEP_TERM_DIMS)
    if n1 is not None:
        n1 = int(n1)
        if in_dim is not None:
            if in_dim % n1:
                raise ValueError(
                    f"policy input width {in_dim} is not a multiple of the "
                    f"deploy.yaml one-step width {n1}."
                )
            return n1, in_dim // n1
        hist = cfg.get("history_size")
        if hist is None:
            hist = HISTORY_LEN
        return n1, int(hist)

    if in_dim is None:
        return NUM_ONE_STEP_OBS_POSE, HISTORY_LEN
    div_plain = in_dim % NUM_ONE_STEP_OBS == 0
    div_pose = in_dim % NUM_ONE_STEP_OBS_POSE == 0
    if div_pose and not div_plain:
        return NUM_ONE_STEP_OBS_POSE, in_dim // NUM_ONE_STEP_OBS_POSE
    if div_plain and not div_pose:
        return NUM_ONE_STEP_OBS, in_dim // NUM_ONE_STEP_OBS
    print(
        f"[WARN] policy input width {in_dim} is ambiguous between the "
        f"{NUM_ONE_STEP_OBS}-d and {NUM_ONE_STEP_OBS_POSE}-d one-step layouts "
        f"and no deploy.yaml is available — assuming {NUM_ONE_STEP_OBS_POSE}-d. "
        "Pass --deploy-cfg if this is wrong."
    )
    return NUM_ONE_STEP_OBS_POSE, in_dim // NUM_ONE_STEP_OBS_POSE


def _build_parser():
    """The driver CLI. Split out of main() so a caller can drive build_context
    from a synthesised argv instead of a command line.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", required=True,
                        help="Path to MJCF .xml for DHAV-1W.")
    parser.add_argument("--policy", "-p", required=True,
                        help="Path to a .pt training checkpoint.")
    parser.add_argument("--legacy", action="store_true",
                        help="Force legacy (pre-TCN MLP encoder + concat actor) "
                             "reconstruction. Auto-detected otherwise.")
    parser.add_argument(
        "--cmd-pose", "--cmd_pose",
        type=float, nargs=3, default=None,
        help="Commanded base pose (height_m, pitch_rad, roll_rad) for policies "
             "trained with the 6-D command (60-d one-step obs, mjlab dhav1w "
             "minimal recipe). Ignored (with a note) for 57-d policies. Height "
             "is terrain-relative. Default: the descriptor's pose_command "
             "nominal (schema v2), else [0.38, 0, 0]. Values outside the "
             "descriptor's trained ranges are clamped with a warning.",
    )
    parser.add_argument(
        "--replay-out", type=str, default=None,
        help="Record a per-policy-step CSV replay stream (sensor inputs, "
             "assembled obs, clipped actions, final targets) for the "
             "xterra_controller replay-parity harness. Requires --duration.",
    )
    parser.add_argument(
        "--trace-out", type=str, default=None,
        help="Diagnostic: write a per-policy-step CSV of base kinematics "
             "(t, base_x, base_z, vfwd_body, cmd_vx, pitch_deg, "
             "mean_wheel_speed, min_wheel_z) for climb/push-back RCA.",
    )
    parser.add_argument(
        "--cmd-vel", "--cmd_vel",
        type=float, nargs=3, default=[0.5, 0.0, 0.0],
        help="Commanded (lin_vel_x, lin_vel_y, ang_vel_z).",
    )
    parser.add_argument(
        "--cmd-schedule", type=str, default=None,
        help="Changelog 51: piecewise-constant command 't:vx,vy,wz;t:vx,vy,wz;...' "
             "(t in s of sim time; each entry holds until the next). Overrides "
             "--cmd-vel from the first entry's time on, e.g. a stop test "
             "'0:9,0,0;6:0,0,0'.")
    parser.add_argument("--duration", type=float, default=None,
                        help="Run for this many seconds, then exit. Required for --video-out.")
    # Radiolink transmitter in USB-joystick mode drives cmd_vel live
    # (scripts/rc_teleop.py; run `rc_teleop.py setup` once first).
    parser.add_argument("--rc", nargs="?", const="rc_config.json", default=None,
                        metavar="CONFIG",
                        help="Take (vx, vy, wz) from the RC transmitter (USB joystick) every "
                             "policy step instead of --cmd-vel. Optional: path of the "
                             "rc_teleop.py setup file (default rc_config.json).")
    parser.add_argument("--rc-device", type=str, default="/dev/input/js0",
                        help="Joystick device for --rc.")
    parser.add_argument("--rc-max-scale", type=float, default=1.0,
                        help="Fraction of the forward top speed the sticks may command (--rc); reverse is not scaled.")
    parser.add_argument("--push-force-n", type=float, default=None,
                        help="Apply a literal external force (Newtons, world frame) "
                             "to the base body via MuJoCo xfrc_applied, held for "
                             "--push-dur-s starting at --push-start-s. This is a "
                             "sustained force, not a one-step Dirac impulse.")
    parser.add_argument("--push-dir", type=float, nargs=3, default=[1.0, 0.0, 0.0],
                        help="Push force direction (world frame, need not be unit "
                             "length; normalized internally). Default +x.")
    parser.add_argument("--push-start-s", type=float, default=2.0,
                        help="Sim time (s) at which the push begins.")
    parser.add_argument("--push-dur-s", type=float, default=0.1,
                        help="Push duration (s).")
    parser.add_argument("--push-vel-mps", type=float, default=None,
                        help="Instead of a force, impart a sudden one-shot base "
                             "velocity kick (m/s, world frame linear velocity), "
                             "added to whatever velocity the base already has. "
                             "This matches the training-time push_robot event's "
                             "semantics (a velocity-space kick), unlike "
                             "--push-force-n which is a literal Newton force.")
    parser.add_argument("--push-vel-dir", type=float, nargs=3, default=[0.0, 1.0, 0.0],
                        help="Direction for --push-vel-mps (normalized internally). "
                             "Default +y.")
    parser.add_argument("--push-vel-start-s", type=float, default=3.0,
                        help="Sim time (s) at which the velocity kick is applied.")
    parser.add_argument("--spawn-z", type=float, default=None,
                        help="Override the base spawn height (m). Defaults to "
                             "deploy.yaml's init_pos_z. Raise it on terrains that "
                             "are elevated at the world origin, otherwise the robot "
                             "spawns inside the terrain and cannot move.")
    parser.add_argument("--spawn-x", type=float, default=0.0,
                        help="Base spawn x (m). Nonzero for scenarios that start "
                             "on elevated terrain, e.g. standing on / descending "
                             "a slope.")
    parser.add_argument("--spawn-y", type=float, default=0.0,
                        help="Base spawn y (m).")
    parser.add_argument("--deploy-cfg", type=str, default=None,
                        help="Optional explicit path to deploy.yaml; auto-resolved otherwise.")
    parser.add_argument("--video-out", type=str, default=None)
    parser.add_argument("--video-width", type=int, default=960,
                        help="Offscreen render width. Frames are held in RAM "
                             "until encode, so 960x540 is ~660 MB for a 17 s "
                             "rollout -- drop it for batch video runs.")
    parser.add_argument("--video-height", type=int, default=540)
    parser.add_argument("--viewer", action="store_true",
                        help="Open the interactive MuJoCo passive viewer.")
    add_hud_args(parser)
    parser.add_argument("--track-cam", action=argparse.BooleanOptionalAction, default=True,
                        help="Lock the viewer/renderer camera onto the robot base "
                             "(uses the MJCF 'tracking' cam if present). "
                             "Pass --no-track-cam to leave the default free camera.")
    # Orbiting chase camera for --video-out (overrides the MJCF 'tracking' cam).
    # The camera sits at lookat - distance * forward, so for a +x heading
    # azimuth 0 is behind the robot and 180 in front of it.
    parser.add_argument("--cam-distance", type=float, default=4.0,
                        help="Chase-cam distance from the robot (m).")
    parser.add_argument("--cam-elevation", type=float, default=-30.0,
                        help="Chase-cam elevation (deg, negative looks down).")
    parser.add_argument("--cam-azimuth", type=float, default=180.0,
                        help="Chase-cam azimuth (deg); 0 = behind the +x heading, "
                             "180 = in front of it.")
    parser.add_argument("--cam-fovy", type=float, default=58.0,
                        help="Vertical FOV (deg); wider avoids clipping the robot "
                             "against tall stairs.")
    add_auto_cam_args(parser)
    add_actuator_args(parser)
    add_scene_args(parser)
    add_analytics_args(parser)
    return parser


def build_context(args):
    """Everything from parsed args up to the first physics step.

    Split out of main() so single and batched rollouts share one setup:
    deploy.yaml parsing, joint ordering, obs term clips, actuator model, spawn
    and payload all live here, and a second copy of them would drift.
    """

    deploy_cfg = _resolve_deploy_cfg(args.policy, args.deploy_cfg)
    # Pre-``d5d634a`` runs trained against a split joint_vel obs layout;
    # ``None`` for current-layout runs.
    legacy_jvel_perm = _detect_legacy_jvel_split(args.policy, deploy_cfg)

    default_joint_pos = (
        np.asarray(deploy_cfg.get("default_joint_pos", DEFAULT_JOINT_POS), dtype=np.float32)
        if deploy_cfg else DEFAULT_JOINT_POS.copy()
    )
    if default_joint_pos.shape[0] != NUM_JOINTS:
        raise ValueError(
            f"deploy.yaml default_joint_pos has length {default_joint_pos.shape[0]}; "
            f"expected {NUM_JOINTS} for DHAV-1W."
        )
    deploy_joint_names = deploy_cfg.get("joint_names") if deploy_cfg else None
    if deploy_joint_names and list(deploy_joint_names) != POLICY_JOINT_NAMES:
        raise ValueError(
            "deploy.yaml joint_names disagrees with sim2sim POLICY_JOINT_NAMES.\n"
            f"  expected: {POLICY_JOINT_NAMES}\n"
            f"  got:      {list(deploy_joint_names)}"
        )

    layout = _resolve_action_layout(deploy_cfg)
    per_joint_scale = layout["per_joint_scale"]
    per_joint_kind = layout["per_joint_kind"]
    target_lo = layout["per_joint_target_lo"]
    target_hi = layout["per_joint_target_hi"]
    action_to_joint = layout["action_to_joint"]

    # Per-joint kp / kd / effort from deploy.yaml (falls back to the hard-coded
    # defaults with a warning on a yaml that predates these fields).
    kp_arr, kd_arr, effort_arr = _per_joint_gains_from_deploy(
        deploy_cfg, per_joint_kind, NUM_JOINTS,
    )

    # Observation scales / per-term clips — from deploy.yaml when available.
    obs_scales, obs_order, term_clips = _parse_obs_terms(deploy_cfg)
    # None = no yaml (decide from checkpoint dims); True/False = authoritative.
    yaml_has_pose_cmd = ("pose_commands" in obs_order) if obs_order else None
    if obs_scales:
        ang_vel_scale = float(obs_scales.get("base_ang_vel", ANG_VEL_SCALE))
        joint_vel_scale = float(obs_scales.get("joint_vel_rel", JOINT_VEL_SCALE))
    else:
        print("[WARN] deploy.yaml has no 'observations' block — using hard-coded "
              f"ANG_VEL_SCALE={ANG_VEL_SCALE}, JOINT_VEL_SCALE={JOINT_VEL_SCALE} "
              "(legacy policy?).")
        ang_vel_scale = ANG_VEL_SCALE
        joint_vel_scale = JOINT_VEL_SCALE

    # Schema-v2 obs-clip contract: per-term clips pre-scale (already in
    # term_clips) and NO global clip. The global +-100 post-scale clip is
    # legacy-only.
    is_v2 = bool(deploy_cfg) and deploy_cfg.get("schema_version") == 2
    if bool(deploy_cfg) and deploy_cfg.get("schema_version") not in (None, 2):
        raise ValueError(
            f"deploy.yaml schema_version={deploy_cfg.get('schema_version')!r} "
            "is not supported by this sim2sim driver (known: 2 and legacy)."
        )
    # RAW policy-output clamp used in training (mjlab RslRlVecEnvWrapper
    # clip_actions). None on legacy descriptors = feed back unclipped.
    raw_action_clip = deploy_cfg.get("raw_action_clip") if deploy_cfg else None
    if raw_action_clip is not None:
        raw_action_clip = float(raw_action_clip)
        print(f"[INFO] Raw action clip: ±{raw_action_clip:g} (training wrapper contract)")
    # history_backfill_first_frame: schema-v2 trainers seed the history with the
    # first live frame. Legacy descriptors keep the sim2sim zero-fill so old
    # policies replay exactly as they were validated.
    backfill_history = bool(deploy_cfg.get("history_backfill_first_frame", False)) \
        if deploy_cfg else False
    # Stacked-history layout the NET wants (term-major for the stock mjlab
    # actor, step-major for legacy HIM/IsaacLab exports). Silent if wrong.
    history_layout = resolve_history_layout(deploy_cfg)
    print(f"[INFO] policy history layout: {history_layout}")

    policy_dt = float(deploy_cfg.get("policy_dt", POLICY_DT)) if deploy_cfg else POLICY_DT
    if abs(policy_dt - POLICY_DT) > 1e-6:
        print(f"[INFO] Using policy_dt={policy_dt}s from deploy.yaml "
              f"(sim2sim default was {POLICY_DT}s).")

    # ----- Load policy -----
    ext = os.path.splitext(args.policy)[1].lower()
    torch_policy = None
    torch_policy_kind = None
    num_one_step_obs = NUM_ONE_STEP_OBS
    num_obs_history = NUM_OBS_HISTORY

    if ext != ".pt":
        raise ValueError(
            f"Unsupported policy format {ext!r} for {args.policy}; "
            "expected a .pt checkpoint."
        )
    (
        torch_policy_kind,
        torch_policy,
        num_one_step_obs,
        inferred_history_length,
    ) = _build_torch_policy(args.policy, legacy=args.legacy, deploy_cfg=deploy_cfg)
    num_obs_history = inferred_history_length * num_one_step_obs

    # Command layout from the (possibly checkpoint-inferred) one-step obs width,
    # cross-checked against deploy.yaml when present.
    if num_one_step_obs == NUM_ONE_STEP_OBS_POSE:
        has_pose_cmd = True
    elif num_one_step_obs == NUM_ONE_STEP_OBS:
        has_pose_cmd = False
    else:
        raise ValueError(
            f"Checkpoint one-step obs width {num_one_step_obs} matches neither the "
            f"{NUM_ONE_STEP_OBS}-d nor the pose-command {NUM_ONE_STEP_OBS_POSE}-d "
            "dhav1w layout — this sim2sim driver doesn't know how to build its obs."
        )
    if yaml_has_pose_cmd is not None and yaml_has_pose_cmd != has_pose_cmd:
        raise ValueError(
            f"deploy.yaml says pose_commands={'present' if yaml_has_pose_cmd else 'absent'} "
            f"but the checkpoint's one-step obs width is {num_one_step_obs} — layout "
            "mismatch between the descriptor and the policy weights."
        )
    # Pose command: the descriptor nominal is the default; an explicit
    # --cmd-pose is clamped into the trained ranges, which the policy has never
    # seen outside of and would fight.
    pose_meta = deploy_cfg.get("pose_command") if deploy_cfg else None
    # Height-command semantics: schema v2 records nominal_height and the command
    # is a DEVIATION around it (neutral = 0); legacy records an absolute triple.
    pose_nominal_height = None
    pose_height_is_deviation = False
    if pose_meta:
        if pose_meta.get("nominal_height") is not None:
            pose_nominal_height = float(pose_meta["nominal_height"])
            pose_height_is_deviation = True
        elif pose_meta.get("nominal"):
            pose_nominal_height = float(pose_meta["nominal"][0])
    if args.cmd_pose is not None:
        cmd_pose_list = [float(v) for v in args.cmd_pose]
    elif pose_meta:
        _nom = pose_meta.get("nominal")
        cmd_pose_list = ([float(v) for v in _nom] if _nom
                         else [0.0, 0.0, 0.0])
    else:
        cmd_pose_list = [0.38, 0.0, 0.0]
    if pose_meta:
        for k, (rng_key, label) in enumerate(
            [("height_range", "height"), ("pitch_range", "pitch"), ("roll_range", "roll")]
        ):
            lo, hi = pose_meta[rng_key]
            if not (lo <= cmd_pose_list[k] <= hi):
                clamped = float(np.clip(cmd_pose_list[k], lo, hi))
                print(f"[WARN] --cmd-pose {label}={cmd_pose_list[k]:g} outside the "
                      f"trained range [{lo:g}, {hi:g}]; clamping to {clamped:g}.")
                cmd_pose_list[k] = clamped
    if has_pose_cmd:
        print(
            "[INFO] 6-D command policy: pose command (height, pitch, roll) = "
            f"({cmd_pose_list[0]:.2f} m, {cmd_pose_list[1]:.2f} rad, {cmd_pose_list[2]:.2f} rad)"
        )
        if pose_meta is None:
            print("[WARN] deploy.yaml has no pose_command metadata (pre-v2 "
                  "descriptor); pose ranges are unvalidated.")
    elif args.cmd_pose is not None:
        print("[INFO] --cmd-pose ignored: 57-d policy has no pose command input.")

    # ----- Load MuJoCo model + index joints/actuators in POLICY order -----
    model = load_model(args.model, args.payload_kg, args.payload_com_z)
    if args.sim_timestep:
        # Set before the decimation is derived below, so the policy rate is
        # preserved and only the solver substep changes.
        model.opt.timestep = float(args.sim_timestep)
    data = mujoco.MjData(model)

    qpos_idx = []
    dof_idx = []
    act_idx = []
    for jn, an in zip(POLICY_JOINT_NAMES, POLICY_ACT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise RuntimeError(f"Joint '{jn}' not in MJCF.")
        qpos_idx.append(model.jnt_qposadr[jid])
        dof_idx.append(model.jnt_dofadr[jid])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        if aid < 0:
            raise RuntimeError(f"Actuator '{an}' not in MJCF.")
        act_idx.append(aid)

    # Vectorised gathers for the per-sim-step control law.
    qpos_idx = np.asarray(qpos_idx, dtype=np.intp)
    dof_idx = np.asarray(dof_idx, dtype=np.intp)
    _is_position_joint = np.asarray(
        [k == "position" for k in per_joint_kind], dtype=bool)

    actuator = ActuatorModel(POLICY_JOINT_NAMES, effort_arr, deploy_cfg, args)
    print(actuator.describe())
    if args.actuator_report:
        return

    _last_contact_w = np.zeros((len(FOOT_GEOM_NAMES), 3))
    _NAN_SLIP = np.full(len(FOOT_GEOM_NAMES), np.nan)
    analytics = None
    # Built only under --analyze, but `_rollout` takes them as required
    # keyword arguments: without these defaults a plain run (no --analyze)
    # crashed in main() with "missing 'contact_probe' and 'self_probe'".
    # Every use inside the rollout is guarded by `analytics is not None`.
    contact_probe = None
    self_probe = None
    if args.analyze:
        # Unlimited joints (the wheels spin continuously) carry a meaningless
        # jnt_range of [0, 0]; report them unbounded so the margin-to-hard-stop
        # metric skips them.
        jrange = []
        for jn in POLICY_JOINT_NAMES:
            _jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if model.jnt_limited[_jid]:
                jrange.append(model.jnt_range[_jid])
            else:
                jrange.append((-np.inf, np.inf))
        jrange = np.array(jrange, dtype=np.float64)
        adir = args.analyze_dir or default_analysis_dir(
            "dhav1w", args.model, args.policy)
        rewards = None
        if args.analyze_rewards:
            env_yaml = os.path.join(
                os.path.dirname(os.path.abspath(args.policy)), "params", "env.yaml")
            rewards = RewardRecomputer(
                env_yaml, POLICY_JOINT_NAMES, default_joint_pos, policy_dt,
                foot_names=FOOT_GEOM_NAMES)
            if rewards.available:
                print(f"[INFO] Rewards: {len(rewards.terms)} terms recomputed"
                      + (f", {len(rewards.unavailable)} unavailable"
                         if rewards.unavailable else ""))
            else:
                print(f"[WARN] Rewards not recomputed: {rewards.error}")
        # Foot sites (wheel centres) enable slip + foot-z capture; missing sites
        # degrade to NaN inside the probe rather than erroring.
        contact_probe = ContactProbe(model, FOOT_GEOM_NAMES,
                                     ["FL", "FR", "RL", "RR"])
        self_probe = SelfContactProbe(model)
        body_mass = float(sum(model.body_mass))
        # ROBOT mass for the cost of transport: the subtree under `base`, which
        # includes a mounted eval payload (a child of base) and excludes any
        # massive terrain body a scene might carry.
        _base_for_mass = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "base")
        robot_mass = (float(model.body_subtreemass[_base_for_mass])
                      if _base_for_mass >= 0 else body_mass)
        analytics = Analytics(
            out_dir=adir, robot="dhav1w", joint_names=POLICY_JOINT_NAMES,
            actuator=actuator, joint_range=jrange,
            dt_sim=model.opt.timestep, dt_policy=policy_dt, args=args,
            rewards=rewards,
            default_joint_pos=default_joint_pos,
            meta={"policy": args.policy, "scene": args.model,
                  "cmd_vel": list(map(float, args.cmd_vel)),
                  "cmd_pose": [float(v) for v in cmd_pose_list],
                  "has_pose_cmd": bool(has_pose_cmd),
                  "pose_nominal_height": pose_nominal_height,
                  "pose_height_is_deviation": pose_height_is_deviation,
                  "actuator_model": args.actuator_model,
                  "raw_action_clip": raw_action_clip,
                  "body_mass": body_mass,
                  "robot_mass": robot_mass})
        analytics.contact_names = list(FOOT_GEOM_NAMES)
        analytics.mu = contact_probe.mu
        print(f"[INFO] Analytics enabled -> {adir}")

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    # ----- Reset to a default standing pose -----
    # Spawn z from deploy.yaml so each policy spawns at its own training-time
    # base height; falls back to 0.42 m on legacy yamls with a warning.
    if args.spawn_z is not None:
        # Needed where terrain is high at the world origin: the training spawn
        # height would leave the robot stuck inside solid geometry.
        spawn_base_z = float(args.spawn_z)
    elif deploy_cfg and "init_pos_z" in deploy_cfg:
        spawn_base_z = float(deploy_cfg["init_pos_z"])
    else:
        spawn_base_z = 0.42
        print(f"[WARN] deploy.yaml has no 'init_pos_z' field — using "
              f"spawn_base_z={spawn_base_z} (legacy policy?).")
    # Terrain-relative spawn: --spawn-surface-z is the ground height under the
    # spawn point, so the robot starts at ITS OWN stance height above whatever it
    # stands on. --spawn-z stays absolute and wins.
    if args.spawn_z is None and args.spawn_surface_z:
        spawn_base_z += float(args.spawn_surface_z)
    mujoco.mj_resetData(model, data)
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    data.qpos[model.jnt_qposadr[bjid] + 0] = float(args.spawn_x)
    data.qpos[model.jnt_qposadr[bjid] + 1] = float(args.spawn_y)
    data.qpos[model.jnt_qposadr[bjid] + 2] = spawn_base_z
    for i in range(NUM_JOINTS):
        data.qpos[qpos_idx[i]] = default_joint_pos[i]
    set_spawn_yaw(model, data, args.spawn_yaw)
    mujoco.mj_forward(model, data)
    if analytics is not None:
        analytics.meta["spawn"] = [float(args.spawn_x), float(args.spawn_y),
                                   float(spawn_base_z)]
        analytics.meta["spawn_yaw"] = float(args.spawn_yaw)
        if args.scenario_json:
            analytics.meta["scenario"] = json.loads(args.scenario_json)
        analytics.meta["payload_kg"] = float(args.payload_kg)
        analytics.meta["payload_com_z"] = float(args.payload_com_z)
    print(f"[INFO] Spawn: base xyz=({args.spawn_x:.2f}, {args.spawn_y:.2f}, "
          f"{spawn_base_z:.4f}) m, "
          f"default_joint_pos[0:4]={default_joint_pos[:4].tolist()}")

    # ----- Roll out -----
    obs_history = np.zeros(num_obs_history, dtype=np.float32)
    # False until the first post-reset frame: that frame is replicated into every
    # history slot (both trainers' reset semantics) instead of shifting into
    # zeros the policy never saw in training.
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    recorder = None
    if args.replay_out:
        if args.duration is None:
            raise ValueError("--replay-out requires --duration to bound the stream.")
        recorder = ReplayRecorder(
            args.replay_out, NUM_JOINTS, num_one_step_obs, num_obs_history
        )
    # Diagnostic base-kinematics trace (--trace-out).
    trace_rows: list = []
    _WHEEL_BODY_IDS = []
    for _wn in ("FL_wheel_link", "FR_wheel_link", "RL_wheel_link", "RR_wheel_link"):
        _wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _wn)
        if _wid >= 0:
            _WHEEL_BODY_IDS.append(_wid)
    # Per-joint targets, indexed by POLICY_JOINT_NAMES position: position joints
    # carry an absolute target [rad], velocity joints a target [rad/s].
    # Initialised to the default pose / zero respectively.
    targets = default_joint_pos.copy()
    # Last two applied actions, for the action_rate / smoothness reward terms.
    from collections import deque
    _act_hist = deque([np.zeros(NUM_JOINTS, dtype=np.float32)] * 2, maxlen=2)
    for i in range(NUM_JOINTS):
        if per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    cmd_vel = np.array(args.cmd_vel, dtype=np.float32)
    _sched = []
    if getattr(args, "cmd_schedule", None):
        for part in args.cmd_schedule.split(";"):
            if part.strip():
                t0, v = part.split(":")
                _sched.append((float(t0), [float(x) for x in v.split(",")]))
        _sched.sort(key=lambda e: e[0])
        if _sched and _sched[0][0] <= 0.0:
            cmd_vel[:3] = _sched[0][1]
    cmd_pose = np.array(cmd_pose_list, dtype=np.float32)
    rc = None
    if args.rc is not None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import rc_teleop
        rc_path = args.rc if os.path.isabs(args.rc) else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.rc)
        # rc_config.json if present, else the radio's built-in preset (OpenTX / EdgeTX), else generic
        rc_cfg, rc_src = rc_teleop.RCConfig.for_device(rc_path, args.rc_device)
        rc_cfg.limits_from_deploy(deploy_cfg)
        rc = rc_teleop.RCCommand(rc_cfg, args.rc_device, args.rc_max_scale)
        cmd_vel[:] = 0.0
        print(f"[INFO] RC layout: {rc_src}"
              + (f"; ARM = axis {rc_cfg.arm_axis} {'high' if rc_cfg.arm_on_value > 0 else 'low'}"
                 if rc_cfg.arm_axis >= 0 else f"; ARM = button {rc_cfg.arm_button}" if rc_cfg.arm_button >= 0 else ""))
        print(f"[INFO] RC control: {args.rc_device} '{rc.js.name}', "
              f"{'connected' if rc.js.connected else 'NOT CONNECTED (command 0 until it is)'}; "
              f"vx {rc_cfg.vx_min}..{rc_cfg.vx_max * rc.max_scale:.2f}, vy +-{rc_cfg.vy_max}, "
              f"wz +-{rc_cfg.wz_max}")

    sim_dt = model.opt.timestep
    decimation = max(1, int(round(policy_dt / sim_dt)))
    max_steps = int(args.duration / sim_dt) if args.duration is not None else None

    if args.video_out and args.duration is None:
        raise ValueError("--video-out requires --duration to bound the recording.")

    renderer = None
    frames = []
    chase_cam = None
    auto_cam = None
    if args.video_out:
        # Enlarge the offscreen framebuffer (MuJoCo default 640x480; asking the
        # renderer for more than the framebuffer fails at GL-context init).
        model.vis.global_.offwidth = 960
        model.vis.global_.offheight = 540
        renderer = mujoco.Renderer(model, width=args.video_width,
                                   height=args.video_height)
        if args.track_cam and args.cam_mode == "auto":
            # Side-switching chase cam: behind-right-above while climbing, in
            # front while descending, so stairs never occlude the robot.
            auto_cam = AutoChaseCam(model, base_id, args)
            print(f"[INFO] Auto chase cam: climb az/el/d="
                  f"{args.cam_climb_azimuth:.0f}/{args.cam_climb_elevation:.0f}/"
                  f"{args.cam_climb_distance or args.cam_distance:.1f}, descend az/el/d="
                  f"{args.cam_descend_azimuth:.0f}/{args.cam_descend_elevation:.0f}/"
                  f"{args.cam_descend_distance or args.cam_distance:.1f}, flat({args.cam_flat_view}) az/el/d="
                  f"{auto_cam.flat_pose[0]:.0f}/{auto_cam.flat_pose[1]:.0f}/{auto_cam.flat_pose[2]:.1f}"
                  f"{', yaw-following' if args.cam_yaw_follow else ''}")
        elif args.track_cam:
            # Static chase cam (tracks the base, orbits by az/el).
            model.vis.global_.fovy = args.cam_fovy
            chase_cam = mujoco.MjvCamera()
            chase_cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            chase_cam.trackbodyid = base_id
            chase_cam.distance = args.cam_distance
            chase_cam.elevation = args.cam_elevation
            chase_cam.azimuth = args.cam_azimuth

    viewer = None
    if args.viewer:
        from mujoco import viewer as _mj_viewer
        viewer = _mj_viewer.launch_passive(model, data)
        if args.track_cam:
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
    hud = (VelocityHud(model, base_id, window_s=args.hud_window)
           if viewer is not None and not args.no_hud else None)

    import time as _time
    wall_start = _time.perf_counter()
    sim_anchor = data.time
    last_sim_time = data.time

    print(f"[INFO] sim_dt={sim_dt}s, policy_dt={policy_dt}s, decimation={decimation}")
    leg_idx_for_print = [i for i, k in enumerate(per_joint_kind) if k == "position"]
    wheel_idx_for_print = [i for i, k in enumerate(per_joint_kind) if k == "velocity"]
    if leg_idx_for_print:
        leg0 = leg_idx_for_print[0]
        wheel0 = wheel_idx_for_print[0]
        print(
            f"[INFO] leg_scale[hip,thigh,calf]="
            f"{per_joint_scale[leg_idx_for_print[0]]:.3f}/"
            f"{per_joint_scale[leg_idx_for_print[1]]:.3f}/"
            f"{per_joint_scale[leg_idx_for_print[2]]:.3f}, "
            f"wheel_scale={per_joint_scale[wheel0]:.3f}"
        )
        print(
            f"[INFO] leg PD kp={kp_arr[leg0]:.1f}, kd={kd_arr[leg0]:.2f}, "
            f"effort={effort_arr[leg0]:.1f} N·m  |  "
            f"wheel kd={kd_arr[wheel0]:.2f}, effort={effort_arr[wheel0]:.1f} N·m"
        )
    duration_str = f"{args.duration}s" if args.duration is not None else "open-ended"
    print(f"[INFO] cmd_vel={cmd_vel.tolist()}, duration={duration_str}")

    push_vec = None
    if args.push_force_n is not None:
        push_dir = np.asarray(args.push_dir, dtype=np.float64)
        push_dir = push_dir / max(np.linalg.norm(push_dir), 1e-9)
        push_vec = push_dir * args.push_force_n
        print(f"[INFO] push: {args.push_force_n:.1f} N along {push_dir.tolist()} "
              f"from t={args.push_start_s:.2f}s to t={args.push_start_s + args.push_dur_s:.2f}s")
        if analytics is not None:
            analytics.meta["push"] = {
                "force_n": float(args.push_force_n),
                "dir": [float(v) for v in push_dir],
                "start_s": float(args.push_start_s),
                "dur_s": float(args.push_dur_s),
            }

    push_vel_vec = None
    push_vel_applied = False
    base_dof_adr = model.jnt_dofadr[bjid]
    if args.push_vel_mps is not None:
        push_vel_dir = np.asarray(args.push_vel_dir, dtype=np.float64)
        push_vel_dir = push_vel_dir / max(np.linalg.norm(push_vel_dir), 1e-9)
        push_vel_vec = push_vel_dir * args.push_vel_mps
        print(f"[INFO] velocity kick: {args.push_vel_mps:.2f} m/s along "
              f"{push_vel_dir.tolist()} at t={args.push_vel_start_s:.2f}s")

    return SimpleNamespace(**locals())


def _rollout(*, _NAN_SLIP, _WHEEL_BODY_IDS, _act_hist, _is_position_joint,
        _last_contact_w, _time, act_idx, action_to_joint, actuator, analytics,
        ang_vel_scale, args, auto_cam, backfill_history, base_dof_adr, base_id,
        chase_cam, cmd_pose, cmd_vel, contact_probe, data, decimation,
        default_joint_pos, dof_idx, frames, has_pose_cmd, history_primed, i,
        is_v2, joint_vel_scale, kd_arr, kp_arr, last_action, last_sim_time,
        legacy_jvel_perm, max_steps, model, num_obs_history, num_one_step_obs,
        obs_history, per_joint_kind, per_joint_scale, push_vec, push_vel_applied,
        push_vel_vec, qpos_idx, raw_action_clip, recorder, renderer, self_probe,
        sim_anchor, target_hi, target_lo, targets, term_clips, torch_policy,
        torch_policy_kind, trace_rows, viewer, wall_start, history_layout,
        hud=None, rc=None, _sched=(), policy_dt=POLICY_DT, **_unused):
    """The serial rollout loop.

    Keywords are build_context's locals; **_unused swallows the setup-only ones.
    """
    ps = 0
    step = 0
    debug_dump_remaining = 5
    while True:
        if max_steps is not None and step >= max_steps:
            break

        if data.time + 1e-6 < last_sim_time:
            print(f"[INFO] Reset detected (sim time jumped {last_sim_time:.2f}s → {data.time:.2f}s). "
                  "Re-anchoring wall clock and clearing policy history.")
            wall_start = _time.perf_counter()
            sim_anchor = data.time
            obs_history = np.zeros(num_obs_history, dtype=np.float32)
            history_primed = False
            last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
            targets = default_joint_pos.copy()
            # Stateful policies (deploy.yaml ``policy_state``) drop their
            # internal history too; stateless ones export a no-op reset.
            if callable(getattr(torch_policy, "reset", None)):
                torch_policy.reset()
            for i in range(NUM_JOINTS):
                if per_joint_kind[i] == "velocity":
                    targets[i] = 0.0
            ps = 0
        last_sim_time = data.time

        if step % decimation == 0:
            if rc is not None:   # RC transmitter -> command, in place (every user sees it)
                cmd_vel[:] = rc.update(policy_dt)   # ramps in sim time, like final.pt's own limits
            elif _sched:
                _cur = [c for (t0, c) in _sched if t0 <= data.time + 1e-9]
                if _cur:
                    cmd_vel[:3] = _cur[-1]
            jpos = np.array([data.qpos[qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = _rot_from_quat(data.xquat[base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)

            # joint_pos_rel: zero the freely-spinning wheel positions
            # (mirrors mdp.joint_pos_rel_without_wheel).
            joint_pos_rel = jpos - default_joint_pos
            for j in WHEEL_COLUMN_IDX:
                joint_pos_rel[j] = 0.0

            jvel_for_obs = jvel[legacy_jvel_perm] if legacy_jvel_perm is not None else jvel

            # Per-term processing mirrors the training obs manager:
            # raw -> clip (per-term, from deploy.yaml) -> scale.
            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            # Single-step obs in the trained term order; pose_cmd appended LAST
            # for 6-D-command policies (57-d -> 60-d).
            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, ang_vel_scale),
                _term("projected_gravity", proj_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_for_obs, joint_vel_scale),
                _term("last_action", last_action),
            ]
            if has_pose_cmd:
                parts.append(_term("pose_commands", cmd_pose))
            current_obs = np.concatenate(parts).astype(np.float32)
            if analytics is not None:
                if analytics.obs_lo is None:
                    _ns = [("velocity_commands", 1.0),
                           ("base_ang_vel", ang_vel_scale),
                           ("projected_gravity", 1.0),
                           ("joint_pos_rel", 1.0),
                           ("joint_vel_rel", joint_vel_scale),
                           ("last_action", 1.0)]
                    if has_pose_cmd:
                        _ns.append(("pose_commands", 1.0))
                    analytics.set_obs_bounds(
                        _ns, [len(x) for x in parts], term_clips)
                analytics.log_obs(current_obs)

            first_frame = not history_primed
            if first_frame:
                # A recursive estimator must not inherit the previous
                # scenario's latent: the carry is episode state.
                _est = getattr(torch_policy, "estimator", None)
                if hasattr(_est, "reset"):
                    _est.reset()
                # Both trainers' reset semantics: every slot holds the first
                # live frame, not zeros.
                if backfill_history:
                    obs_history = np.tile(current_obs, num_obs_history // num_one_step_obs)
                else:
                    obs_history = np.concatenate([
                        current_obs,
                        obs_history[: num_obs_history - num_one_step_obs],
                    ]).astype(np.float32)
                history_primed = True
            else:
                # Per-step shift: newest at the front, drop the oldest.
                obs_history = np.concatenate([
                    current_obs,
                    obs_history[: num_obs_history - num_one_step_obs],
                ]).astype(np.float32)
            if not is_v2:
                # Legacy-only global clip; schema v2 uses per-term clips
                # (applied above) and no post-scale global clip.
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            # `obs_history` is kept step-major/newest-first (the recorder and
            # the analytics bounds read it that way); the NET gets whatever
            # layout deploy.yaml says it was trained on.
            net_in = _policy_input(
                obs_history, history_layout, num_one_step_obs, has_pose_cmd)
            import torch
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                if torch_policy_kind == "mlp":
                    a = torch_policy.act_inference(obs_t)
                else:  # jit
                    a = torch_policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)

            if debug_dump_remaining > 0:
                # MuJoCo xquat is [w,x,y,z]; print [x,y,z,w] so the rl_runner
                # side (which sees [x,y,z,w]) is directly comparable.
                xq = data.xquat[base_id]
                quat_xyzw = np.array([xq[1], xq[2], xq[3], xq[0]], dtype=np.float32)
                debug_dump_remaining -= 1
                tick = 5 - debug_dump_remaining
                np.set_printoptions(precision=4, suppress=True, linewidth=200)
                print(f"\n[sim2sim DUMP tick={tick}] ----- raw inputs -----")
                print(f"  cmd_vel = {cmd_vel}")
                print(f"  quat    = {quat_xyzw}  (x,y,z,w)")
                print(f"  gyro    = {ang_vel}  (rad/s, body — rot.T @ cvel[:3])")
                print(f"  q       = {jpos}")
                print(f"  dq      = {jvel}")
                print(f"  last_in = {last_action - actions if False else last_action}")  # before this tick's update
                # Note: we update last_action below; what fed *this* obs is the
                # value before this update (still in `last_action` at obs-build).
                print(f"[sim2sim DUMP tick={tick}] ----- obs vector (newest at front, {num_one_step_obs}-d step) -----")
                print(f"  step    = {current_obs}")
                print(f"[sim2sim DUMP tick={tick}] ----- policy output -----")
                print(f"  action  = {actions}")

            # Raw-action clamp: mjlab's RslRlVecEnvWrapper clamps the policy
            # output to +-clip_actions BEFORE env.step, so in training both the
            # stored last_action obs and the applied targets saw the clamped
            # value. Legacy runs (raw_action_clip=None) fed back unclipped.
            actions_raw = actions.copy()
            if raw_action_clip is not None:
                actions = np.clip(actions, -raw_action_clip, raw_action_clip)
            last_action = actions.copy()

            # Per-joint target update: ``actions`` is in action-vector order and
            # ``action_to_joint[a]`` is the POLICY_JOINT_NAMES slot it drives.
            for a in range(NUM_JOINTS):
                j = int(action_to_joint[a])
                if per_joint_kind[j] == "position":
                    raw = float(actions[a])
                    raw_target = float(default_joint_pos[j]) + raw * float(per_joint_scale[j])
                    targets[j] = float(np.clip(raw_target, target_lo[j], target_hi[j]))
                else:  # velocity
                    raw = float(actions[a])
                    raw_target = raw * float(per_joint_scale[j])
                    targets[j] = float(np.clip(raw_target, target_lo[j], target_hi[j]))

            if recorder is not None:
                recorder.record(
                    step=ps, reset=first_frame,
                    quat_wxyz=data.xquat[base_id], gyro=ang_vel,
                    q=jpos, dq=jvel, cmd_vel=cmd_vel,
                    cmd_pose=cmd_pose if has_pose_cmd else np.zeros(3, dtype=np.float32),
                    one_step_obs=current_obs, obs_history=obs_history,
                    actions=actions[:NUM_JOINTS], targets=targets,
                )

            if analytics is not None:
                _v = root_link_lin_vel_b(data, base_id, rot).astype(np.float64)
                _n = len(POLICY_JOINT_NAMES)
                _ar = np.zeros(_n); _ac = np.zeros(_n)
                _ar[:min(_n, actions_raw.size)] = actions_raw[:_n]
                _ac[:min(_n, actions.size)] = actions[:_n]
                analytics.log_policy(
                    data.time, _ar, _ac, targets, cmd_vel[:3], _v,
                    ang_vel.astype(np.float64), data.xpos[base_id][2],
                    _rpy_from_rot(rot),
                    pos_xy=data.xpos[base_id][:2])
                if analytics.rewards is not None and analytics.rewards.available:
                    _rv = analytics.rewards.step(
                        lin_vel_b=_v, ang_vel_b=ang_vel, proj_grav=proj_grav,
                        joint_pos=jpos, joint_vel=jvel,
                        torque=data.qfrc_actuator[dof_idx],
                        action=_ac, prev_action=_act_hist[-1],
                        prev_prev_action=_act_hist[-2],
                        base_pos_w=data.xpos[base_id],
                        base_quat_wxyz=data.xquat[base_id],
                        cmd_twist=cmd_vel[:3],
                        cmd_pose=cmd_pose if has_pose_cmd else np.zeros(3, np.float32),
                        episode_step=ps, terminated=False,
                        contact_forces=_last_contact_w,
                        foot_site_vel_w=contact_probe.site_vel_w(model, data))
                    analytics.log_reward(data.time, _rv)
                _act_hist.append(np.asarray(_ac, dtype=np.float32).copy())


            ps += 1
            if args.trace_out is not None:
                _lv = root_link_lin_vel_b(data, base_id, rot).astype(np.float32)
                # pitch from projected gravity: g_b[0] = sin(pitch); nose-up < 0
                _pitch = float(np.degrees(np.arcsin(np.clip(proj_grav[0], -1.0, 1.0))))
                _wz = [float(data.xpos[wid][2]) for wid in _WHEEL_BODY_IDS] if _WHEEL_BODY_IDS else [0.0]
                trace_rows.append((
                    float(data.time), float(data.xpos[base_id][0]),
                    float(data.xpos[base_id][2]), float(_lv[0]),
                    float(cmd_vel[0]), _pitch,
                    float(np.mean(np.abs(jvel[WHEEL_COLUMN_IDX]))), float(min(_wz)),
                ))
            if ps % 25 == 0:
                lin_vel = root_link_lin_vel_b(data, base_id, rot).astype(np.float32)
                h = float(data.xpos[base_id][2])
                wheel_speed_mean = float(np.mean(np.abs(jvel[WHEEL_COLUMN_IDX])))
                print(
                    f"ps={ps} t={data.time:.2f} h={h:.3f} "
                    f"vel=[{lin_vel[0]:.2f},{lin_vel[1]:.2f}] "
                    f"yaw_rate={ang_vel[2]:.2f} wheel|w|={wheel_speed_mean:.2f} "
                    f"act=[{actions.min():.2f},{actions.max():.2f}]"
                    + (f"  | {rc.status()}" if rc is not None else "")
                )

        # Apply per-joint torques: PD on position joints, velocity-target
        # damping on velocity joints (as the training DelayedPDActuator +
        # ImplicitActuator pair). The torque cap comes from the actuator model
        # (DC motor torque-speed curve by default), so it falls with joint speed
        # as in training; effort_limit stays the continuous bound.
        _q = data.qpos[qpos_idx]
        _dq = data.qvel[dof_idx]
        # Velocity joints: targets[i] is a velocity target and stiffness is 0,
        # so the kp term drops out and kd alone tracks velocity.
        tau_des = np.where(
            _is_position_joint,
            kp_arr * (targets - _q) + kd_arr * (-_dq),
            kd_arr * (targets - _dq),
        )
        tau_app, _tau_lo, _tau_hi = actuator.clip(tau_des, _dq)
        _sim_row_recorded = False
        if analytics is not None:
            _cn, _ct, _cw = contact_probe.read(model, data)
            _last_contact_w = _cw
            # Slip stays NaN: the FL/FR/RL/RR sites sit at the wheel CENTRE, so
            # site_speed is hub speed (~vehicle speed when rolling), not contact
            # slip -- sliding is measured by the friction-cone metrics. The sites
            # still provide foot z for the oscillation bands.
            _sim_row_recorded = analytics.log_sim(
                data.time, _q, _dq, tau_des, tau_app, _tau_lo, _tau_hi,
                contact=(_cn, _ct, _NAN_SLIP),
                foot_z=contact_probe.site_pos_w(data)[:, 2],
                self_contacts=self_probe.read(model, data),
                contact_nz=contact_probe.nz_weighted)
        for i in range(NUM_JOINTS):
            if act_idx[i] >= 0 and np.isfinite(tau_app[i]):
                data.ctrl[act_idx[i]] = float(tau_app[i])

        if push_vec is not None:
            in_window = args.push_start_s <= data.time < args.push_start_s + args.push_dur_s
            data.xfrc_applied[base_id, :3] = push_vec if in_window else 0.0

        if push_vel_vec is not None and not push_vel_applied and data.time >= args.push_vel_start_s:
            data.qvel[base_dof_adr:base_dof_adr + 3] += push_vel_vec
            push_vel_applied = True

        mujoco.mj_step(model, data)

        # What MuJoCo really applied this step. Read after mj_step so it
        # reflects the ctrl just written, and only when the matching sim row was
        # kept, so the two logs stay row-aligned under --analyze-decim.
        if _sim_row_recorded:
            analytics.log_applied_actual(data.qfrc_actuator[dof_idx])

        if renderer and step % (decimation * 2) == 0:
            if auto_cam is not None:
                renderer.update_scene(data, camera=auto_cam.update(data))
            elif chase_cam is not None:
                renderer.update_scene(data, camera=chase_cam)
            elif args.track_cam:
                renderer.update_scene(data, camera="tracking")
            else:
                renderer.update_scene(data)
            frames.append(renderer.render().copy())

        if viewer is not None:
            if step % decimation == 0:
                if hud is not None:
                    hud.update(data, cmd_vel)
                    hud.draw(viewer)
                viewer.sync()
                if not viewer.is_running():
                    break
            target_wall = wall_start + (data.time - sim_anchor)
            now = _time.perf_counter()
            if now < target_wall:
                _time.sleep(target_wall - now)

        step += 1

    if viewer is not None:
        viewer.close()
    if rc is not None:
        rc.close()
    if recorder is not None:
        recorder.close()
    if args.trace_out is not None and trace_rows:
        os.makedirs(os.path.dirname(args.trace_out) or ".", exist_ok=True)
        header = "t,base_x,base_z,vfwd_body,cmd_vx,pitch_deg,mean_wheel_speed,min_wheel_z"
        np.savetxt(args.trace_out, np.array(trace_rows, dtype=np.float32),
                   delimiter=",", header=header, comments="")
        print(f"[INFO] Trace written: {args.trace_out} ({len(trace_rows)} rows)")

    if frames and args.video_out:
        import imageio
        os.makedirs(os.path.dirname(args.video_out) or ".", exist_ok=True)
        imageio.mimwrite(args.video_out, frames, fps=25)
        print(f"[INFO] Video written: {args.video_out} ({len(frames)} frames)")

    mean_v = data.xpos[base_id][:2] / max(data.time, 1e-6)
    if analytics is not None:
        # Named self-contact pairs + tightest clearance pair (whole run, settle
        # included); the self_collision metrics block reads them from meta.
        analytics.meta["self_contact_pairs"] = dict(sorted(
            self_probe.pair_counts.items(), key=lambda kv: -kv[1])[:8])
        analytics.meta["self_clearance_pair"] = self_probe.min_clearance_pair
        out = analytics.write()
        print(f"[INFO] Analysis written: {out}/  "
              f"(summary.md, metrics.json, report.pdf, plots/)")

    print(f"[INFO] Final: t={data.time:.2f}s, base_height={data.xpos[base_id][2]:.3f}m, "
          f"displacement=({data.xpos[base_id][0]:.2f}, {data.xpos[base_id][1]:.2f})m, "
          f"mean v=({mean_v[0]:.2f}, {mean_v[1]:.2f}) m/s")



def main():
    args = _build_parser().parse_args()
    _rollout(**vars(build_context(args)))

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        sys.exit(0)
