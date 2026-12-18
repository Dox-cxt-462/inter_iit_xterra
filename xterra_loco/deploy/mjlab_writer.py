"""Write a ``params/deploy.yaml`` for mjlab training runs.

Schema-identical to the descriptor :mod:`xterra_loco.deploy.isaaclab_writer`
emits, so consumers read mjlab and IsaacLab runs through the same code path:
per-joint action scales, kp/kd/effort, the ordered policy obs contract, spawn
height and control rate all come from the run itself rather than defaults.

``observations`` term names are emitted under the IsaacLab canonical names
(``velocity_commands``/``joint_pos_rel``/…); the mjlab cfg-dict keys
(``command``/``joint_pos``/…) are just different labels for the same tensors.

Schema v2 (``schema_version: 2``) contract:

* ``history_size`` is the TOTAL number of stacked frames the policy input
  holds; the deprecated ``history_length`` alias means PAST frames
  (= ``history_size - 1``) so legacy ``length + 1`` consumers stay correct.
  mjlab's obs-group ``history_length`` is already the total frame count, so
  we emit ``history_size = H`` and ``history_length = H - 1``.
* ``history_layout`` names how the stacked frames are laid out in the policy
  input vector. mjlab flattens each obs term's history buffer oldest->newest
  and concatenates PER TERM, and the stock ``MLPModel`` actor eats that vector
  verbatim, so mjlab runs emit ``term_major_oldest_first``::

      [cmd_t0..cmd_t5, angvel_t0..angvel_t5, ..., pose_t0..pose_t5]

  A descriptor with NO ``history_layout`` field is a legacy HIM/IsaacLab run
  and means ``step_major_newest_first`` (``[frame_t, frame_t-1, ...]``, each
  frame all terms) — the layout the deleted HIM estimator was trained on.
  Consumers MUST honour this: feeding the wrong layout produces silent garbage,
  never an error.
* ``history_backfill_first_frame: true``: on reset every history slot is
  seeded with the first live frame (mjlab ``CircularBuffer`` first-append
  semantics), not zeros.
* ``raw_action_clip`` is the symmetric bound the RAW policy output was
  clamped to during training (null = unclamped).
* ``pose_command`` carries the base-pose trained bounds plus the reference
  ``nominal_height`` the height command deviates from (null when the run has
  no base-pose command term). The height command is a DEVIATION in metres,
  0 = nominal; ``height_range`` is in that same frame.
* ``twist_command.lin_vel_x`` is the forward envelope the policy has
  ACTUALLY trained against: ``[-min(reverse_max, cap), cap]`` with ``cap`` the
  speed curriculum's live forward cap. The runner rewrites the file on every
  checkpoint save, so it tracks the newest ``model_<N>.pt``. The step-0
  command range (``(-0.8, 0.8)`` at the curriculum floor) is NOT the trained
  envelope. ``lin_vel_x_curriculum`` is the box the curriculum ramps toward
  (``[-reverse_max, x_max]``).
* ``policy_input_dim`` / ``policy_output_dim``: the deployed policy is a
  black box ``raw obs history (history_size x num_one_step_obs) -> actions``.
  Any internal estimator (and the width of its policy head) is an
  implementation detail of ``final.pt`` and is deliberately not described
  here; consumers feed exactly ``policy_input_dim`` values.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# mjlab actor-obs key -> IsaacLab canonical deploy.yaml name.
_OBS_NAME_MAP = {
    "command": "velocity_commands",
    "joint_pos": "joint_pos_rel",
    "joint_vel": "joint_vel_rel",
    "actions": "last_action",
}


def _resolve_per_joint(value, joint_names: list[str], what: str) -> list[float]:
    """Resolve a scalar / {regex: value} mapping to a per-joint list."""
    if isinstance(value, (int, float)):
        return [float(value)] * len(joint_names)
    if isinstance(value, dict):
        out = []
        for jn in joint_names:
            for pat, v in value.items():
                if pat == jn or re.fullmatch(pat, jn):
                    out.append(float(v))
                    break
            else:
                raise RuntimeError(f"no {what} entry matches joint {jn!r}")
        return out
    raise RuntimeError(f"unsupported {what} spec type {type(value).__name__}")


def _per_joint_actuator_params(entity_cfg, joint_names: list[str]) -> dict[str, list]:
    """kp / kd / effort per joint from the entity's actuator cfgs.

    Also carries the torque-speed model when the actuator has one
    (``DcMotorActuatorCfg``): ``saturation_effort`` (stall torque) and
    ``velocity_limit`` (no-load speed), both JOINT-side — the space the
    actuator clips in, so a geared joint like the DHAV-1 knee reports 2x the
    motor torque and half the motor speed. Consumers need these to reproduce
    the training torque limit instead of assuming a flat effort cap.
    """
    actuators = getattr(getattr(entity_cfg, "articulation", None), "actuators", None) or ()
    out: dict[str, list] = {
        "stiffness": [], "damping": [], "effort_limit": [],
        "kind": [], "saturation_effort": [], "velocity_limit": [], "brake_law": [],
    }
    for jn in joint_names:
        matched = None
        for act in actuators:
            for expr in getattr(act, "target_names_expr", ()):  # regex over joint names
                if expr == jn or re.fullmatch(expr, jn):
                    matched = act
                    break
            if matched is not None:
                break
        if matched is None:
            raise RuntimeError(f"no actuator cfg matches joint {jn!r}")
        # Velocity actuators (e.g. dhav1w wheels) carry no stiffness — the
        # drive is pure damping toward the velocity target; kp = 0 matches the
        # deploy-side implicit-velocity-drive convention.
        out["stiffness"].append(float(getattr(matched, "stiffness", 0.0) or 0.0))
        out["damping"].append(float(matched.damping))
        out["effort_limit"].append(float(matched.effort_limit))
        sat = getattr(matched, "saturation_effort", None)
        v_nl = getattr(matched, "velocity_limit", None)
        if sat is not None and v_nl is not None:
            out["kind"].append("dc_motor")
            out["saturation_effort"].append(float(sat))
            out["velocity_limit"].append(float(v_nl))
            # cl 51: "flip" = braking clipped by the mirrored curve.
            out["brake_law"].append(str(getattr(matched, "brake_law", "flat")))
        else:
            # Ideal PD / builtin drive: flat torque cap, no torque-speed droop.
            out["kind"].append("ideal_pd")
            out["saturation_effort"].append(None)
            out["velocity_limit"].append(None)
            out["brake_law"].append(None)
    return out


def _serialize_obs_terms(actor_group_cfg) -> list[dict]:
    """Ordered policy obs terms with canonical names, scale, clip, noise."""
    out = []
    for name, term in actor_group_cfg.terms.items():
        entry: dict = {
            "name": _OBS_NAME_MAP.get(name, name),
            "func": getattr(term.func, "__name__", str(term.func)),
        }
        if term.scale is not None:
            entry["scale"] = (
                float(term.scale)
                if isinstance(term.scale, (int, float))
                else list(term.scale)
            )
        if term.clip is not None:
            entry["clip"] = [float(term.clip[0]), float(term.clip[1])]
        if term.noise is not None:
            noise_out = {"type": type(term.noise).__name__}
            for attr in ("n_min", "n_max", "mean", "std"):
                v = getattr(term.noise, attr, None)
                if v is not None:
                    noise_out[attr] = float(v)
            entry["noise"] = noise_out
        params_out = {
            k: v for k, v in (term.params or {}).items()
            if isinstance(v, (str, int, float, bool))
        }
        if params_out:
            entry["params"] = params_out
        out.append(entry)
    return out


def _speed_curriculum(cfg) -> dict | None:
    """Params of a forward speed curriculum term (one with ``x_max``), if any."""
    for term in (getattr(cfg, "curriculum", None) or {}).values():
        params = getattr(term, "params", None) or {}
        if "x_max" in params:
            return params
    return None


def dump_deploy_descriptor(
    env: "ManagerBasedRlEnv",
    log_dir: str,
    num_one_step_obs: int | None = None,
    raw_action_clip: float | None = None,
) -> None:
    """Write ``<log_dir>/params/deploy.yaml`` for an mjlab velocity run."""
    import yaml

    cfg = env.cfg
    robot = env.scene["robot"]
    entity_cfg_ = cfg.scene.entities["robot"]
    actuator_cfgs = getattr(getattr(entity_cfg_, "articulation", None), "actuators", None) or ()

    def _actuated(jn: str) -> bool:
        return any(
            expr == jn or re.fullmatch(expr, jn)
            for act in actuator_cfgs
            for expr in getattr(act, "target_names_expr", ())
        )

    # Model joint order minus unactuated joints (e.g. the floating base) —
    # this is the action-vector order the policy emits.
    joint_names = [jn for jn in robot.all_joint_names if _actuated(jn)]

    def _term_joint_names(act_cfg) -> list[str]:
        """The joints an action term drives, in natural model order (mjlab
        resolves actuator_names against model order regardless of pattern
        order — see Entity.find_joints_by_actuator_names)."""
        pats = tuple(getattr(act_cfg, "actuator_names", ()) or ())
        if not pats:
            return list(joint_names)
        return [
            jn
            for jn in joint_names
            if any(p == jn or re.fullmatch(p, jn) for p in pats)
        ]

    # One entry per ActionTerm, declaration order; each term's joint_names /
    # scale cover ONLY that term's joints, so concatenating the per-term blocks
    # reproduces the policy's flat action layout (dhav1w interleaves position
    # and velocity terms per leg).
    actions_block: dict = {}
    action_joint_order: list[str] = []
    for term_name, act_cfg in cfg.actions.items():
        scale = getattr(act_cfg, "scale", None)
        if scale is None:
            continue
        term_joints = _term_joint_names(act_cfg)
        action_joint_order.extend(term_joints)
        kind = "position" if "Position" in type(act_cfg).__name__ else (
            "velocity" if "Velocity" in type(act_cfg).__name__ else "other"
        )
        block: dict = {
            "kind": kind,
            "joint_names": term_joints,
            "scale": _resolve_per_joint(scale, term_joints, "action scale"),
            "use_default_offset": bool(getattr(act_cfg, "use_default_offset", True)),
        }
        clip = getattr(act_cfg, "clip", None)
        if clip:
            # {regex: (lo, hi)} -> {joint_name: [lo, hi]} (sim2sim reads by name).
            clip_out = {}
            for jn in term_joints:
                for pat, bounds in clip.items():
                    if pat == jn or re.fullmatch(pat, jn):
                        clip_out[jn] = [float(bounds[0]), float(bounds[1])]
                        break
            if clip_out:
                block["clip"] = clip_out
        actions_block[term_name] = block

    entity_cfg = cfg.scene.entities["robot"]
    gains = _per_joint_actuator_params(entity_cfg, joint_names)

    default_joint_pos = [float(v) for v in robot.data.default_joint_pos[0].tolist()]
    init_pos = getattr(entity_cfg.init_state, "pos", (0.0, 0.0, 0.0))

    actor_group = cfg.observations["actor"]
    sim_dt = float(cfg.sim.mujoco.timestep)
    decimation = int(cfg.decimation)

    # mjlab obs-group history_length is the TOTAL stacked frame count.
    history_size = int(getattr(actor_group, "history_length", 1) or 1)

    # Command metadata (duck-typed over cfg.commands): the deployed
    # controller needs the trained bounds to clamp operator input — neither
    # is recoverable from the obs terms alone.
    #   pose_command:  any cfg exposing default_height + ranges.height/pitch/roll
    #   twist_command: any cfg exposing ranges.lin_vel_x/lin_vel_y/ang_vel_z
    #                  (the trained velocity envelope; the controller refuses
    #                  a configured deploy envelope beyond it)
    pose_command = None
    twist_command = None
    commands_cfg = getattr(cfg, "commands", None) or {}
    for _cname, ccfg in (commands_cfg.items() if hasattr(commands_cfg, "items") else ()):
        ranges = getattr(ccfg, "ranges", None)
        if ranges is None:
            continue
        if (
            pose_command is None
            and getattr(ccfg, "default_height", None) is not None
            and all(hasattr(ranges, a) for a in ("height", "pitch", "roll"))
        ):
            # The height command is a DEVIATION from the nominal stance
            # height: 0 = nominal, height_range in the same frame.
            # `nominal_height` is the reference the deviation applies to —
            # informational, NOT a command value (the nominal command is
            # [0, 0, 0]).
            #
            # The key deliberately REPLACES the pre-2026-07-25
            # `nominal: [h, 0, 0]`, which carried an ABSOLUTE height command.
            # The swap is the compatibility gate: neither a new consumer nor an
            # old one can silently misread the other's descriptor.
            pose_command = {
                "nominal_height": float(ccfg.default_height),
                "height_range": [float(ranges.height[0]), float(ranges.height[1])],
                "pitch_range": [float(ranges.pitch[0]), float(ranges.pitch[1])],
                "roll_range": [float(ranges.roll[0]), float(ranges.roll[1])],
            }
        if (
            twist_command is None
            and all(hasattr(ranges, a)
                    for a in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
        ):
            twist_command = {
                "lin_vel_x": [float(ranges.lin_vel_x[0]), float(ranges.lin_vel_x[1])],
                "lin_vel_y": [float(ranges.lin_vel_y[0]), float(ranges.lin_vel_y[1])],
                "ang_vel_z": [float(ranges.ang_vel_z[0]), float(ranges.ang_vel_z[1])],
            }

    # Forward envelope from the speed curriculum (see module docstring). The
    # live ``ranges.lin_vel_x`` is only the step-0 floor at construction.
    spd = _speed_curriculum(cfg)
    if twist_command is not None and spd is not None:
        x_max = float(spd["x_max"])
        rev = float(spd.get("reverse_max", 1.5))
        cap = getattr(env, "_xt_speed_cap_x", None)
        cap = float(spd.get("x_min", x_max)) if cap is None else float(cap)
        twist_command["lin_vel_x"] = [-min(rev, cap), cap]
        twist_command["lin_vel_x_curriculum"] = [-min(rev, x_max), x_max]

    deploy = {
        "schema_version": 2,
        "joint_names": joint_names,
        # Flat action-vector joint order = per-term joints concatenated in
        # term declaration order. Equals joint_names for single-term robots.
        "action_joint_order": action_joint_order,
        "actions": actions_block,
        "default_joint_pos": default_joint_pos,
        "init_pos_z": float(init_pos[2]),
        "stiffness": gains["stiffness"],
        "damping": gains["damping"],
        "effort_limit": gains["effort_limit"],
        # Torque-speed model, per joint, JOINT-side (optional key: descriptors
        # written before 2026-07-23 omit it and consumers must fall back to a
        # flat effort cap). kind is "dc_motor" or "ideal_pd" per joint; the
        # dc_motor law applied at training time is
        #   v_corner = v_nl * (1 + effort_limit / sat)
        #   v_c      = clamp(dq, -v_corner, +v_corner)
        #   tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
        #   tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
        #   tau      = clamp(tau_desired, tau_min, tau_max)
        "actuator": {
            "kind": gains["kind"],
            "saturation_effort": gains["saturation_effort"],
            "velocity_limit": gains["velocity_limit"],
            # cl 51: per joint "flat" (law above) or "flip" (|tau| <=
            # clamp(sat*(1-|dq|/v_nl), 0, effort_limit) in all quadrants).
            "brake_law": gains["brake_law"],
        },
        "observations": _serialize_obs_terms(actor_group),
        "policy_dt": sim_dt * decimation,
        "decimation": decimation,
        "sim_dt": sim_dt,
        # Canonical v2 field: TOTAL stacked frames. The deprecated alias
        # history_length below means PAST frames (history_size - 1) so
        # legacy "+ 1" consumers keep working against v2 files.
        "history_size": history_size,
        "history_length": history_size - 1,
        # See the module docstring: mjlab's obs manager concatenates each
        # term's own oldest->newest history, so the actor input is term-major.
        "history_layout": "term_major_oldest_first",
        "history_backfill_first_frame": True,
        "num_one_step_obs": num_one_step_obs,
        # Policy I/O as the robot sees it (estimator internals hidden).
        "policy_input_dim": (
            int(num_one_step_obs) * history_size if num_one_step_obs else None
        ),
        "policy_output_dim": len(action_joint_order),
        # Symmetric bound the RAW policy action was clamped to during training
        # (RslRlVecEnvWrapper clip_actions). Per-joint target bounds are
        # raw_action_clip * scale; consumers must use this, not legacy defaults.
        "raw_action_clip": float(raw_action_clip) if raw_action_clip else None,
        "pose_command": pose_command,
        "twist_command": twist_command,
    }
    out_path = os.path.join(log_dir, "params", "deploy.yaml")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(deploy, f, sort_keys=False)
    print(f"[INFO] Wrote deploy descriptor: {out_path}")
