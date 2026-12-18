"""Model loading for the sim2sim eval drivers.

Shared by scripts/sim2sim_mujoco.py (legged dhav1) and
scripts/sim2sim_mujoco_dhav1w.py (wheeled dhav1w) so the two stay in step.
"""

from __future__ import annotations

import math

import mujoco

PAYLOAD_BODY = "eval_payload"
# Roughly a 20 x 16 x 10 cm crate. Only the mass and its height matter to the
# dynamics: the geom never collides with anything.
PAYLOAD_HALF_SIZE = (0.10, 0.08, 0.05)


def load_model(path: str, payload_kg: float = 0.0,
               payload_com_z: float = 0.10) -> mujoco.MjModel:
    """Compile ``path``, optionally carrying a payload rigidly on the base.

    The payload is a rigid CHILD BODY of ``base``, not a free body held by a
    weld constraint -- which is what the legacy scene_*_payload.xml files do.
    A free body adds 7 qpos / 6 qvel to the model and shifts the joint indices
    the policy's observation contract is built on; a child body leaves nq, nv
    and nu untouched and puts the mass exactly where it was asked for.

    ``payload_com_z`` is measured in the base body frame, so +0.10 m is 10 cm
    above the base origin -- matching the training-time payload band, whose
    COM offset t3 runs to +0.10 m (PAYLOAD_T3_RANGE in dhav1w/env_cfgs.py).
    """
    if not payload_kg:
        return mujoco.MjModel.from_xml_path(path)
    spec = mujoco.MjSpec.from_file(path)
    base = spec.body("base")
    if base is None:
        raise RuntimeError(f"{path}: no body named 'base' to mount a payload on")
    body = base.add_body(name=PAYLOAD_BODY,
                         pos=[0.0, 0.0, float(payload_com_z)])
    geom = body.add_geom(name=f"{PAYLOAD_BODY}_geom",
                         type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=list(PAYLOAD_HALF_SIZE),
                         contype=0, conaffinity=0,
                         rgba=[0.9, 0.4, 0.1, 1.0])
    geom.mass = float(payload_kg)
    return spec.compile()


def set_spawn_yaw(model: mujoco.MjModel, data: mujoco.MjData,
                  yaw_rad: float, joint_name: str = "floating_base") -> None:
    """Rotate the base about world z by ``yaw_rad`` at spawn.

    Needed by the descent rows: a scenario that walks DOWN a staircase spawns
    on the top landing facing -x, which is a spawn attribute, not a command.
    """
    if not yaw_rad:
        return
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise RuntimeError(f"no free joint named {joint_name!r}")
    adr = model.jnt_qposadr[jid]
    half = 0.5 * float(yaw_rad)
    data.qpos[adr + 3] = math.cos(half)
    data.qpos[adr + 4] = 0.0
    data.qpos[adr + 5] = 0.0
    data.qpos[adr + 6] = math.sin(half)


def add_scene_args(parser) -> None:
    """Register the payload / spawn-yaw flags on a driver's ArgumentParser."""
    parser.add_argument("--payload-kg", type=float, default=0.0,
                        help="Rigidly mount this much extra mass (kg) on the "
                             "base before compiling. 0 disables.")
    parser.add_argument("--payload-com-z", type=float, default=0.10,
                        help="Payload centre-of-mass height above the base "
                             "origin (m), in the base frame. Default 0.10 m, "
                             "the top of the training payload band.")
    parser.add_argument("--sim-timestep", type=float, default=None,
                        help="Override the scene's solver timestep (s). The "
                             "wheeled MJCF runs at 5e-4 (2 kHz); the control "
                             "decimation is re-derived from this, so the "
                             "policy still runs at its own rate. Changes "
                             "contact-solver fidelity - measure before using.")
    parser.add_argument("--scenario-json", type=str, default=None,
                        help="JSON blob of this rollout's terrain context "
                             "(family, riser_m, height_m, "
                             "attitude_ref_pitch_abs_rad, zero_cmd, ...). "
                             "Recorded into metrics.json under meta.scenario "
                             "and used by the per-scenario metrics in "
                             "the per-scenario metrics to know what terrain they "
                             "are grading.")
    parser.add_argument("--spawn-surface-z", type=float, default=0.0,
                        help="Height of the terrain SURFACE at the spawn point "
                             "(m). The base spawns this far above the policy's "
                             "own training stance height (deploy.yaml's "
                             "init_pos_z), so a row can be placed on a stair "
                             "tread or mid-ramp without hard-coding a base "
                             "height per policy. Ignored if --spawn-z is given, "
                             "which is absolute.")
    parser.add_argument("--spawn-yaw", type=float, default=0.0,
                        help="Base spawn yaw (rad) about world z. Use pi to "
                             "spawn facing -x, e.g. at the top of a staircase "
                             "for a descent row.")
