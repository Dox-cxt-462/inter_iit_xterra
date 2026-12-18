"""Config mutations applied by ``scripts/mjlab/train.py`` from CLI flags."""

from __future__ import annotations

import dataclasses


def apply_max_delay(env_cfg, max_delay: int | None) -> None:
    """Force every delayed actuator group's lag range to [0, ``max_delay``]."""
    if max_delay is None:
        return
    n_set = 0
    for entity in (env_cfg.scene.entities or {}).values():
        articulation = getattr(entity, "articulation", None)
        actuators = getattr(articulation, "actuators", None)
        if not actuators:
            continue
        new_actuators = []
        for act in actuators:
            if hasattr(act, "delay_min_lag") and hasattr(act, "delay_max_lag"):
                try:
                    act.delay_min_lag = 0
                    act.delay_max_lag = max_delay
                except dataclasses.FrozenInstanceError:
                    act = dataclasses.replace(
                        act, delay_min_lag=0, delay_max_lag=max_delay
                    )
                n_set += 1
            new_actuators.append(act)
        try:
            articulation.actuators = tuple(new_actuators)
        except dataclasses.FrozenInstanceError:
            pass  # actuators were mutated in place above
    print(f"[INFO][benchmark] actuator delay override: min_lag=0, "
          f"max_lag={max_delay} steps ({n_set} delayed actuator group(s))")


def sync_contact_sensor_history(env_cfg) -> None:
    """Raise contact-sensor history to cover the decimation window.

    Sensor ``history_length`` counts PHYSICS SUBSTEPS; with decimation > 1 a
    brief contact can appear and vanish inside the substep loop, so a shorter
    history silently misses transients (e.g. the ``soft_landing`` impact
    peak). Only sensors with history already enabled are raised, and longer
    histories are never shrunk.
    """
    from mjlab.sensor import ContactSensorCfg

    dec = int(env_cfg.decimation)
    for sensor in env_cfg.scene.sensors or ():
        if isinstance(sensor, ContactSensorCfg):
            hist = getattr(sensor, "history_length", None) or 0
            if 0 < hist < dec:
                print(f"[INFO] sensor {sensor.name!r}: history_length "
                      f"{hist} -> {dec} (decimation window)")
                sensor.history_length = dec


def apply_base_contact_termination(env_cfg, val: bool | None) -> None:
    """Enable (``True``) or remove (``False``) the trunk-contact termination.

    No-op when ``val`` is None, or when enabling on a task without a
    ``trunk_ground_touch`` sensor to build it from.
    """
    if val is None:
        return
    terms = env_cfg.terminations
    if val:
        if "base_contact" not in terms:
            has_trunk = any(
                s.name == "trunk_ground_touch" for s in env_cfg.scene.sensors or ()
            )
            if not has_trunk:
                print("[INFO] --base_contact_termination ignored: task has no "
                      "base_contact termination or trunk_ground_touch sensor")
                return
            from mjlab.managers import TerminationTermCfg
            from mjlab.tasks.velocity import mdp

            terms["base_contact"] = TerminationTermCfg(
                func=mdp.illegal_contact,
                params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
            )
    else:
        terms.pop("base_contact", None)
    print(f"[INFO] base_contact termination = {'ENABLED' if val else 'DISABLED'} "
          "(--base_contact_termination)")


def assert_runtime_invariants(env_cfg, agent_cfg) -> None:
    """Fail fast on configurations the runner cannot honor, and log versions.

    ``auto_reset`` must stay True: the rsl-rl learn loop assumes ``env.step``
    returns post-reset observations for done envs.
    """
    if getattr(env_cfg, "auto_reset", True) is not True:
        raise SystemExit(
            "[ERROR] auto_reset=False is unsupported: the rsl-rl runner "
            "assumes in-step resets (no manual reset path)."
        )
    clip = getattr(agent_cfg, "clip_actions", None)
    if clip is not None:
        print(f"[WARN] clip_actions={clip}: deploy applies per-joint clips "
              "from deploy.yaml, NOT this global box — sim and robot will "
              "differ unless the controller mirrors it.")
    import importlib.metadata as _md

    vers = {}
    for p in ("mjlab", "mujoco-warp", "warp-lang", "rsl-rl-lib"):
        try:
            vers[p] = _md.version(p)
        except _md.PackageNotFoundError:
            vers[p] = "unknown"  # source/PYTHONPATH installs have no dist
    print("[INFO] substrate: " + ", ".join(f"{k}={v}" for k, v in vers.items()))
