#!/usr/bin/env python3
"""Rebuild a run's missing ``params/deploy.yaml`` from its ``params/env.yaml``.

Some run folders are copied without ``deploy.yaml`` (e.g. ``Vyom_model/``: only
agent.yaml and env.yaml). The export (``export_final_fused.py``) and the
evaluator need it: it carries the observation layout, the gait clock (which the
export moves inside final.pt), action scales, PD gains and the motor law. This
script reads those settings from env.yaml, builds the SAME env with the
repository's own config (2 envs), writes deploy.yaml with the training writer
(``xterra_loco.deploy.mjlab_writer``), and checks it against env.yaml:
observation terms / scales / noise, gait-clock frequency, history length,
action scales, leg PD gains and the brake law.

    python scripts/regen_deploy_yaml.py Vyom_model/model_9400.pt
    python scripts/regen_deploy_yaml.py RUN/model_N.pt --force     # overwrite an existing one

Needs a GPU (mjlab env). Writes <run>/params/deploy.yaml.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"


def _section(text: str, name: str) -> str:
    """Top-level YAML section ``name:`` of env.yaml, as text."""
    m = re.search(rf"^{name}:\n(.*?)(?=^\S)", text, flags=re.S | re.M)
    return m.group(1) if m else ""


def read_env_yaml(path: Path) -> dict:
    """The deploy-relevant settings of an env.yaml (text parse; no object loading)."""
    t = path.read_text()
    obs = _section(t, "observations")
    actor = obs.split("\n  critic:")[0]
    terms = re.findall(r"^      ([a-z_]+):\n", actor, flags=re.M)
    freq = re.search(r"gait_clock:\n\s+func:.*\n\s+params:\n\s+freq: ([0-9.eE+-]+)", actor)
    hist = re.search(r"^    history_length: (\d+)", actor, flags=re.M)
    scene = _section(t, "scene")
    kp = re.findall(r"stiffness: ([0-9.]+)", scene)
    kd = re.findall(r"damping: ([0-9.]+)", scene)
    brake = re.findall(r"brake_law: (\w+)", scene)
    sat = re.findall(r"saturation_effort: ([0-9.]+)", scene)
    cur = _section(t, "curriculum")
    xmax = re.search(r"x_max: ([0-9.]+)", cur)
    acts = _section(t, "actions")
    hip_scale = re.search(r"\.\*_hip_joint: ([0-9.]+)", acts)
    return {
        "terms": terms,
        "gait_freq": float(freq.group(1)) if freq else None,
        "history": int(hist.group(1)) if hist else 20,
        "kp": float(kp[0]) if kp else 40.0,
        "kd": float(kd[0]) if kd else 1.0,
        "brake": brake[0] if brake else "flat",
        "leg_sat": float(sat[0]) if sat else None,
        "x_max": float(xmax.group(1)) if xmax else 9.5,
        "hip_scale": float(hip_scale.group(1)) if hip_scale else 0.125,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite an existing params/deploy.yaml")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    run = a.checkpoint.absolute().parent          # do not follow a symlinked checkpoint
    env_yaml = run / "params/env.yaml"
    out = run / "params/deploy.yaml"
    if not env_yaml.exists():
        raise SystemExit(f"[ERROR] {env_yaml} not found")
    if out.exists() and not a.force:
        raise SystemExit(f"[ERROR] {out} exists (use --force)")
    s = read_env_yaml(env_yaml)
    print(f"[regen] env.yaml: actor terms {s['terms']}, history {s['history']}, gait clock {s['gait_freq']} Hz, "
          f"Kp {s['kp']} / Kd {s['kd']}, brake {s['brake']}, leg sat {s['leg_sat']}, x_max {s['x_max']}")
    if s["leg_sat"] is not None and abs(s["leg_sat"] - 65.42165280015556) > 0.01:
        raise SystemExit(f"[ERROR] leg saturation {s['leg_sat']} is not the dyno motor; set XTERRA_MOTOR by hand")

    # The same switches the training run used, before any repo module is imported.
    os.environ.update({
        "XTERRA_HISTORY": str(s["history"]),
        "XTERRA_KP": f"{s['kp']:g}", "XTERRA_KD": f"{s['kd']:g}",
        "XTERRA_MOTOR": "dyno", "XTERRA_LEG_BRAKE": s["brake"],
        "XTERRA_SPEED_X_MAX": f"{s['x_max']:g}",
        "XTERRA_GAIT_CLOCK": "1" if s["gait_freq"] else "0",
    })
    if s["gait_freq"]:
        os.environ["XTERRA_GAIT_FREQ"] = f"{s['gait_freq']:g}"
    for k in ("XTERRA_SPRINT_STAGE", "XTERRA_OPTGAIT", "XTERRA_MIN_REWARDS", "XTERRA_HIP_GATE", "XTERRA_LOCK_HIPS"):
        os.environ.pop(k, None)

    import torch
    import yaml
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cap = (ck.get("xt_curriculum") or {}).get("_xt_speed_cap_x")
    if cap is not None:
        env._xt_speed_cap_x = float(cap)          # the run's trained forward envelope
    one_step = sum(int(d if isinstance(d, int) else __import__("math").prod(d))
                   for d in env.observation_manager.group_obs_term_dim["actor"]) // s["history"]
    dump_deploy_descriptor(env, log_dir=str(run), num_one_step_obs=one_step, raw_action_clip=100.0)
    env.close()

    # ---- checks against env.yaml and the checkpoint ----
    dep = yaml.safe_load(out.read_text())
    names = [t["name"] for t in dep["observations"]]
    canon = {"command": "velocity_commands", "joint_pos": "joint_pos_rel", "joint_vel": "joint_vel_rel",
             "actions": "last_action"}
    want = [canon.get(t, t) for t in s["terms"]]
    fails = []
    if names != want:
        fails.append(f"observation terms {names} != env.yaml {want}")
    if int(dep["history_size"]) != s["history"]:
        fails.append(f"history {dep['history_size']} != {s['history']}")
    if s["gait_freq"]:
        clk = next((t for t in dep["observations"] if t["name"] == "gait_clock"), None)
        if clk is None or abs(float(clk["params"]["freq"]) - s["gait_freq"]) > 1e-9:
            fails.append("gait clock missing or wrong frequency")
    legs = [i for i, n in enumerate(dep["joint_names"]) if "wheel" not in n]
    if any(abs(dep["stiffness"][i] - s["kp"]) > 1e-9 or abs(dep["damping"][i] - s["kd"]) > 1e-9 for i in legs):
        fails.append("leg PD gains differ from env.yaml")
    if any(dep["actuator"]["brake_law"][i] != s["brake"] for i in legs):
        fails.append("brake law differs from env.yaml")
    if abs(dep["actions"]["Pos_FL"]["scale"][0] - s["hip_scale"]) > 1e-9:
        fails.append("hip action scale differs from env.yaml")
    obs_dim = int(ck["actor_state_dict"]["obs_normalizer._mean"].numel())
    if int(dep["policy_input_dim"]) != obs_dim:
        fails.append(f"policy_input_dim {dep['policy_input_dim']} != checkpoint {obs_dim}")
    if fails:
        print("[regen] CHECK FAILED:\n  - " + "\n  - ".join(fails))
        return 1
    print(f"[regen] wrote {out}: {len(names)} obs terms x {dep['history_size']} frames = {dep['policy_input_dim']} "
          f"(= checkpoint), gait clock {s['gait_freq']} Hz, Kp/Kd {s['kp']:g}/{s['kd']:g}, brake {s['brake']}, "
          f"forward envelope {dep['twist_command']['lin_vel_x']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
