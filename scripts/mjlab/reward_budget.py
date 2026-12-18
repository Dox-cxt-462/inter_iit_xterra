#!/usr/bin/env python3
"""Per-term reward rate of a checkpoint in the TRAINING env at pinned forward
commands: reward per second (weight x term) for every active term, plus the
speed reached and p95 joint speed as a share of no-load speed.

    python scripts/mjlab/reward_budget.py <run>/model_N.pt 5 7 9
    python scripts/mjlab/reward_budget.py param6/model_11099.pt 9   # default net = param6

Play mode, flat terrain, no pushes, no domain randomization. Set the same
``XTERRA_*`` network switches the run was trained with. Two things differ
from plain play mode, on purpose:

* the terrain border is 200 m (play uses 10 m; at 6 m/s the robots drive off
  it within a few seconds and every number is then a free fall);
* the reward parameters the speed curriculum keeps in sync with its cap
  (``std_max``, ``max_progress_rate``, the linear-kernel scale) are set for
  ``--cap`` (default 9.5), because the curriculum does not run in play mode.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import mjlab.tasks  # noqa: F401,E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import (  # noqa: E402
    dhav1w_highspeed_env_cfg,
)

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
NOLOAD = {"thigh": 24.3353, "calf": 12.1677, "wheel": 45.0}  # dyno curve (cl 36)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("speeds", type=float, nargs="*", default=[7.0, 9.0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=48)
    ap.add_argument("--settle", type=int, default=200, help="steps before measuring")
    ap.add_argument("--measure", type=int, default=200, help="steps measured")
    ap.add_argument("--cap", type=float, default=9.5, help="speed-curriculum cap to emulate")
    a = ap.parse_args()
    dev = a.device

    env_cfg = dhav1w_highspeed_env_cfg(play=True, flat_only=True)
    env_cfg.scene.num_envs = a.num_envs
    if env_cfg.scene.terrain.terrain_generator.border_width > 0:  # box tiles (XTERRA_PLANE_GROUND=0)
        env_cfg.scene.terrain.terrain_generator.border_width = 200.0
    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device=dev)
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    actor = runner.alg.get_policy()

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd = uw.command_manager.get_term("twist")
    rm = uw.reward_manager
    names = list(rm.active_terms)
    jn = list(robot.joint_names)
    grp = {k: [i for i, n in enumerate(jn) if k in n] for k in NOLOAD}

    # What the speed curriculum would have set at this cap.
    for name, ratio, floor in (("track_lin_vel_x", 0.40, 0.40),
                               ("track_avg_lin_vel_xy", 0.30, 0.27)):
        if name in names:  # a lean table (XTERRA_LEAN=1) may drop it
            rm.get_term_cfg(name).params["std_max"] = max(floor, ratio * a.cap)
    rm.get_term_cfg("directional_progress").params["max_progress_rate"] = max(1.0, a.cap)
    rm.get_term_cfg("track_lin_vel_x_lin").params["scale"] = max(5.0, a.cap - 2.0)
    uw._xt_speed_cap_x = a.cap

    def pin(v: float) -> None:
        cmd.cfg.ranges.lin_vel_x = (v, v)
        cmd.cfg.ranges.lin_vel_y = (0.0, 0.0)
        cmd.cfg.ranges.ang_vel_z = (0.0, 0.0)
        for k in ("rel_standing_envs", "rel_heading_envs", "rel_forward_envs",
                  "rel_world_envs", "rel_spin_envs", "rel_shift_envs", "rel_acs_envs"):
            if hasattr(cmd.cfg, k):
                setattr(cmd.cfg, k, 0.0)
        cmd.cfg.heading_command = False

    rows = {}
    for v in a.speeds:
        pin(v)
        uw.reset()
        actor.reset()                       # no-op for the windowed actor
        obs = env.get_observations()
        acc = torch.zeros(len(names), device=dev)
        vx, n, resets = 0.0, 0, 0
        util = {k: [] for k in grp}
        for t in range(a.settle + a.measure):
            cmd.vel_command_b[:, 0] = v
            cmd.vel_command_b[:, 1:] = 0.0
            cmd.is_standing_env[:] = False
            with torch.no_grad():
                act = policy(obs)
            obs, _, dones, _ = env.step(act)
            actor.reset(dones)
            if t >= a.settle:
                ok = uw.episode_length_buf > 50
                resets += int(dones.sum())
                acc += rm._step_reward[ok].sum(0)
                n += int(ok.sum())
                vx += float(robot.data.root_link_lin_vel_b[ok, 0].sum())
                for k, idx in grp.items():
                    util[k].append(robot.data.joint_vel[ok][:, idx].abs().flatten())
        n = max(n, 1)
        rows[v] = (vx / n, dict(zip(names, (acc / n).tolist())), resets,
                   {k: float(torch.cat(u).quantile(0.95)) / NOLOAD[k] for k, u in util.items()})

    sp = a.speeds
    print(f"\n# {a.checkpoint}   (reward per second = weight x term; cap {a.cap})")
    print("term".ljust(30) + "".join(f"cmd {v:>4.1f}".rjust(11) for v in sp))
    print("speed reached (m/s)".ljust(30) + "".join(f"{rows[v][0]:11.2f}" for v in sp))
    print("episode ends while measuring".ljust(30) + "".join(f"{rows[v][2]:11d}" for v in sp))
    for k in grp:
        print(f"{k} p95|dq| / no-load".ljust(30)
              + "".join(f"{rows[v][3][k] * 100:10.0f}%" for v in sp))
    for k in sorted(names, key=lambda k: rows[sp[-1]][1][k]):
        vals = [rows[v][1][k] for v in sp]
        if max(abs(x) for x in vals) >= 0.005:
            print(k.ljust(30) + "".join(f"{x:11.3f}" for x in vals))
    print("TOTAL".ljust(30) + "".join(f"{sum(rows[v][1].values()):11.3f}" for v in sp))
    if any(rows[v][2] for v in sp):
        print("[WARN] episodes ended inside the measurement window: the numbers "
              "above mix in falls / resets.")


if __name__ == "__main__":
    main()
