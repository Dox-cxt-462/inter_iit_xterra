#!/usr/bin/env python3
"""Steady forward speed of a checkpoint in the TRAINING env (play, flat, no DR),
with optional physics overrides, to find what separates training physics from
the evaluator (changelog 29).

    python scripts/mjlab/speed_probe.py boba/model_9999.pt
    python scripts/mjlab/speed_probe.py boba/model_9999.pt --dt 0.0005 --impratio 100 --iters 100 --solimp-width 0.001

Prints the mean body-frame vx over the measurement window (cmd held at --cmd).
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--cmd", type=float, default=9.5)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=None, help="physics timestep (policy dt stays 0.02)")
    ap.add_argument("--impratio", type=float, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--ls-iters", type=int, default=None)
    ap.add_argument("--solimp-width", type=float, default=None, help="wheel contact solimp[2]")
    ap.add_argument("--integrator", default=None, choices=("euler", "implicitfast"))
    ap.add_argument("--drop-events", nargs="*", default=[],
                    help="play-mode events to remove, e.g. encoder_bias wheel_rolling_friction")
    ap.add_argument("--hfield", type=float, default=None,
                    help="flat ground as ONE heightfield tile with this bump amplitude [m] (0 = flat hfield)")
    ap.add_argument("--bumps", type=float, default=None,
                    help="plane + sphere bumps (evaluator style), max cap height [m]")
    ap.add_argument("--bump-density", type=float, default=3.3)
    ap.add_argument("--bump-tile", type=float, default=24.0)
    ap.add_argument("--enable", nargs="*", default=[], help="MuJoCo enable flags, e.g. multiccd")
    ap.add_argument("--one-tile", type=float, default=None, help="flat ground as ONE box tile of this size [m]")
    ap.add_argument("--track", action="store_true", help="print env 0 position every 0.2 s")
    ap.add_argument("--plane", action="store_true", help="infinite plane instead of generated tiles")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    cfg = dhav1w_highspeed_env_cfg(play=True, flat_only=True)
    cfg.scene.num_envs = a.num_envs
    if cfg.scene.terrain.terrain_generator.border_width > 0:  # box tiles
        cfg.scene.terrain.terrain_generator.border_width = 200.0
    if a.hfield is not None:
        from mjlab.terrains import HfRandomUniformTerrainCfg
        g = cfg.scene.terrain.terrain_generator
        g.size, g.num_rows, g.num_cols, g.border_width = (300.0, 300.0), 1, 1, 0.0
        g.sub_terrains = {"probe": HfRandomUniformTerrainCfg(
            proportion=1.0, noise_range=(0.0, max(a.hfield, 1e-4)), noise_step=max(a.hfield / 4, 1e-4),
            downsampled_scale=0.2, horizontal_scale=0.2, vertical_scale=min(0.005, max(a.hfield / 4, 1e-4)))}
    if a.bumps is not None:
        from xterra_loco.mjlab.terrains import PlaneBumpsTerrainCfg
        g = cfg.scene.terrain.terrain_generator
        g.size, g.num_rows, g.num_cols, g.border_width = (a.bump_tile, a.bump_tile), 1, 1, 0.0
        g.difficulty_range = (1.0, 1.0)
        g.sub_terrains = {"probe": PlaneBumpsTerrainCfg(
            proportion=1.0, cap_range=(0.02, a.bumps), density=a.bump_density)}
    if a.enable:
        cfg.sim.mujoco.enableflags = tuple(a.enable)
    if a.one_tile:
        g = cfg.scene.terrain.terrain_generator
        g.size, g.num_rows, g.num_cols, g.border_width = (a.one_tile, a.one_tile), 1, 1, 0.0
    if a.plane:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.events.pop("randomize_terrain", None)
    for ev in a.drop_events:
        cfg.events.pop(ev, None)
    m = cfg.sim.mujoco
    if a.dt is not None:
        m.timestep = a.dt
        cfg.decimation = max(1, round(0.02 / a.dt))
    if a.impratio is not None:
        m.impratio = a.impratio
    if a.iters is not None:
        m.iterations = a.iters
    if a.ls_iters is not None:
        m.ls_iterations = a.ls_iters
    if a.integrator is not None:
        m.integrator = a.integrator
    if a.solimp_width is not None:
        coll = cfg.scene.entities["robot"].collisions[0]
        coll.solimp = {k: (*v[:2], a.solimp_width) for k, v in coll.solimp.items()}
    print(f"[probe] dt {m.timestep} decimation {cfg.decimation} impratio {m.impratio} "
          f"iters {m.iterations} ls {m.ls_iterations} integrator {m.integrator} "
          f"solimp {cfg.scene.entities['robot'].collisions[0].solimp} events {list(cfg.events)}")

    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device=a.device)
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    actor = runner.alg.get_policy()
    uw = env.unwrapped
    robot, cmd = uw.scene["robot"], uw.command_manager.get_term("twist")
    cmd.cfg.ranges.lin_vel_x = (a.cmd, a.cmd)
    uw.reset()
    actor.reset()
    if a.track:
        tg = uw.scene.terrain
        print(f"[track] env0 origin {tg.env_origins[0].tolist()}")
    obs = env.get_observations()
    steps, settle = int(a.seconds / 0.02), int(a.settle_s / 0.02)
    vx, n, falls, trace = 0.0, 0, 0, []
    for t in range(steps):
        cmd.vel_command_b[:, 0] = a.cmd
        cmd.vel_command_b[:, 1:] = 0.0
        cmd.is_standing_env[:] = False
        with torch.no_grad():
            obs, _, dones, _ = env.step(policy(obs))
        actor.reset(dones)
        falls += int(dones.sum())
        v = robot.data.root_link_lin_vel_b[:, 0]
        if t % 50 == 0:
            trace.append(f"{t * 0.02:.0f}s:{float(v.mean()):.2f}")
        if a.track and t % 10 == 0:
            p = robot.data.root_link_pos_w[0]
            print(f"[track] t {t*0.02:5.1f} x {float(p[0]):7.2f} y {float(p[1]):6.2f} z {float(p[2]):.3f} vx {float(v[0]):.2f}")
        if t >= settle:
            vx += float(v.sum())
            n += v.numel()
    print("[probe] vx trace " + " ".join(trace))
    print(f"[probe] steady vx {vx / max(n, 1):.2f} m/s (t > {a.settle_s:.0f} s, {a.num_envs} envs, resets {falls})")


if __name__ == "__main__":
    main()
