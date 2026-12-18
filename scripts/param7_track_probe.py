#!/usr/bin/env python3
"""Changelog 65e: hold fixed commands in the real training env and measure what the robot does.

The training rewards average over every env, so a skill only a minority of envs
practise (sideways, reverse) can fade while its reward rises (local A1: sideways
0.46 -> 0.29 m/s at a 0.5 command while track_lin_vel_y went 0.40 -> 0.48).
This probe builds the env exactly as the run does (call it through
``train_param7.sh --track-probe`` so the XTERRA_* settings match), overrides every
lane, holds each command for 8 s and reports the median body velocity over the
last 3 s on flat tiles. Prints one JSON line prefixed with ``TRACK_PROBE``.

    VARIANT=G bash scripts/train_param7.sh --track-probe CKPT [--envs 64]
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import sys
from pathlib import Path

# The bundle's own code first (a cluster venv may not have xterra_loco installed; cl 65h).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
CMDS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, -0.5, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (3.0, 0.0, 0.0)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=64)
    a = ap.parse_args()
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from xterra_loco.mjlab.rl.runner import _WARM_START_LOAD_CFG

    torch.manual_seed(0)
    dev = os.environ.get("PROBE_DEVICE") or os.environ.get("DEVICE") or "cuda:0"
    cfg = load_env_cfg(TASK)
    rl = load_rl_cfg(TASK)
    cfg.scene.num_envs = a.envs
    base = ManagerBasedRlEnv(cfg=cfg, device=dev)
    env = RslRlVecEnvWrapper(base, clip_actions=rl.clip_actions)
    os.environ.pop("XTERRA_WARM_START", None)
    runner = load_runner_cls(TASK)(env, asdict(rl), None, dev)
    runner.load(a.checkpoint, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
    pol = runner.get_inference_policy(device=dev)
    term = base.command_manager.get_term("twist")
    types = base.scene.terrain.terrain_types if base.scene.terrain is not None else None
    flat = (types == 0) if types is not None else torch.ones(base.num_envs, dtype=torch.bool, device=dev)
    masks = [k for k in dir(term) if k.startswith("is_") and k.endswith("_env")]
    out = {}
    for c in CMDS:
        env.reset()
        obs = env.get_observations()
        tgt = torch.tensor(c, dtype=torch.float32, device=dev)
        acc = torch.zeros(base.num_envs, 3, device=dev)
        n = 0
        alive = torch.ones(base.num_envs, dtype=torch.bool, device=dev)
        for t in range(400):
            for m in masks:
                getattr(term, m)[:] = False
            term.time_left[:] = 1e9
            term.vel_command_b[:] = tgt
            if hasattr(term, "vel_command_w"):
                term.vel_command_w[:] = tgt
            with torch.inference_mode():
                act = pol(obs)
            obs, _, done, _ = env.step(act)
            alive &= ~done.bool()
            if t >= 250:
                d = base.scene["robot"].data
                acc += torch.cat([d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]], 1)
                n += 1
        sel = flat & alive
        med = (acc[sel] / n).median(dim=0).values.tolist() if bool(sel.any()) else [float("nan")] * 3
        out[",".join(f"{x:g}" for x in c)] = {"v": [round(x, 3) for x in med],
                                               "alive_frac": round(float(alive[flat].float().mean()), 3)}
    print("TRACK_PROBE " + json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
