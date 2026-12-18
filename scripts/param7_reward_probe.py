#!/usr/bin/env python3
"""Changelog 65: does the param7 training env pay for moving?

Builds the REAL training env (same task, same XTERRA_* settings as
train_param7.sh: run it through ``train_param7.sh --reward-probe``) and rolls
out two behaviours under the training command distribution:

  policy  a checkpoint's deterministic actions (default: param6, which moves)
  stand   zero actions (default joint pose, wheels still)

For each it reports the mean reward per second, every term's mean (weighted,
per second), the termination reasons and the tracked speed. If standing earns
as much as moving, a from-scratch run can settle into standing; the margin and
the terms that make it are printed.

    VARIANT=C bash scripts/train_param7.sh --reward-probe [--steps 600] [--envs 48]
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict

import sys
from pathlib import Path

# The bundle's own code first (a cluster venv may not have xterra_loco installed; cl 65h).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"


def rollout(env, act_fn, steps: int) -> dict:
    u = env.unwrapped
    rm, tm = u.reward_manager, u.termination_manager
    names = list(rm.active_terms)
    sums = torch.zeros(len(names))
    pos = torch.zeros(len(names))
    peak = torch.zeros(len(names))
    vmin = torch.full((len(names),), float("inf"))
    vmax = torch.full((len(names),), float("-inf"))
    total = 0.0
    dones = {k: 0 for k in tm.active_terms}
    resets = 0
    speed_err, speed_n = 0.0, 0
    obs = env.get_observations()
    for _ in range(steps):
        with torch.inference_mode():
            actions = act_fn(obs)
        obs, rew, done, extras = env.step(actions)
        total += float(rew.mean()) / u.step_dt
        sums += rm._step_reward.mean(dim=0).cpu()
        pos += rm._step_reward.clamp(min=0).mean(dim=0).cpu()
        peak = torch.maximum(peak, rm._step_reward.abs().amax(dim=0).cpu())
        vmin = torch.minimum(vmin, rm._step_reward.amin(dim=0).cpu())
        vmax = torch.maximum(vmax, rm._step_reward.amax(dim=0).cpu())
        for k in dones:
            dones[k] += int(tm.get_term(k).sum())
        resets += int(done.sum())
        cmd = u.command_manager.get_command("twist")
        v = u.scene["robot"].data.root_link_lin_vel_b
        moving = cmd[:, :2].norm(dim=1) > 0.2
        if bool(moving.any()):
            speed_err += float((cmd[moving, :2] - v[moving, :2]).norm(dim=1).mean())
            speed_n += 1
    n_ep = steps * u.num_envs / (u.max_episode_length_s / u.step_dt)
    return {"reward_per_s": total / steps, "terms": dict(zip(names, (sums / steps).tolist())),
            "pos": dict(zip(names, (pos / steps).tolist())), "peak": dict(zip(names, peak.tolist())),
            "signed": [n for n, lo, hi in zip(names, vmin.tolist(), vmax.tolist()) if lo < -1e-6 and hi > 1e-6],
            "dones": dones, "resets": resets, "env_steps": steps * u.num_envs,
            "xy_err": speed_err / max(speed_n, 1), "episodes_equiv": n_ep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--checkpoint", default="param6/model_11099.pt")
    ap.add_argument("--json", default=None, help="cl 67: also write both rollouts' numbers to this file")
    ap.add_argument("--roll-on-policy", action="store_true",
                    help="cl 67f: the checkpoint's leg actions (its own posture control) with the "
                         "wheel actions replaced by the scripted rolling speeds")
    ap.add_argument("--skid-on-policy", type=float, default=0.0,
                    help="cl 67h: on turn-on-the-spot commands replace the checkpoint's wheel actions by a "
                         "skid turn (right - left = this many rad/s per rad/s of yaw command); else unchanged")
    ap.add_argument("--roll", action="store_true",
                    help="cl 67f: 'policy' = scripted pure rolling (legs at the default pose, wheels at "
                         "c_x / r, left/right differential for c_wz); no checkpoint is loaded")
    ap.add_argument("--non-strict", action="store_true",
                    help="cl 67: load a checkpoint without the run's extra buffers (e.g. the hip gate)")
    ap.add_argument("--cap", type=float, default=None,
                    help="force the forward command cap (default: the run's start)")
    a = ap.parse_args()

    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from xterra_loco.mjlab.rl.runner import _WARM_START_LOAD_CFG

    torch.manual_seed(0)
    env_cfg = load_env_cfg(TASK)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = a.envs
    if a.cap is not None:
        lo = env_cfg.commands["twist"].ranges.lin_vel_x[0]
        env_cfg.commands["twist"].ranges.lin_vel_x = (lo, a.cap)
    dev = os.environ.get("PROBE_DEVICE", "cpu")
    base = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
    os.environ.pop("XTERRA_WARM_START", None)
    runner = load_runner_cls(TASK)(env, asdict(agent_cfg), None, dev)
    if a.skid_on_policy > 0.0:
        from xterra_loco.mjlab.rl.models import ACTOR_HISTORY, ACTOR_TERM_DIMS
        cmd_lo = (ACTOR_HISTORY - 1) * ACTOR_TERM_DIMS[0]
        runner.load(a.checkpoint, load_cfg=dict(_WARM_START_LOAD_CFG), strict=not a.non_strict); base.common_step_counter = 0   # cl 67p: as a warm start does (runner.py); load() restores the donor's counter
        base_skid = runner.get_inference_policy(device=dev)

        def policy(o):
            c = o["actor"][:, cmd_lo:cmd_lo + 3]
            act = base_skid(o).clone()
            spin = (c[:, 2].abs() > 0.15) & (c[:, 0].abs() < 0.3) & (c[:, 1].abs() < 0.05)
            half = 0.5 * a.skid_on_policy * c[:, 2]
            for i, sgn in ((3, -1.0), (11, -1.0), (7, 1.0), (15, 1.0)):     # FL, RL left; FR, RR right
                act[:, i] = torch.where(spin, (sgn * half) / 5.0, act[:, i])
            return act.clamp(-9.0, 9.0)
    elif a.roll or a.roll_on_policy:
        from xterra_loco.mjlab.rl.models import ACTOR_HISTORY, ACTOR_TERM_DIMS
        cmd_lo = (ACTOR_HISTORY - 1) * ACTOR_TERM_DIMS[0]          # newest command in the term-major history
        r_wheel, half_track, skid = 0.086, 0.198, 1.5

        base_policy = None
        if a.roll_on_policy:
            runner.load(a.checkpoint, load_cfg=dict(_WARM_START_LOAD_CFG), strict=not a.non_strict); base.common_step_counter = 0   # cl 67p: as a warm start does (runner.py); load() restores the donor's counter
            base_policy = runner.get_inference_policy(device=dev)

        def policy(o):
            c = o["actor"][:, cmd_lo:cmd_lo + 3]
            w = c[:, 0:1] / r_wheel
            dw = c[:, 2:3] * half_track * skid / r_wheel
            act = (base_policy(o).clone() if base_policy is not None
                   else torch.zeros(c.shape[0], 16, device=c.device))
            act[:, [3, 11]] = (w - dw) / 5.0                         # FL, RL (left)
            act[:, [7, 15]] = (w + dw) / 5.0                         # FR, RR (right)
            return act.clamp(-9.0, 9.0)
        if a.roll:
            a.checkpoint = "scripted-roll"
    else:
        runner.load(a.checkpoint, load_cfg=dict(_WARM_START_LOAD_CFG), strict=not a.non_strict); base.common_step_counter = 0   # cl 67p: as a warm start does (runner.py); load() restores the donor's counter
        policy = runner.get_inference_policy(device=dev)
    cap = base.command_manager.get_term("twist").cfg.ranges.lin_vel_x
    print(f"[probe] {a.envs} envs x {a.steps} steps; forward command range {cap}")

    res = {}
    for name, fn in (("policy", lambda o: policy(o)),
                     ("stand", lambda o: torch.zeros(a.envs, base.action_manager.total_action_dim, device=dev))):
        env.reset()
        res[name] = rollout(env, fn, a.steps)
        r = res[name]
        print(f"[probe] {name:6s}: reward {r['reward_per_s']:+.3f}/s   tracking xy err {r['xy_err']:.3f} m/s   "
              f"resets {r['resets']} in {r['env_steps']} env-steps")
        print("         terminations: " + ", ".join(f"{k} {v}" for k, v in r["dones"].items() if v))
    if a.json:
        import json
        with open(a.json, "w") as f:
            json.dump({"checkpoint": a.checkpoint, **res}, f, indent=1)
    p, s = res["policy"], res["stand"]
    print(f"\n[probe] moving minus standing: {p['reward_per_s'] - s['reward_per_s']:+.3f} reward/s "
          f"({'moving pays' if p['reward_per_s'] > s['reward_per_s'] else 'STANDING PAYS MORE'})")
    diff = sorted(((p["terms"][k] - s["terms"][k], k) for k in p["terms"]), key=lambda x: x[0])
    print("[probe] terms that favour STANDING (policy - stand < 0), largest first:")
    for d, k in diff[:12]:
        if d < 0:
            print(f"   {k:32s} {d:+.4f}   (policy {p['terms'][k]:+.4f}, stand {s['terms'][k]:+.4f})")
    print("[probe] terms that favour MOVING, largest first:")
    for d, k in diff[::-1][:10]:
        if d > 0:
            print(f"   {k:32s} {d:+.4f}   (policy {p['terms'][k]:+.4f}, stand {s['terms'][k]:+.4f})")
    for name in ("policy", "stand"):
        t = res[name]["terms"]
        top = sorted(t.items(), key=lambda kv: -kv[1])[:8]
        print(f"[probe] {name}: raw sum of terms {sum(t.values()):+.3f}/s (env reward {res[name]['reward_per_s']:+.3f}/s);"
              " largest: " + ", ".join(f"{k} {v:+.2f}" for k, v in top))
    for name in ("policy", "stand"):
        pk = sorted(res[name]["peak"].items(), key=lambda kv: -kv[1])[:6]
        print(f"[probe] {name}: largest single-step |term| (per s): " + ", ".join(f"{k} {v:.1f}" for k, v in pk))
    signed = sorted(set(res["policy"]["signed"]) | set(res["stand"]["signed"]))
    print(f"[probe] terms seen with BOTH signs: {', '.join(signed) or 'none'}")
    new = ("knee_fold_barrier", "hip_barrier", "height_floor", "nose_dive_limit",
           "front_axle_ahead", "track_width_band", "speed_drop")
    print("[probe] param7 terms (policy / stand): " +
          ", ".join(f"{k} {p['terms'].get(k, 0):+.3f}/{s['terms'].get(k, 0):+.3f}" for k in new))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
