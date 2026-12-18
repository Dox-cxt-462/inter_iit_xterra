#!/usr/bin/env python3
"""Speed-sweep eval: pin the twist command to fixed forward speeds and measure
achieved body-frame vx. Exposes the real speed ceiling and whether a policy's
good mean tracking hides a failing high-command tail.

Usage:
  python scripts/mjlab/eval_speed_sweep.py <TASK_ID> <checkpoint.pt> [--device cuda:1]
"""
import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("checkpoint")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--settle", type=int, default=180)
    ap.add_argument("--measure", type=int, default=120)
    ap.add_argument("--speeds", default="0.5,1.0,1.5,2.0,2.5,3.0,3.5")
    a = ap.parse_args()
    dev = a.device

    env_cfg = load_env_cfg(a.task, play=True)
    env_cfg.scene.num_envs = a.num_envs
    agent_cfg = load_rl_cfg(a.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(a.task)
    runner = runner_cls(env, asdict(agent_cfg), device=dev)
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd = uw.command_manager.get_term("twist")

    # per-joint torque limits (Nm): hip/thigh 40, calf 80 (gear-10 rating)
    jnames = list(robot.joint_names)
    tlim = torch.tensor(
        [80.0 if "calf" in n else 40.0 for n in jnames], device=dev
    )
    print("# joints:", jnames)
    print("# torque limits:", [float(x) for x in tlim])

    def pin(v):
        # kill sampling lanes and pin every env to (v, 0, 0)
        cmd.cfg.ranges.lin_vel_x = (v, v); cmd.cfg.ranges.lin_vel_y = (0.0, 0.0)
        cmd.cfg.ranges.ang_vel_z = (0.0, 0.0)
        cmd.cfg.rel_standing_envs = 0.0; cmd.cfg.rel_heading_envs = 0.0
        cmd.cfg.rel_forward_envs = 0.0; cmd.cfg.rel_world_envs = 0.0
        if hasattr(cmd.cfg.ranges, "heading"): cmd.cfg.ranges.heading = None
        cmd.cfg.heading_command = False

    speeds = [float(x) for x in a.speeds.split(",")]
    env.get_observations()
    uw.reset()
    print(f"# {a.task}\n# ckpt {a.checkpoint}\n# {a.num_envs} envs, mild-rough play terrain")
    print(f"{'cmd_vx':>7}{'achieved_mean':>14}{'p50':>7}{'p90':>7}{'err_mean':>9}"
          f"{'frac_reach90%':>14}{'fell_frac':>10}")
    for v in speeds:
        pin(v)
        # force the pin onto the live command tensor immediately
        cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1] = 0.0; cmd.vel_command_b[:, 2] = 0.0
        cmd.is_standing_env[:] = False
        ach = []
        fell = 0
        tq = []   # |torque| / limit  (fraction of cap), per step over moving envs
        jv = []   # |joint_vel|
        for t in range(a.settle + a.measure):
            cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1] = 0.0
            cmd.vel_command_b[:, 2] = 0.0
            cmd.is_standing_env[:] = False
            obs = env.get_observations()
            with torch.no_grad():
                act = policy(obs)
            env.step(act)
            if t >= a.settle:
                vx = robot.data.root_link_lin_vel_b[:, 0]
                young = uw.episode_length_buf < 10  # just-reset envs
                fell += int(young.sum().item())
                ok = ~young
                ach.append(vx[ok].detach())
                qf = robot.data.qfrc_actuator[ok]      # (n, nv); leg joints = last 12
                tq.append((qf[:, -tlim.shape[0]:].abs() / tlim).detach())
                jv.append(robot.data.joint_vel[ok].abs().detach())
        A = torch.cat(ach) if ach else torch.zeros(1, device=dev)
        p50 = A.quantile(0.5).item(); p90 = A.quantile(0.9).item()
        reach = (A >= 0.9 * v).float().mean().item()
        print(f"{v:>7.2f}{A.mean().item():>14.3f}{p50:>7.2f}{p90:>7.2f}"
              f"{(v - A).abs().mean().item():>9.3f}{reach:>14.3f}"
              f"{fell/(a.measure*a.num_envs):>10.3f}")
        # torque-saturation report: T = |tau|/limit in [0,1]
        T = torch.cat(tq)          # (samples, 12)
        V = torch.cat(jv)
        frac_sat = (T > 0.9).float().mean().item()          # any joint >90% cap
        per_joint_p99 = T.quantile(0.99, dim=0)             # per-joint 99th pct
        worst = per_joint_p99.max().item()
        print(f"        torque: mean|tau|/cap={T.mean().item():.2f}  "
              f"p99(worst joint)={worst:.2f}  frac_any_joint>90%cap={frac_sat:.3f}  "
              f"max|jvel|={V.max().item():.1f} rad/s")


if __name__ == "__main__":
    main()
