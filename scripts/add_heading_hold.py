#!/usr/bin/env python3
"""Changelog 66u: wrap an exported final.pt in a straight-line heading hold.

Same law as the G240PH2 submission's wrapper (read from its TorchScript):
while the command says "go straight" (|w_z cmd| < wz_dead and |v_x cmd| >=
min_vx) the wrapper integrates the yaw-rate error from the IMU,

    err <- clamp((err + (w_z_meas - w_z_cmd) * dt) * straight, -e_max, e_max)
    w_z_cmd' = w_z_cmd + clamp(-kp * err, -cap, cap) * straight

and hands the policy the corrected yaw command, so a heading error picked up
during the launch is steered back instead of turning into metres of sideways
drift. Nothing changes for turning, sideways-only or standing commands.

The policy alone cannot do this: it sees 20 frames (0.4 s) of history and no
absolute yaw. The state resets with the policy (explicit reset() and the
automatic reset on an all-zero last_action slice, like StatefulHistoryPolicy).

    python scripts/add_heading_hold.py in/final.pt out/final.pt [--deploy out/deploy.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml

# obs layout of the 60-d frame: command 3 | ang vel (x0.25) 3 | gravity 3 |
# joint pos 16 | joint vel 16 | last action 16 | pose command 3
# (literal indices inside forward(): TorchScript rejects module-level ints)
WZ_CMD, VX_CMD, GYRO_Z = 2, 0, 5
LA_LO, LA_HI = 41, 57


class HeadingHold(nn.Module):
    def __init__(self, inner: torch.jit.ScriptModule, kp: float, cap: float, e_max: float,
                 wz_dead: float, min_vx: float, gyro_scale: float, dt: float):
        super().__init__()
        self.inner = inner
        self.kp = float(kp)
        self.cap = float(cap)
        self.e_max = float(e_max)
        self.wz_dead = float(wz_dead)
        self.min_vx = float(min_vx)
        self.gyro_scale = float(gyro_scale)
        self.dt = float(dt)
        self.register_buffer("err", torch.zeros(1, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.err.shape[0] != obs.shape[0]:
            self.err = torch.zeros(obs.shape[0], 1, dtype=obs.dtype, device=obs.device)
        fresh = (obs[:, 41:57] == 0.0).all(dim=1, keepdim=True)
        err = torch.where(fresh, torch.zeros_like(self.err), self.err)
        wz_cmd = obs[:, 2:3]
        straight = ((wz_cmd.abs() < self.wz_dead)
                    & (obs[:, 0:1].abs() >= self.min_vx)).to(obs.dtype)
        wz_meas = obs[:, 5:6] / self.gyro_scale
        err = torch.clamp((err + (wz_meas - wz_cmd) * self.dt) * straight, -self.e_max, self.e_max)
        self.err = err
        corr = torch.clamp(-self.kp * err, -self.cap, self.cap) * straight
        x = torch.cat([obs[:, 0:2], wz_cmd + corr, obs[:, 3:]], dim=1)
        return self.inner(x)

    @torch.jit.export
    def reset(self) -> None:
        self.err = torch.zeros_like(self.err)
        self.inner.reset()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--deploy", type=Path, default=None, help="deploy.yaml to annotate (policy_state.heading_hold)")
    ap.add_argument("--kp", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=0.5)
    ap.add_argument("--e-max", type=float, default=0.5)
    ap.add_argument("--wz-dead", type=float, default=0.05)
    ap.add_argument("--min-vx", type=float, default=1.0)
    ap.add_argument("--gyro-scale", type=float, default=0.25)
    ap.add_argument("--dt", type=float, default=0.02)
    a = ap.parse_args()

    inner = torch.jit.load(str(a.src), map_location="cpu")
    if not hasattr(inner, "reset"):
        raise SystemExit("inner final.pt has no reset(); export it with export_final_fused.py first")
    hh = HeadingHold(inner, a.kp, a.cap, a.e_max, a.wz_dead, a.min_vx, a.gyro_scale, a.dt).eval()
    ts = torch.jit.script(hh)

    # check: identical output when the hold is inactive, finite when active, reset works
    torch.manual_seed(0)
    obs = torch.randn(4, 60) * 0.3
    obs[:, LA_LO:LA_HI] += 0.5
    turn = obs.clone(); turn[:, WZ_CMD] = 0.8
    # ts.inner IS inner (shared history state): reset before each call
    inner.reset(); want = inner(turn)
    ts.reset(); same = torch.allclose(want, ts(turn), atol=1e-6)
    go = obs.clone(); go[:, VX_CMD] = 6.0; go[:, WZ_CMD] = 0.0; go[:, GYRO_Z] = 0.25 * 0.3
    inner.reset(); ts.reset()
    for _ in range(30):
        y = ts(go)
    held = float(ts.err.abs().max())
    ts.reset()
    assert same, "hold changed the output on a turning command"
    assert torch.isfinite(y).all() and abs(held - min(30 * 0.3 * a.dt, a.e_max)) < 1e-4, held
    assert float(ts.err.abs().max()) == 0.0

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    if a.deploy is not None:
        d = yaml.safe_load(open(a.deploy))
        d.setdefault("policy_state", {})["heading_hold"] = {
            "what": "inside final.pt: while |w_z cmd| < wz_dead and |v_x cmd| >= min_vx, the IMU yaw-rate "
                    "error is integrated and fed back into the yaw command (reset with the policy)",
            "kp": a.kp, "cap_rad_s": a.cap, "e_max_rad": a.e_max, "wz_dead": a.wz_dead,
            "min_vx": a.min_vx, "gyro_scale": a.gyro_scale, "dt": a.dt}
        yaml.safe_dump(d, open(a.deploy, "w"), sort_keys=False)
    print(f"heading hold added: {a.out}  (check passed: turning output unchanged, err after 0.6 s {held:.3f} rad, reset ok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
