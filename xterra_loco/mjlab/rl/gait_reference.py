"""Changelog 66: the optimal gait as a fixed feed-forward inside the policy.

``scripts/optimal_gait.py`` finds the fastest periodic gait under the real
constraints (flipq motor, Kp 40 / Kd 1, 50 Hz targets, collision limits) as a
two-harmonic sine series per joint group. This module turns that series back
into the 16-d ACTION the gait needs at a given gait phase, so that

    action = GaitReference(obs) + network(obs)

The network only learns the correction (balance, steering, terrain). The
reference is a pure function of two things every policy input frame already
carries (the velocity command and the internal gait clock), so it is written
the same way in training (``HistoryEstimatorModel``), in the reward
(``gait_residual``) and inside ``final.pt`` (``export_final_fused.py``).

Blend: the gait is only worth running above the wheels' own top speed, so its
amplitude follows the commanded forward speed v:
    b(v) = clamp((v - v_lo) / (v_hi - v_lo), 0, 1),
    q*_ref = default + b(v) * (gait(phase) - default),   wheel* = b(v) * 45 rad/s.
Below v_lo the reference is exactly zero (stand / roll / turn / sideways are
all the network's).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn

LEGS = ("FL", "FR", "RL", "RR")
# Joint order inside each leg's 4 actions: hip, thigh, calf, wheel.
DEFAULT_THIGH = (0.65, 0.65, 0.87, 0.87)
DEFAULT_CALF = (-1.44, -1.44, -1.37528, -1.37528)
LEG_SCALE = 0.25        # thigh / calf action scale at Kp 40 (DHAV1W_ACTION_SCALE)
HIP_SCALE = 0.125       # hip abduction action scale
WHEEL_SCALE = 5.0       # wheel action scale (rad/s per unit)
WHEEL_TOP = 45.0


def load_gait(path: str | Path) -> dict:
    """The compact gait description stored in agent.yaml (plain floats)."""
    rec = json.loads(Path(path).read_text())
    p = rec["params"]
    harm = 1
    while f"F_t_a{harm + 1}" in p:
        harm += 1
    coef = []          # [side F/R][joint thigh/calf][c, a1, b1, a2, b2, ...]
    for side in ("F", "R"):
        rows = []
        for j in ("t", "c"):
            row = [p[f"{side}_{j}_c"]]
            for k in range(1, harm + 1):
                row += [p[f"{side}_{j}_a{k}"], p[f"{side}_{j}_b{k}"]]
            rows.append(row)
        coef.append(rows)
    off = [0.0, p["o_FR"] % 1.0, p["o_RL"] % 1.0, p["o_RR"] % 1.0]
    hip = None
    if "F_h_c" in p:            # cl 66l: hip abduction series (mirrored left / right)
        hh = 1
        while f"F_h_a{hh + 1}" in p:
            hh += 1
        hip = []
        for side in ("F", "R"):
            row = [p[f"{side}_h_c"]]
            for k in range(1, hh + 1):
                row += [p[f"{side}_h_a{k}"], p[f"{side}_h_b{k}"]]
            hip.append(row)
    return {"freq": float(p["freq"]), "offsets": off, "harmonics": harm, "coef": coef, "hip": hip,
            "v_lo": float(rec.get("v_lo", 3.0)), "v_hi": float(rec.get("v_hi", rec.get("speed_mps") or 7.0)),
            "source": str(path)}


class GaitReference(nn.Module):
    """obs (term-major, raw) -> 16-d action offset of the optimal gait."""

    def __init__(self, gait: dict, term_dims, term_names, history: int,
                 command_term: str = "command", clock_term: str = "gait_clock") -> None:
        super().__init__()
        names = list(term_names)
        dims = [int(d) for d in term_dims]
        if clock_term not in names:
            raise ValueError("GaitReference needs the gait clock in the actor obs (XTERRA_GAIT_CLOCK=1)")
        off = 0
        starts = {}
        for n, d in zip(names, dims):
            starts[n] = off
            off += d * int(history)
        h = int(history)
        # newest frame of each term
        self.i_vx = starts[command_term] + (h - 1) * dims[names.index(command_term)]
        self.i_sin = starts[clock_term] + (h - 1) * dims[names.index(clock_term)]
        self.i_cos = self.i_sin + 1
        harm = int(gait["harmonics"])
        coef = torch.tensor(gait["coef"], dtype=torch.float32)          # (2 sides, 2 joints, 1 + 2H)
        side = torch.tensor([0, 0, 1, 1])
        dflt = torch.tensor([DEFAULT_THIGH, DEFAULT_CALF], dtype=torch.float32).T   # (4 legs, 2 joints)
        c = coef[side]                                                   # (4, 2, 1 + 2H)
        self.register_buffer("center", c[..., 0] - dflt)                 # offset from default (4, 2)
        self.register_buffer("a", c[..., 1::2].contiguous())             # (4, 2, H) sin
        self.register_buffer("b", c[..., 2::2].contiguous())             # (4, 2, H) cos
        self.register_buffer("k", torch.arange(1, harm + 1, dtype=torch.float32))
        self.register_buffer("leg_off", 2.0 * math.pi * torch.tensor(gait["offsets"], dtype=torch.float32))
        self.register_buffer("v_band", torch.tensor([float(gait["v_lo"]), float(gait["v_hi"])]))
        # cl 66l: hip abduction series. NON-persistent buffers (rebuilt from the
        # gait dict in agent.yaml), so checkpoints without hip load unchanged;
        # all-zero for a gait without hip (output identical to before).
        hip = gait.get("hip")
        if hip:
            hc = torch.tensor(hip, dtype=torch.float32)[side]               # (4, 1 + 2Hh)
        else:
            hc = torch.zeros(4, 3)
        self.register_buffer("hip_center", hc[:, 0].contiguous(), persistent=False)
        self.register_buffer("hip_a", hc[:, 1::2].contiguous(), persistent=False)
        self.register_buffer("hip_b", hc[:, 2::2].contiguous(), persistent=False)
        self.register_buffer("hip_k", torch.arange(1, hc.shape[1] // 2 + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("hip_sgn", torch.tensor([1.0, -1.0, 1.0, -1.0]), persistent=False)
        self.register_buffer("cols_h", torch.tensor([4 * i for i in range(4)]), persistent=False)
        self.inv_hip_scale = 1.0 / HIP_SCALE
        cols_t = torch.tensor([4 * i + 1 for i in range(4)])
        cols_c = torch.tensor([4 * i + 2 for i in range(4)])
        cols_w = torch.tensor([4 * i + 3 for i in range(4)])
        self.register_buffer("cols_t", cols_t)
        self.register_buffer("cols_c", cols_c)
        self.register_buffer("cols_w", cols_w)
        self.freq = float(gait["freq"])
        self.inv_leg_scale = 1.0 / LEG_SCALE
        self.wheel_action = WHEEL_TOP / WHEEL_SCALE

    def blend(self, vx: torch.Tensor) -> torch.Tensor:
        lo, hi = self.v_band[0], self.v_band[1]
        return ((vx - lo) / (hi - lo)).clamp(0.0, 1.0)

    def from_phase(self, phase: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
        """phase: (B,) gait phase angle [rad] of leg FL; vx: (B,) commanded speed."""
        psi = phase.unsqueeze(1) + self.leg_off.unsqueeze(0)                 # (B, 4)
        kp = psi.unsqueeze(-1) * self.k                                      # (B, 4, H)
        s, c = torch.sin(kp), torch.cos(kp)
        wave = (s.unsqueeze(2) * self.a.unsqueeze(0)).sum(-1) + (c.unsqueeze(2) * self.b.unsqueeze(0)).sum(-1)
        dq = self.center.unsqueeze(0) + wave                                 # (B, 4, 2)
        bl = self.blend(vx).unsqueeze(1)                                     # (B, 1)
        out = torch.zeros(phase.shape[0], 16, dtype=phase.dtype, device=phase.device)
        out[:, self.cols_t] = bl * dq[:, :, 0] * self.inv_leg_scale
        out[:, self.cols_c] = bl * dq[:, :, 1] * self.inv_leg_scale
        out[:, self.cols_w] = bl * self.wheel_action
        kh = psi.unsqueeze(-1) * self.hip_k                                   # (B, 4, Hh)
        hw = self.hip_center.unsqueeze(0) + (torch.sin(kh) * self.hip_a.unsqueeze(0)).sum(-1) \
            + (torch.cos(kh) * self.hip_b.unsqueeze(0)).sum(-1)
        out[:, self.cols_h] = bl * self.hip_sgn.unsqueeze(0) * hw * self.inv_hip_scale
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase = torch.atan2(x[:, self.i_sin], x[:, self.i_cos])
        return self.from_phase(phase, x[:, self.i_vx])


class AddGaitReference(nn.Module):
    """``inner(x) + reference(x)`` on the same raw term-major input (export)."""

    def __init__(self, inner: nn.Module, ref: GaitReference) -> None:
        super().__init__()
        self.inner = inner
        self.ref = ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        return out + self.ref(x.float()).to(out.dtype)
