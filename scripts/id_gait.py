#!/usr/bin/env python3
"""Changelog 66c: the 8.2 m/s four-beat as Kp 40 / Kd 1 joint targets, by inverse dynamics.

    python scripts/id_gait.py --v 8.2 --out analysis/optimal_gait/id_82.json

The stride comes from scripts/gait_margin_plan.py (the most robust cycle at the
target speed). It is turned into joint TARGETS the evaluator's PD can execute:

1. Desired motion, per leg, in its own phase u (stance first):
   * stance: the axle moves straight back at constant height (level body),
     stroke ``stroke`` m centred at ``x_c`` (front under the hip, rear set so
     front and rear levers about the COM are equal: no net pitch per stride);
     thigh / knee from the 2-link inverse kinematics;
   * swing: cubic Hermite in joint space from lift-off back to touchdown with
     the stance joint velocities at both ends (touchdown already sweeping =
     ground-speed matched), plus a knee fold bump to ``fold`` at mid-swing.
   Footfalls FL 0, RL 1/4, FR 1/2, RR 3/4 (lateral four-beat).
2. Inverse dynamics (MuJoCo mj_inverse, contacts off, body moving at v): the
   generalized force each joint needs. The ground supports the body only
   through the stance wheels (vertical force = what the trunk needs; weights
   blend over the stance overlap), so tau_leg = qfrc_inverse - J^T F.
3. Motor check: |tau| <= flipq curve at the joint speed (margin printed).
4. Targets: q* = q + (tau + Kd dq) / Kp, averaged over each 20 ms hold (the
   policy can change the target only every 20 ms), fitted to a sine series in
   the stride phase (the GaitReference format).
5. Geometry checks over the stride: knee >= -2.45, same-side axle gap, wheel
   height in swing, knee speed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import optimal_gait as og  # noqa: E402

L1, L2, R = 0.25, 0.22088353, 0.086
LEGS = ("FL", "FR", "RL", "RR")
OFF = {"FL": 0.0, "RL": 0.25, "FR": 0.5, "RR": 0.75}


def ik(x, z):
    """Axle (x, z) relative to the thigh joint -> (thigh, knee), knee bent (< 0)."""
    d2 = x * x + z * z
    ck = (d2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    knee = -math.acos(max(-1.0, min(1.0, ck)))
    # (-x, -z) = L1 (sin th, cos th) + L2 (sin(th+k), cos(th+k))
    psi = math.atan2(-x, -z)
    beta = math.atan2(L2 * math.sin(-knee), L1 + L2 * math.cos(-knee))
    return psi + beta, knee


def fk(th, kn):
    return -(L1 * math.sin(th) + L2 * math.sin(th + kn)), -(L1 * math.cos(th) + L2 * math.cos(th + kn))


def hermite(p0, m0, p1, m1, s, L):
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * p0 + h10 * L * m0 + h01 * p1 + h11 * L * m1


def quintic(p0, v0, a0, p1, v1, a1, T, t):
    """C2 quintic from (p0, v0, a0) at 0 to (p1, v1, a1) at T, evaluated at t."""
    T2, T3, T4, T5 = T * T, T ** 3, T ** 4, T ** 5
    c0, c1, c2 = p0, v0, a0 / 2.0
    c3 = (20 * (p1 - p0) - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T2) / (2 * T3)
    c4 = (30 * (p0 - p1) + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T2) / (2 * T4)
    c5 = (12 * (p1 - p0) - (6 * v1 + 6 * v0) * T - (a0 - a1) * T2) / (2 * T5)
    return c0 + c1 * t + c2 * t * t + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5


def leg_traj(u, side, a):
    """Desired (thigh, knee) of one leg at its own phase u in [0, 1).

    Stance: the axle moves back ``stroke`` m and DOWN ``drop`` m relative to the
    hip, centred at x_c (IK). Swing (cl 66n): C2 quintics, so position, speed
    AND acceleration match the stance at lift-off and touchdown (no torque
    spikes): the thigh in one quintic over the swing; the knee folds to ``fold``
    in ``fold_at`` of the swing, holds, and unfolds in the last ``fold_at``."""
    duty, T = a.duty, 1.0 / a.freq
    xc = a.xc_front if side == "F" else a.xc_rear
    Ts = duty * T

    def stance(t):
        s_ = t / Ts
        return np.array(ik(xc + a.stroke * (0.5 - s_), -(a.h0 - a.drop / 2 + a.drop * s_)))
    u = u % 1.0
    if u < duty:
        return tuple(float(v) for v in stance(u * T))
    e = 2e-4
    q_lo = stance(Ts); v_lo = (stance(Ts) - stance(Ts - e)) / e
    a_lo = (stance(Ts) - 2 * stance(Ts - e) + stance(Ts - 2 * e)) / (e * e)
    q_td = stance(0.0); v_td = (stance(e) - stance(0.0)) / e
    a_td = (stance(2 * e) - 2 * stance(e) + stance(0.0)) / (e * e)
    Tw = (1 - duty) * T
    t = (u - duty) * T
    th = quintic(q_lo[0], v_lo[0], a_lo[0], q_td[0], v_td[0], a_td[0], Tw, t)
    tf = a.fold_at * Tw
    if t < tf:
        kn = quintic(q_lo[1], v_lo[1], a_lo[1], a.fold, 0.0, 0.0, tf, t)
    elif t > Tw - tf:
        kn = quintic(a.fold, 0.0, 0.0, q_td[1], v_td[1], a_td[1], tf, t - (Tw - tf))
    else:
        kn = a.fold
    return float(th), float(kn)


def stance_weight(u, duty, ramp=0.15):
    """Share of the support carried by a leg at its phase u: smooth in/out."""
    u = u % 1.0
    if u >= duty:
        return 0.0
    r = ramp * duty
    if u < r:
        return math.sin(0.5 * math.pi * u / r) ** 2
    if u > duty - r:
        return math.sin(0.5 * math.pi * (duty - u) / r) ** 2
    return 1.0


def build(a):
    sim = og.Sim(rk4=False)
    m, d = sim.m, sim.d
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    T = 1.0 / a.freq
    n = a.samples
    ts = np.arange(n) * T / n
    dt = T / n
    q = np.zeros((n, 16))
    for k, t in enumerate(ts):
        for i, leg in enumerate(LEGS):
            th, kn = leg_traj(a.freq * t - OFF[leg], leg[0], a)       # own phase u = f t - OFF
            q[k, 4 * i + 1], q[k, 4 * i + 2] = th, kn
    # periodic finite differences
    dq = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2 * dt)
    ddq = (np.roll(q, -1, 0) - 2 * q + np.roll(q, 1, 0)) / dt**2
    tau = np.zeros((n, 16))
    resid = np.zeros((n, 6))
    wheel_w = np.zeros((n, 4))
    base = sim.base
    jac = np.zeros((3, m.nv))
    for k in range(n):
        u = [(a.freq * ts[k] - OFF[leg]) % 1.0 for leg in LEGS]
        mujoco.mj_resetData(m, d)
        d.qpos[2] = a.h0 + R
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[sim.qadr] = q[k]
        d.qvel[0] = a.v
        d.qvel[sim.vadr] = dq[k]
        d.qacc[:] = 0.0
        d.qacc[sim.vadr] = ddq[k]
        # stance wheels roll without slip; swing wheels spin at 40 rad/s
        mujoco.mj_kinematics(m, d)
        for i, leg in enumerate(LEGS):
            calf_rate = dq[k, 4 * i + 1] + dq[k, 4 * i + 2]
            x_rel = fk(q[k, 4 * i + 1], q[k, 4 * i + 2])
            # axle velocity relative to the hip (from the joint rates), world = v + rel
            eps = 1e-5
            x2 = fk(q[k, 4 * i + 1] + dq[k, 4 * i + 1] * eps, q[k, 4 * i + 2] + dq[k, 4 * i + 2] * eps)
            vrel = (x2[0] - x_rel[0]) / eps
            w_abs = (a.v + vrel) / R
            w = w_abs - calf_rate if u[i] < a.duty else 40.0
            d.qvel[sim.vadr[4 * i + 3]] = w
            wheel_w[k, i] = w
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse.copy()
        # ground forces at the stance axles carry the trunk's vertical / fore-aft need
        wts = np.array([stance_weight(u[i], a.duty) for i in range(4)])
        if wts.sum() < 1e-6:
            wts[np.argmax([-((u[i] - a.duty) % 1.0) for i in range(4)])] = 1.0
        wts = wts / wts.sum()
        Fz, Fx = need[2], np.clip(need[0], -a.fx_max, a.fx_max)
        fsum = np.zeros(m.nv)
        for i, leg in enumerate(LEGS):
            if wts[i] == 0:
                continue
            mujoco.mj_jacBody(m, d, jac, None, sim.axle[i])
            F = np.array([wts[i] * Fx, 0.0, wts[i] * Fz])
            fsum += jac.T @ F
        tau_all = need - fsum
        tau[k] = tau_all[sim.vadr]
        resid[k] = tau_all[:6]
    # motor check (legs only)
    leg = ~sim.wheel
    g = np.minimum(sim.kgear * np.clip(og.quad(sim.kgear * np.abs(dq)), 0, None), sim.eff)
    util = np.abs(tau[:, leg]) / np.maximum(g[:, leg], 1e-6)
    # targets averaged over each 20 ms hold, as a function of phase
    tgt_inst = q + (tau + og.KD * dq) / og.KP
    hold = max(1, int(round(0.02 / dt)))
    tgt_hold = np.zeros_like(tgt_inst)
    for k in range(n):
        idx = [(k + j) % n for j in range(hold)]
        tgt_hold[k] = tgt_inst[idx].mean(0)
    return dict(ts=ts, q=q, dq=dq, tau=tau, resid=resid, util=util, tgt=tgt_hold, wheel_w=wheel_w, sim=sim)


def fit_params(res, a, harm):
    """Sine series of the targets in each leg's own phase (GaitReference format)."""
    n = len(res["ts"])
    phi = np.arange(n) / n
    # joint_targets / GaitReference phase is frac(f t + o_leg); ours is u = frac(f t - OFF)
    p = {"freq": a.freq, "o_FR": (-OFF["FR"]) % 1.0, "o_RL": (-OFF["RL"]) % 1.0, "o_RR": (-OFF["RR"]) % 1.0}
    worst = 0.0
    for side, leg in (("F", "FL"), ("R", "RL")):
        i = LEGS.index(leg)
        shift = int(round(OFF[leg] * n))
        for j, jn in ((1, "t"), (2, "c")):
            y = np.roll(res["tgt"][:, 4 * i + j], -shift)          # y[k] = target at own phase k / n
            p[f"{side}_{jn}_c"] = float(y.mean())
            fit = np.full(n, y.mean())
            for k in range(1, harm + 1):
                ak = float(2 * np.mean(y * np.sin(2 * np.pi * k * phi)))
                bk = float(2 * np.mean(y * np.cos(2 * np.pi * k * phi)))
                p[f"{side}_{jn}_a{k}"], p[f"{side}_{jn}_b{k}"] = ak, bk
                fit += ak * np.sin(2 * np.pi * k * phi) + bk * np.cos(2 * np.pi * k * phi)
            worst = max(worst, float(np.abs(fit - y).max()))
    return p, worst


def geometry(res, a):
    sim = res["sim"]
    m, d = sim.m, sim.d
    out = dict(knee_min=float(res["q"][:, 2::4].min()), knee_w_max=float(np.abs(res["dq"][:, 2::4]).max()),
               thigh_w_max=float(np.abs(res["dq"][:, 1::4]).max()))
    gap, clear = 1.0, 1.0
    for k in range(len(res["ts"])):
        mujoco.mj_resetData(m, d)
        d.qpos[2] = a.h0 + R; d.qpos[3] = 1
        d.qpos[sim.qadr] = res["q"][k]
        mujoco.mj_kinematics(m, d)
        ax = [d.xpos[b].copy() for b in sim.axle]
        gap = min(gap, float(np.linalg.norm(ax[0] - ax[2])), float(np.linalg.norm(ax[1] - ax[3])))
        u = [(a.freq * res["ts"][k] - OFF[leg]) % 1.0 for leg in LEGS]
        for i in range(4):
            if u[i] >= a.duty + 0.03 and u[i] <= 0.97:
                clear = min(clear, float(ax[i][2] - R))
    out.update(axle_gap_min=gap, swing_wheel_clearance_min=clear)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=float, default=8.2)
    ap.add_argument("--freq", type=float, default=4.05)
    ap.add_argument("--duty", type=float, default=0.27)
    ap.add_argument("--stroke", type=float, default=0.26, help="axle travel in stance [m]")
    ap.add_argument("--fold", type=float, default=-2.20)
    ap.add_argument("--fold-at", type=float, default=0.35, help="share of the swing to reach the fold (and to unfold)")
    ap.add_argument("--drop", type=float, default=0.0, help="axle moves down this much over the stance [m] (knee push)")
    ap.add_argument("--h0", type=float, default=0.3545, help="hip to axle height in stance [m]")
    ap.add_argument("--xc-front", type=float, default=0.0)
    ap.add_argument("--xc-rear", type=float, default=-0.032)
    ap.add_argument("--fx-max", type=float, default=40.0)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--harmonics", type=int, default=10)
    ap.add_argument("--out", default=str(REPO / "analysis/optimal_gait/id_82.json"))
    a = ap.parse_args()
    res = build(a)
    p, fit_err = fit_params(res, a, a.harmonics)
    geo = geometry(res, a)
    util = res["util"]
    names = ["hip", "thigh", "knee"]
    report = dict(v=a.v, freq=a.freq, duty=a.duty, stroke=a.stroke, fold=a.fold,
                  motor_use_max={nm: float(util[:, j::3].max()) for j, nm in enumerate(names)},
                  motor_use_p95={nm: float(np.percentile(util[:, j::3], 95)) for j, nm in enumerate(names)},
                  pitch_moment_rms=float(np.sqrt(np.mean(res["resid"][:, 4] ** 2))),
                  roll_moment_rms=float(np.sqrt(np.mean(res["resid"][:, 3] ** 2))),
                  surge_force_rms=float(np.sqrt(np.mean(res["resid"][:, 0] ** 2))),
                  wheel_stance_w=float(np.mean([res["wheel_w"][k, i] for k in range(len(res["ts"])) for i in range(4)
                                                if ((a.freq * res["ts"][k] - OFF[LEGS[i]]) % 1.0) < a.duty])),
                  fit_err_rad=fit_err, **geo)
    print(json.dumps(report, indent=1))
    rec = dict(seed="id", score=None, params=p, result=report, v0=3.4, duration=8.0, t_measure=4.0,
               assist=300.0, harmonics=a.harmonics, kp=og.KP, kd=og.KD, source="scripts/id_gait.py (cl 66c)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
