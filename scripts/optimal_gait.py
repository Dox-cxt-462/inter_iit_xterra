#!/usr/bin/env python3
"""Changelog 66: the fastest periodic gait under the REAL constraints, from scratch.

No neural network, no reward table. A gait is a set of sine series for the
joint TARGETS, one per joint group, played through the evaluator's actuator
model. CMA-ES searches the series for the highest sustained forward speed
that respects every constraint of the robot and of the review gate.

    python scripts/optimal_gait.py search  --workers 12          # multi-start search
    python scripts/optimal_gait.py replay  analysis/optimal_gait/best.json
    python scripts/optimal_gait.py export  analysis/optimal_gait/best.json \
        --out xterra_loco/mjlab/assets/dhav1w/gaits/optimal_gait.json

Constraints built in (each one is read from the code base):

  motor     hip/thigh |tau| <= min(38.71, Q(|w|)), Q(w) = 53.34 - 0.9759 w - 0.04997 w^2,
            knee |tau| <= min(77.42, 2 Q(2|w|)), in ALL four quadrants (flipq: the
            organisers' braking = mirrored motoring curve). Wheel: mjlab DC motor
            14 N.m stall, 45 rad/s no-load, velocity gain 0.5, target clip 45.
  PD        tau = Kp (q* - q) - Kd dq with Kp 40, Kd 1 (deploy.yaml), clipped after the PD.
  rate      joint targets change at 50 Hz only (policy_dt 0.02 s, zero-order hold).
  joints    XML limits (thigh -1.72..2.58, knee -2.80..-0.86) and the collision-safe
            knee floor -2.45 (calf hits the hip cylinder at -2.76..-2.8).
  hip       abduction target = 0 (review gate; it cannot add forward speed, see the doc).
  geometry  any robot-robot contact = self-collision; same-side wheels >= 2r + 3 cm apart;
            only wheels may touch the ground; mean body height 0.38-0.50 m.
  balance   roll / pitch / yaw are held by a VIRTUAL torque on the trunk whose size is
            charged in the score, so the search must find a gait that is (nearly)
            balanced by itself. ``--assist 0`` runs the unaided robot.

Gait family (leg i, phase psi = 2 pi (f t + o_i), o_FL = 0):
    thigh*(psi) = c + a1 sin psi + b1 cos psi + a2 sin 2psi + b2 cos 2psi   (front set, rear set)
    knee*(psi)  = same form, own coefficients                              (front set, rear set)
    hip* = 0, wheel* = +45 rad/s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf", "wheel")]
DEFAULT = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
                    0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
KP = float(os.environ.get("XTERRA_KP", "") or 40.0)
KD = float(os.environ.get("XTERRA_KD", "") or 1.0)
KD_WHEEL = 0.5
WHEEL_CLIP = 45.0
WHEEL_R = 0.086
POLICY_DT = 0.02
KNEE_SAFE = -2.45
AXLE_GAP_MIN = 2 * WHEEL_R + 0.03
SEARCH_DT = float(os.environ.get("XTERRA_GAIT_DT", "") or 0.001)
# cl 66e: joint speed limit, motor side (hip/thigh joint 19.03 rad/s, knee 9.52)
# cl 66m: default OFF (torque curve only); XTERRA_LEG_SPEED_CAP=19.0315 re-enables.
SPEED_CAP = float(os.environ.get("XTERRA_LEG_SPEED_CAP", "") or 0.0)

# ----------------------------------------------------------------- parameters
# Harmonics per joint wave. Pass 1 (cl 66) used 2; its results load into any
# larger setting (missing coefficients start at 0).
HARM = int(os.environ.get("XTERRA_GAIT_HARMONICS", "") or 3)
GROUPS = (("F", "t"), ("F", "c"), ("R", "t"), ("R", "c"))
_C0 = {("F", "t"): (0.65, -0.2, 1.5), ("R", "t"): (0.87, 0.0, 1.7),
       ("F", "c"): (-1.44, -2.35, -0.95), ("R", "c"): (-1.375, -2.35, -0.95)}
# Target amplitudes may exceed the joint motion: at Kp 40 the leg is driven by
# large target errors (the PD's natural frequency, ~3 Hz, is below the stride's).
_AMP = {1: 1.4, 2: 0.6, 3: 0.35, 4: 0.2}


def param_spec():
    spec = [("freq", 2.5, 9.0, 4.5),
            ("o_FR", -0.25, 1.25, 0.5), ("o_RL", -0.25, 1.25, 0.5), ("o_RR", -0.25, 1.25, 0.0)]
    for g in GROUPS:
        base, lo, hi = _C0[g]
        spec.append((f"{g[0]}_{g[1]}_c", lo, hi, base))
        for k in range(1, HARM + 1):
            a = _AMP[k] if g[1] == "t" else _AMP[k] * 0.75
            spec.append((f"{g[0]}_{g[1]}_a{k}", -a, a, 0.0))
            spec.append((f"{g[0]}_{g[1]}_b{k}", -a, a, 0.0))
    return spec


# cl 66d: closed-loop feedback a policy could also do (all 0 = open loop).
# Stance-weighted pitch -> thigh / knee (front, rear), roll -> knee length and
# hip, sideways speed -> hip, yaw -> wheel speed difference, height -> knee.
FEEDBACK_SPEC = [
    ("k_pt_F", -3.0, 3.0, 0.0), ("k_pt_R", -3.0, 3.0, 0.0),
    ("k_dt_F", -0.3, 0.3, 0.0), ("k_dt_R", -0.3, 0.3, 0.0),
    ("k_pk_F", -3.0, 3.0, 0.0), ("k_pk_R", -3.0, 3.0, 0.0),
    ("k_dk_F", -0.3, 0.3, 0.0), ("k_dk_R", -0.3, 0.3, 0.0),
    ("k_rk", -3.0, 3.0, 0.0), ("k_rkd", -0.3, 0.3, 0.0),
    ("k_r", -2.0, 2.0, 0.0), ("k_rd", -0.3, 0.3, 0.0), ("k_vy", -0.3, 0.3, 0.0),
    ("k_y", -1.0, 1.0, 0.0), ("k_yd", -0.3, 0.3, 0.0),
    ("k_h", -6.0, 6.0, 0.0), ("fb_wa", -1.0, 1.0, 0.0), ("fb_wb", -1.0, 1.0, 0.0),
]
FEEDBACK = False
# cl 66h: hip abduction (front / rear centre + 2 harmonics), mirrored left/right.
HIP_SPEC = [(f"{side}_h_{k}", lo, hi, 0.0) for side in ("F", "R")
            for k, lo, hi in (("c", -0.30, 0.30), ("a1", -0.2, 0.2), ("b1", -0.2, 0.2), ("a2", -0.1, 0.1), ("b2", -0.1, 0.1))]
HIP = False


def set_hip(on: bool):
    global HIP
    HIP = on
    set_feedback(FEEDBACK)


def set_feedback(on: bool):
    global FEEDBACK, SPEC, LO, HI, NAMES
    FEEDBACK = on
    SPEC = param_spec() + (FEEDBACK_SPEC if on else []) + (HIP_SPEC if HIP else [])
    LO = np.array([s_[1] for s_ in SPEC])
    HI = np.array([s_[2] for s_ in SPEC])
    NAMES = [s_[0] for s_ in SPEC]


SPEC = param_spec()
LO = np.array([s[1] for s in SPEC])
HI = np.array([s[2] for s in SPEC])
NAMES = [s[0] for s in SPEC]


def feedback(p: dict, t: float, st: dict) -> np.ndarray:
    """16-d target correction from the trunk state (zero when no k_* in p)."""
    out = np.zeros(16)
    if "k_pt_F" not in p:
        return out
    off = offsets(p)
    steer = p["k_y"] * st["yaw"] + p["k_yd"] * st["wz"]
    for i, leg in enumerate(LEGS):
        side = leg[0]
        sgn = 1.0 if leg[1] == "L" else -1.0
        ph = 2.0 * math.pi * (p["freq"] * t + off[i])
        w = max(0.0, 1.0 + p["fb_wa"] * math.sin(ph) + p["fb_wb"] * math.cos(ph))
        out[4 * i + 1] = w * (p[f"k_pt_{side}"] * st["pitch"] + p[f"k_dt_{side}"] * st["wy"])
        out[4 * i + 2] = (w * (p[f"k_pk_{side}"] * st["pitch"] + p[f"k_dk_{side}"] * st["wy"]
                               + sgn * (p["k_rk"] * st["roll"] + p["k_rkd"] * st["wx"]))
                          + p["k_h"] * (st["h"] - 0.42))
        out[4 * i + 0] = float(np.clip(sgn * (p["k_r"] * st["roll"] + p["k_rd"] * st["wx"]) + p["k_vy"] * st["vy"], -0.25, 0.25))
        # wheels sit at the 45 rad/s clip: steering can only slow one side
        if (sgn > 0 and steer < 0) or (sgn < 0 and steer > 0):
            out[4 * i + 3] = -WHEEL_CLIP * min(1.0, abs(steer))
    return out


def unpack(x) -> dict:
    return {n: float(v) for n, v in zip(NAMES, LO + (HI - LO) * np.clip(x, 0.0, 1.0))}


def pack(p: dict) -> np.ndarray:
    x = np.array([(s[3] - s[1]) / (s[2] - s[1]) for s in SPEC])
    for i, n in enumerate(NAMES):
        if n in p:
            x[i] = (p[n] - LO[i]) / (HI[i] - LO[i])
    return np.clip(x, 0.0, 1.0)


def offsets(p: dict) -> np.ndarray:
    return np.mod(np.array([0.0, p["o_FR"], p["o_RL"], p["o_RR"]]), 1.0)


def joint_targets(p: dict, t: float, amp: float = 1.0) -> np.ndarray:
    """The gait: 16 targets (hip, thigh, calf, wheel per leg) at time t."""
    q = DEFAULT.copy()
    off = offsets(p)
    f = p["freq"]
    for i, leg in enumerate(LEGS):
        s = leg[0]
        psi = 2.0 * math.pi * (f * t + off[i])
        for j, jn in ((1, "t"), (2, "c")):
            c = p[f"{s}_{jn}_c"]
            wave = 0.0
            k = 1
            while k <= HARM or f"{s}_{jn}_a{k}" in p:
                wave += p.get(f"{s}_{jn}_a{k}", 0.0) * math.sin(k * psi) + p.get(f"{s}_{jn}_b{k}", 0.0) * math.cos(k * psi)
                k += 1
            q[4 * i + j] = DEFAULT[4 * i + j] + amp * (c - DEFAULT[4 * i + j]) + amp * wave
        q[4 * i + 0] = 0.0
        if f"{s}_h_c" in p:      # cl 66h: hip abduction series, mirrored left / right
            sgn = 1.0 if leg[1] == "L" else -1.0
            hw = p[f"{s}_h_c"]
            k = 1
            while f"{s}_h_a{k}" in p:
                hw += p[f"{s}_h_a{k}"] * math.sin(k * psi) + p[f"{s}_h_b{k}"] * math.cos(k * psi)
                k += 1
            q[4 * i + 0] = sgn * amp * hw
        q[4 * i + 3] = WHEEL_CLIP
    return q


# ------------------------------------------------------------------ actuator
def quad(w):
    return 53.34 - 0.9759 * w - 0.04997 * w * w


class Sim:
    def __init__(self, dt: float = SEARCH_DT, rk4: bool = False):
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        if not rk4:
            m.opt.timestep = dt
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.m, self.d = m, mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j.replace("_joint", ""))
                             for j in JOINTS])
        self.wheel = np.array(["wheel" in j for j in JOINTS])
        self.knee = np.array(["calf" in j for j in JOINTS])
        self.leg = ~self.wheel
        self.kgear = np.where(self.knee, 2.0, 1.0)
        self.eff = np.where(self.knee, 77.42, np.where(self.wheel, 14.0, 38.71))
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.wheel_geoms = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision")
                                     for l in LEGS])
        self.axle = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
        self.front_hips = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh_link") for l in ("FL", "FR")]
        self.geom_body = m.geom_bodyid.copy()

    def torque(self, target, q, dq, kp_scale=1.0):
        tau = np.where(self.wheel, KD_WHEEL * (np.clip(target, -WHEEL_CLIP, WHEEL_CLIP) - dq),
                       KP * kp_scale * (target - q) - KD * kp_scale * dq)
        # legs: organisers' curve, mirrored into braking (flipq)
        w_m = self.kgear * np.abs(dq)                         # motor-side speed
        g = np.minimum(self.kgear * np.clip(quad(w_m), 0.0, None), self.eff)
        if SPEED_CAP > 0.0:
            # cl 66e: no driving torque past the joint speed limit (19.03 / 9.52 rad/s)
            gd = g * np.clip((SPEED_CAP - w_m) / 0.5, 0.0, 1.0)
            lo, hi = -np.where(dq < 0.0, gd, g), np.where(dq > 0.0, gd, g)
        else:
            lo, hi = -g, g
        # wheels: mjlab DcMotor law (sat 14, v_nl 45, effort 14), asymmetric
        vw = np.clip(dq, -45.0 * 2, 45.0 * 2)
        hi_w = np.minimum(14.0 * (1.0 - vw / 45.0), 14.0)
        lo_w = np.maximum(14.0 * (-1.0 - vw / 45.0), -14.0)
        lo = np.where(self.wheel, lo_w, lo)
        hi = np.where(self.wheel, hi_w, hi)
        return np.clip(tau, lo, hi), lo, hi

    def reset(self, v0: float):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.445
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = DEFAULT
        d.qvel[0] = v0
        d.qvel[self.vadr[self.wheel]] = min(v0 / WHEEL_R, 40.0)
        mujoco.mj_forward(m, d)

    def rollout(self, p: dict, v0=3.4, duration=6.0, t_measure=3.5, assist=300.0,
                kp_scale=1.0, record=False, ramp_t=0.5, strict=False):
        m, d = self.m, self.d
        self.reset(v0)
        dec = max(1, int(round(POLICY_DT / m.opt.timestep)))
        n = int(round(duration / m.opt.timestep))
        tgt = DEFAULT.copy()
        A = []           # assist torque magnitude samples
        hs, pitches, rolls = [], [], []
        fell = None
        self_col = 0
        min_gap = 1.0
        knee_min = 0.0
        sat_leg = []
        loaded = []
        kneew = []
        front_x = []
        rec = []
        x0 = None
        tx0 = None
        for k in range(n):
            t = k * m.opt.timestep
            if k % dec == 0:
                amp = min(1.0, t / ramp_t) if ramp_t > 0 else 1.0
                tgt = joint_targets(p, t, amp=amp)
                if "k_pt_F" in p:
                    qw_, qx_, qy_, qz_ = d.qpos[3:7]
                    st = dict(roll=math.atan2(2 * (qw_ * qx_ + qy_ * qz_), 1 - 2 * (qx_ * qx_ + qy_ * qy_)),
                              pitch=math.asin(max(-1.0, min(1.0, 2 * (qw_ * qy_ - qz_ * qx_)))),
                              yaw=math.atan2(2 * (qw_ * qz_ + qx_ * qy_), 1 - 2 * (qy_ * qy_ + qz_ * qz_)),
                              wx=d.qvel[3], wy=d.qvel[4], wz=d.qvel[5], h=d.qpos[2], vy=d.qvel[1])
                    tgt = tgt + amp * feedback(p, t, st)
            q = d.qpos[self.qadr]
            dq = d.qvel[self.vadr]
            tau, lo, hi = self.torque(tgt, q, dq, kp_scale)
            d.ctrl[self.act] = tau
            qw, qx, qy, qz = d.qpos[3:7]
            roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            if assist > 0.0:
                wb = d.qvel[3:6]   # body-frame angular velocity
                tb = np.array([-assist * roll - 0.1 * assist * wb[0],
                               -assist * pitch - 0.1 * assist * wb[1],
                               -0.3 * assist * yaw - 0.1 * assist * wb[2]])
                d.xfrc_applied[self.base, 3:6] = d.xmat[self.base].reshape(3, 3) @ tb
            else:
                tb = np.zeros(3)
            mujoco.mj_step(m, d)
            if strict and d.ncon:
                g1s = d.contact.geom1[:d.ncon]; g2s = d.contact.geom2[:d.ncon]
                if np.any((self.geom_body[g1s] != 0) & (self.geom_body[g2s] != 0)):
                    self_col += 1
            if k % dec == dec - 1:
                h = d.qpos[2]
                if abs(roll) > 0.8 or abs(pitch) > 0.8 or h < 0.22:
                    fell = t
                    break
                con = d.contact
                nc = d.ncon
                if nc:
                    g1 = con.geom1[:nc] if hasattr(con.geom1, "__len__") else np.array([c.geom1 for c in con])
                    g2 = con.geom2[:nc] if hasattr(con.geom2, "__len__") else np.array([c.geom2 for c in con])
                    b1, b2 = self.geom_body[g1], self.geom_body[g2]
                    robot = (b1 != 0) & (b2 != 0)
                    if robot.any():
                        self_col += 1
                    gnd = (g1 == self.floor) | (g2 == self.floor)
                    other = np.where(g1 == self.floor, g2, g1)[gnd]
                    if np.any(~np.isin(other, self.wheel_geoms)):
                        fell = t
                        break
                    lw = int(np.isin(self.wheel_geoms, other).sum())   # wheels, not contact points
                else:
                    lw = 0
                qa = d.qpos[self.qadr]
                if t >= t_measure:
                    if x0 is None:
                        x0, tx0 = d.qpos[0], t
                    A.append(float(np.linalg.norm(tb)))
                    hs.append(h); pitches.append(pitch); rolls.append(roll)
                    knee_min = min(knee_min, float(qa[self.knee].min()))
                    ax = [d.xpos[b] for b in self.axle]
                    min_gap = min(min_gap, float(np.linalg.norm(ax[0] - ax[2])),
                                  float(np.linalg.norm(ax[1] - ax[3])))
                    Rb = d.xmat[self.base].reshape(3, 3)
                    for hb, ab in zip(self.front_hips, self.axle[:2]):
                        front_x.append(float((Rb.T @ (d.xpos[ab] - d.xpos[hb]))[0]))
                    sat_leg.append(np.abs(np.abs(tau[self.leg]) - hi[self.leg]) < 1e-6)
                    loaded.append(lw)
                    kneew.append(np.abs(d.qvel[self.vadr][self.knee]).max())
                if record:
                    rec.append(dict(t=t, x=float(d.qpos[0]), vx=float(d.qvel[0]), h=float(h),
                                    pitch=pitch, roll=roll, yaw=yaw,
                                    q=qa.tolist(), dq=d.qvel[self.vadr].tolist(), tau=tau.tolist(),
                                    tgt=tgt.tolist(), assist=tb.tolist(), lw=lw,
                                    wheel_load=self.wheel_loads()))
        out = dict(fell=fell, self_col=self_col, min_gap=min_gap, knee_min=knee_min)
        if fell is None and x0 is not None:
            T = (n - 1) * m.opt.timestep - tx0
            out.update(vx=float((d.qpos[0] - x0) / max(T, 1e-6)),
                       h_mean=float(np.mean(hs)), h_std=float(np.std(hs)),
                       pitch_rms=float(np.sqrt(np.mean(np.square(pitches)))),
                       roll_rms=float(np.sqrt(np.mean(np.square(rolls)))),
                       assist_rms=float(np.sqrt(np.mean(np.square(A)))),
                       assist_peak=float(np.max(A)),
                       y_drift=float(d.qpos[1]),
                       S=float(np.mean(loaded)),
                       sat_leg=float(np.mean(sat_leg)),
                       knee_w_max=float(np.percentile(kneew, 99)),
                       front_ahead=float(np.mean(front_x)) if front_x else float("nan"))
        if record:
            out["trace"] = rec
        return out

    def wheel_loads(self):
        m, d = self.m, self.d
        f = np.zeros(4)
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for w, gid in enumerate(self.wheel_geoms):
                if (c.geom1 == gid and c.geom2 == self.floor) or (c.geom2 == gid and c.geom1 == self.floor):
                    mujoco.mj_contactForce(m, d, i, c6)
                    f[w] += c6[0]
        return f.tolist()


# --------------------------------------------------------------------- score
def score(r: dict, duration: float, assist_w: float) -> float:
    if r["fell"] is not None:
        return -20.0 + 10.0 * r["fell"] / duration
    s = r["vx"]
    s -= 2.0 * min(r["self_col"], 5)
    s -= 40.0 * max(0.0, AXLE_GAP_MIN - r["min_gap"])
    s -= 20.0 * max(0.0, KNEE_SAFE - r["knee_min"])
    s -= 10.0 * max(0.0, 0.38 - r["h_mean"]) + 10.0 * max(0.0, r["h_mean"] - 0.50)
    s -= 10.0 * max(0.0, r["h_std"] - 0.03)
    s -= 0.5 * max(0.0, abs(r["y_drift"]) - 0.3)
    if FRONT_AHEAD_MIN is not None:      # cl 66j: review rule, front wheels not behind the hips
        s -= 30.0 * max(0.0, FRONT_AHEAD_MIN - r.get("front_ahead", 0.0))
    # balance: virtual-hand torque costs speed (10 N.m RMS = assist_w m/s)
    s -= assist_w * r["assist_rms"] / 10.0 + 0.1 * assist_w * max(0.0, r["assist_peak"] - 40.0) / 10.0
    return s


_SIM = None


def _init():
    global _SIM
    _SIM = Sim()


KP_VARIANTS = (1.0,)
FRONT_AHEAD_MIN = None


def _eval(args):
    """Mean score over the Kp/Kd variants; the result is the nominal run plus the
    worst speed and the number of falls across variants."""
    x, v0, duration, t_measure, assist, assist_w = args
    p = unpack(x)
    scores, res = [], []
    for kp in KP_VARIANTS:
        r = _SIM.rollout(p, v0=v0, duration=duration, t_measure=t_measure, assist=assist, kp_scale=kp,
                         strict=HIP)
        scores.append(score(r, duration, assist_w)); res.append(r)
    out = dict(res[0])
    out["n_fell"] = sum(r["fell"] is not None for r in res)
    vxs = [r.get("vx") for r in res if r["fell"] is None and r.get("vx") is not None]
    out["vx_worst"] = min(vxs) if len(vxs) == len(res) else float("nan")
    return float(np.mean(scores)), out


SEEDS = {
    # name: (offsets FR, RL, RR, freq)
    "trot": (0.5, 0.5, 0.0, 4.5),
    "bound": (0.0, 0.5, 0.5, 4.0),
    "gallop_t": (0.1, 0.5, 0.6, 4.0),
    "gallop_r": (0.1, 0.6, 0.5, 4.0),
    "pace": (0.5, 0.0, 0.5, 4.5),
    "pronk": (0.0, 0.0, 0.0, 4.0),
}


def seed_params(name: str) -> dict:
    o_fr, o_rl, o_rr, f = SEEDS[name]
    p = unpack(pack({}))
    # a plain stroke: thigh sweeps back in the first half of the cycle (stance),
    # knee extends a little in stance and folds in swing
    p.update(freq=f, o_FR=o_fr, o_RL=o_rl, o_RR=o_rr,
             F_t_a1=0.35, R_t_a1=0.35, F_c_b1=0.25, R_c_b1=0.25)
    return p


def analytic_params(f=4.0, duty=0.32, stroke=1.0, fold=-2.3, lead=0.08, gain=1.6,
                    offs=(0.5, 0.25, 0.75)) -> dict:
    """Seed from the first-principles cycle (scripts/gait_physics_bound.py):
    stance = linear thigh sweep backward over ``stroke`` in ``duty`` of the
    stride (ground-speed matched), swing = Hermite return with the same slope
    at both ends, knee held in stance and folded to ``fold`` at mid-swing.
    Joint TARGETS lead the motion by ``lead`` of a stride and overshoot it by
    ``gain`` (Kp 40 drives the leg by its target error). Fitted to HARM
    harmonics."""
    phi = np.linspace(0.0, 1.0, 400, endpoint=False)
    p = unpack(pack({}))
    p.update(freq=f, o_FR=offs[0], o_RL=offs[1], o_RR=offs[2])
    L = 1.0 - duty
    m = stroke / duty
    for side, t0, k0 in (("F", 0.65, -1.44), ("R", 0.87, -1.375)):
        td, lo = t0 - stroke / 2, t0 + stroke / 2

        def thigh(x):
            x = np.mod(x, 1.0)
            st = td + m * x
            u = (x - duty) / L
            h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
            h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
            sw = h00 * lo + h10 * L * m + h01 * td + h11 * L * m
            return np.where(x < duty, st, sw)

        def knee(x):
            x = np.mod(x, 1.0)
            u = np.clip((x - duty) / L, 0.0, 1.0)
            return np.where(x < duty, k0, k0 + (fold - k0) * np.sin(np.pi * u) ** 2)

        for jn, fn, c0 in (("t", thigh, t0), ("c", knee, k0)):
            q = fn(phi + lead)
            q = c0 + gain * (q - c0)
            p[f"{side}_{jn}_c"] = float(np.mean(q))
            for k in range(1, HARM + 1):
                p[f"{side}_{jn}_a{k}"] = float(2 * np.mean(q * np.sin(2 * np.pi * k * phi)))
                p[f"{side}_{jn}_b{k}"] = float(2 * np.mean(q * np.cos(2 * np.pi * k * phi)))
    return p


def seed_from(name: str) -> dict:
    if name.endswith(".json"):
        return unpack(pack(json.loads(Path(name).read_text())["params"]))
    if name == "analytic":          # the bound's optimum (8.5 m/s cycle)
        return analytic_params()
    if name == "analytic5":         # a shorter, faster stride
        return analytic_params(f=5.0, duty=0.28, stroke=0.9, fold=-2.2)
    return seed_params(name)


def search(a):
    import cma
    global KP_VARIANTS
    global FRONT_AHEAD_MIN
    if a.front_ahead is not None:
        FRONT_AHEAD_MIN = a.front_ahead
    if a.hip:
        set_hip(True)
    if a.feedback:
        set_feedback(True)
    if a.robust:
        KP_VARIANTS = tuple(float(v) for v in a.robust.split(","))
    if a.freq_range:
        i = NAMES.index("freq")
        LO[i], HI[i] = a.freq_range
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = a.seeds.split(",")
    allbest = []
    with Pool(a.workers, initializer=_init) as pool:
        for sname in seeds:
            x0 = pack(seed_from(sname))
            sname = Path(sname).stem if sname.endswith(".json") else sname
            es = cma.CMAEvolutionStrategy(x0, a.sigma, {"bounds": [0.0, 1.0], "popsize": a.popsize,
                                                        "seed": a.seed, "verbose": -9})
            best = (-1e9, None, None)
            t0 = time.time()
            for g in range(a.gens):
                # the virtual-hand price rises over the search: propulsion first, balance after
                frac = g / max(1, a.gens - 1)
                assist_w = a.assist_w0 + (a.assist_w1 - a.assist_w0) * min(1.0, frac / 0.7)
                xs = es.ask()
                res = pool.map(_eval, [(x, a.v0, a.duration, a.t_measure, a.assist, assist_w) for x in xs])
                fit = [-s for s, _ in res]
                es.tell(xs, fit)
                # 'best' is judged at the FINAL price so early cheap-balance gaits do not win
                for (s, r), x in zip(res, xs):
                    s_final = s if len(KP_VARIANTS) > 1 or a.assist_w0 == a.assist_w1 else score(r, a.duration, a.assist_w1)
                    if s_final > best[0]:
                        best = (s_final, x, r)
                if g % 10 == 0 or g == a.gens - 1:
                    b = best[2] or {}
                    p = unpack(best[1]) if best[1] is not None else {}
                    print(f"[{sname}] gen {g:3d} w={assist_w:4.2f} best {best[0]:6.2f} vx {b.get('vx', float('nan')):5.2f} "
                          f"assist {b.get('assist_rms', float('nan')):5.1f}/{b.get('assist_peak', float('nan')):5.1f} "
                          f"f {p.get('freq', float('nan')):4.2f} off {np.round(offsets(p), 2) if p else '-'} "
                          f"S {b.get('S', float('nan')):4.2f} h {b.get('h_mean', float('nan')):.3f} "
                          f"gap {b.get('min_gap', float('nan')):.3f} knee {b.get('knee_min', float('nan')):+.2f} "
                          f"col {b.get('self_col', '-')} worst {b.get('vx_worst', float('nan')):5.2f} "
                          f"falls {b.get('n_fell', '-')}/{len(KP_VARIANTS)} ({time.time() - t0:4.0f} s)", flush=True)
            p = unpack(best[1])
            rec = dict(seed=sname, score=best[0], result=best[2], params=p, v0=a.v0, duration=a.duration,
                       t_measure=a.t_measure, assist=a.assist, assist_w=a.assist_w1, kp=KP, kd=KD,
                       dt=SEARCH_DT)
            rec["harmonics"] = HARM
            (out / f"{sname}{a.tag}.json").write_text(json.dumps(rec, indent=1))
            allbest.append(rec)
    allbest.sort(key=lambda r: -r["score"])
    prev = out / "best.json"
    if prev.exists() and json.loads(prev.read_text())["score"] >= allbest[0]["score"]:
        print(f"[keep] {prev} scores {json.loads(prev.read_text())['score']:.2f} >= this pass")
    else:
        prev.write_text(json.dumps(allbest[0], indent=1))
    print("\n| seed | score | vx | assist rms/peak | f | offsets | S | h | gap | knee min |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in allbest:
        b, p = r["result"], r["params"]
        print(f"| {r['seed']} | {r['score']:.2f} | {b.get('vx', float('nan')):.2f} | "
              f"{b.get('assist_rms', float('nan')):.1f}/{b.get('assist_peak', float('nan')):.1f} | "
              f"{p['freq']:.2f} | {np.round(offsets(p), 2).tolist()} | {b.get('S', float('nan')):.2f} | "
              f"{b.get('h_mean', float('nan')):.3f} | {b.get('min_gap', float('nan')):.3f} | {b.get('knee_min', float('nan')):.2f} |")


def replay(a):
    rec = json.loads(Path(a.file).read_text())
    p = rec["params"]
    sim = Sim(rk4=a.rk4)
    for v0 in a.v0s:
        for assist in a.assists:
            r = sim.rollout(p, v0=v0, duration=a.duration, t_measure=a.t_measure, assist=assist,
                            kp_scale=a.kp_scale)
            keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "trace"}
            print(f"v0 {v0} assist {assist} {'RK4 0.5ms' if a.rk4 else f'{SEARCH_DT*1e3:.1f}ms'}: {keep}")


def export(a):
    """Tabulate one stride of the gait: targets (exact) and the actual joint
    angles / contacts measured over the last strides of a long run."""
    rec = json.loads(Path(a.file).read_text())
    p = rec["params"]
    sim = Sim(rk4=a.rk4)
    r = sim.rollout(p, v0=rec["v0"], duration=a.duration, t_measure=1.0, assist=rec["assist"], record=True)
    tr = r["trace"]
    f = p["freq"]
    off = offsets(p)
    nb = a.bins
    ts = np.array([s["t"] for s in tr])
    keep = ts >= a.duration / 2
    q = np.array([s["q"] for s in tr])[keep]
    tau = np.array([s["tau"] for s in tr])[keep]
    loads = np.array([s["wheel_load"] for s in tr])[keep]
    ts = ts[keep]
    table = {}
    for i, leg in enumerate(LEGS):
        ph = np.mod(f * ts + off[i], 1.0)
        b = np.minimum((ph * nb).astype(int), nb - 1)
        row = {}
        for name, col, src in (("thigh", 4 * i + 1, q), ("calf", 4 * i + 2, q),
                               ("tau_thigh", 4 * i + 1, tau), ("tau_calf", 4 * i + 2, tau)):
            v = np.array([src[b == k, col].mean() if np.any(b == k) else np.nan for k in range(nb)])
            idx = np.arange(nb); ok = np.isfinite(v)
            row[name] = np.interp(idx, idx[ok], v[ok], period=nb).round(4).tolist()
        stance = np.array([(loads[b == k, i] > 5.0).mean() if np.any(b == k) else np.nan for k in range(nb)])
        idx = np.arange(nb); ok = np.isfinite(stance)
        row["stance_prob"] = np.interp(idx, idx[ok], stance[ok], period=nb).round(3).tolist()
        row["target_thigh"] = [round(float(joint_targets(p, (k / nb - off[i]) / f)[4 * i + 1]), 4) for k in range(nb)]
        row["target_calf"] = [round(float(joint_targets(p, (k / nb - off[i]) / f)[4 * i + 2]), 4) for k in range(nb)]
        table[leg] = row
    o = dict(freq=f, offsets=off.tolist(), n_bins=nb, legs=table, params=p,
             speed_mps=r.get("vx"), assist=rec["assist"], assist_rms=r.get("assist_rms"),
             kp=KP, kd=KD, brake_law="flipq",
             source="scripts/optimal_gait.py (cl 66): evaluator robot, flipq motor, Kp/Kd as above")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(o, indent=1))
    print(f"wrote {a.out}: f {f:.2f} Hz offsets {np.round(off, 3).tolist()} speed {r.get('vx')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--seeds", default="trot,bound,gallop_t,gallop_r,pace,pronk")
    s.add_argument("--gens", type=int, default=150)
    s.add_argument("--popsize", type=int, default=24)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--sigma", type=float, default=0.12)
    s.add_argument("--seed", type=int, default=1)
    # start at the speed where the wheels match the ground (rolling); the gait must
    # accelerate the robot itself, so the score is the speed the gait SUSTAINS
    s.add_argument("--v0", type=float, default=3.4)
    s.add_argument("--duration", type=float, default=6.0)
    s.add_argument("--t-measure", type=float, default=3.5)
    s.add_argument("--assist", type=float, default=300.0)
    s.add_argument("--assist-w0", type=float, default=0.2, help="m/s charged per 10 N.m RMS at the start")
    s.add_argument("--assist-w1", type=float, default=1.5, help="... and from 70 %% of the search on")
    s.add_argument("--out", default=str(REPO / "analysis/optimal_gait"))
    s.add_argument("--tag", default="", help="suffix for the per-seed result files")
    s.add_argument("--feedback", action="store_true", help="cl 66d: closed-loop feedback gains in the search")
    s.add_argument("--hip", action="store_true", help="cl 66h: hip abduction series in the gait (wheel tuck under load)")
    s.add_argument("--front-ahead", type=float, default=None,
                   help="cl 66j: mean front axle must be at least this far ahead of the hip [m] (review rule)")
    s.add_argument("--robust", default="", help="Kp/Kd scales scored together, e.g. 1.0,0.9,1.1")
    s.add_argument("--freq-range", type=float, nargs=2, default=None, help="override the stride frequency bounds")
    r = sub.add_parser("replay")
    r.add_argument("file")
    r.add_argument("--v0s", type=float, nargs="+", default=[3.4])
    r.add_argument("--assists", type=float, nargs="+", default=[300.0, 0.0])
    r.add_argument("--duration", type=float, default=8.0)
    r.add_argument("--t-measure", type=float, default=3.0)
    r.add_argument("--kp-scale", type=float, default=1.0)
    r.add_argument("--rk4", action="store_true", help="evaluator physics (0.5 ms RK4) instead of the search dt")
    e = sub.add_parser("export")
    e.add_argument("file")
    e.add_argument("--out", required=True)
    e.add_argument("--duration", type=float, default=8.0)
    e.add_argument("--bins", type=int, default=50)
    e.add_argument("--rk4", action="store_true")
    a = ap.parse_args()
    {"search": search, "replay": replay, "export": export}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
