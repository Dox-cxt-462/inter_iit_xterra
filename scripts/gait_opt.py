#!/usr/bin/env python3
"""Changelog 33: fastest feasible gait, found OFFLINE under the real motor limits.

    pip install cma                                    # once
    python scripts/gait_opt.py --gait bound --gens 200  # one gait family
    python scripts/gait_opt.py --gait all --gens 200    # bound, trot, pronk, free
    python scripts/gait_opt.py --replay analysis/gait_opt/bound.json --duration 8

What it optimises. No neural network: a small parameterised controller
(``GaitController``) drives the robot in the SAME physics as the evaluator
(``scripts/sim2sim_mujoco_dhav1w.py``): scene_flat.xml, 0.5 ms RK4,
targets held for 20 ms (50 Hz), PD at every physics step with Kp 100 / Kd 2 on
the legs and Kd 0.5 velocity control on the wheels (target clipped to 45 rad/s),
torques clipped by the DC-motor torque-speed law of ``scripts/_actuator.py``
(legs: organiser dyno curve as a chord since cl 36 -- thigh/hip 38.71 N.m to
9.94 rad/s, zero at 24.34; calf x2 torque / 2 speed; wheel 14 N.m @
45). CMA-ES searches the controller parameters for the highest average forward
speed that also passes the review-meet deployability rules:

  * no fall: base height > 0.25 m, |roll|, |pitch| < 0.6 rad, no trunk/hip/
    thigh contact with the ground;
  * no self-collision (any robot-robot contact) and a 3 cm axle-gap margin;
  * stance height kept near nominal (mean 0.40-0.50 m), small height swings,
    little pitch;
  * hip (side) joint held at 0 (review: "keep the hip-side joint at 0").

Controller (per leg i with gait phase offset o_i, theta = 2 pi (f t + o_i)):
    thigh = c0 + a1 sin th + b1 cos th + a2 sin 2th + b2 cos 2th  (front / rear sets)
    calf  = same form, own coefficients                               (front / rear sets)
    + pitch / pitch-rate feedback on the thighs, height feedback on the calves,
      roll feedback on the hips (small, centred on 0); wheels at the 45 rad/s clip.
The robot starts at ``--v0`` m/s (default 6, like ROB at speed), so the score
is the speed it can SUSTAIN or reach, not the acceleration from rest.

The answer is a lower bound on what this robot can do (a better controller can
only be faster), and the gait it finds is a reference the RL policy can be
trained to imitate.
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
sys.path.insert(0, str(REPO / "scripts"))
from _actuator import _FALLBACK_DC  # noqa: E402

SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf", "wheel")]
DEFAULT = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
                    0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
# PD gains (env XTERRA_KP / XTERRA_KD / XTERRA_KD_WHEEL, as in training).
KP_LEG = float(os.environ.get("XTERRA_KP", "") or 100.0)
KD_LEG = float(os.environ.get("XTERRA_KD", "") or 2.0)
KD_WHEEL = float(os.environ.get("XTERRA_KD_WHEEL", "") or 0.5)
WHEEL_CLIP = 45.0
WHEEL_R = 0.086
POLICY_DT = 0.02
NOMINAL_H = 0.44
GAITS = {
    "bound": (0.0, 0.0, 0.5, 0.5),
    "trot": (0.0, 0.5, 0.5, 0.0),
    "pronk": (0.0, 0.0, 0.0, 0.0),
    "pace": (0.0, 0.5, 0.0, 0.5),
    "free": None,     # offsets optimised too
}

# ---- parameter vector: (name, low, high, initial)
# Harmonics per joint wave (XTERRA_GAIT_HARMONICS, default 2): more harmonics =
# a richer stroke shape, so the search is less limited by the controller.
HARM = int(os.environ.get("XTERRA_GAIT_HARMONICS", "2") or 2)
_P = [("freq", 1.5, 7.0, 3.5)]
for side, t0, c0 in (("F", 0.65, -1.44), ("R", 0.87, -1.375)):
    for jn, base, lo_, hi_ in (("t", t0, t0 - 0.6, t0 + 0.6), ("c", c0, c0 - 0.6, min(c0 + 0.5, -0.9))):
        _P.append((f"{side}_{jn}_c0", lo_, hi_, base))
        for k in range(1, HARM + 1):
            amp = 0.8 / k
            a_init = 0.25 if (jn == "t" and k == 1) else 0.0
            b_init = 0.2 if (jn == "c" and k == 1) else 0.0
            _P += [(f"{side}_{jn}_a{k}", -amp, amp, a_init), (f"{side}_{jn}_b{k}", -amp, amp, b_init)]
_P += [("k_pitch", -3.0, 3.0, 0.0), ("k_pitch_d", -0.3, 0.3, 0.0),
       ("k_height", -6.0, 6.0, 0.0), ("k_roll", -2.0, 2.0, 0.0),
       ("wheel_scale", 0.6, 1.0, 1.0)]
_P_FREE = [("off_FR", 0.0, 1.0, 0.0), ("off_RL", 0.0, 1.0, 0.5), ("off_RR", 0.0, 1.0, 0.5)]
# Changelog 34 (--balance rich): extra feedback so the robot can balance the
# gallop WITHOUT the assist. All start at 0 (= the cl-33 controller).
#   k_pitch_r, k_pitch_d_r  rear thighs get their own pitch / pitch-rate gain
#                           (front gain + this), front and rear can push opposite
#   k_pc_F/R, k_pcd_F/R     pitch and pitch rate -> calf (leg length), front / rear
#   k_roll_c, k_roll_d      roll -> left/right calf length difference, roll rate -> hips
#   fb_a, fb_b              feedback scaled by (1 + fb_a sin th + fb_b cos th):
#                           stronger in one part of the stride (stance) than the other
#   k_yaw, k_yaw_d          heading and yaw rate -> left/right wheel speed difference
#   k_vy                    sideways velocity -> hips (stops the sideways drift)
_P_RICH = [("k_pitch_r", -3.0, 3.0, 0.0), ("k_pitch_d_r", -0.3, 0.3, 0.0),
           ("k_pc_F", -3.0, 3.0, 0.0), ("k_pc_R", -3.0, 3.0, 0.0),
           ("k_pcd_F", -0.3, 0.3, 0.0), ("k_pcd_R", -0.3, 0.3, 0.0),
           ("k_roll_c", -3.0, 3.0, 0.0), ("k_roll_d", -0.3, 0.3, 0.0),
           ("fb_a", -1.0, 1.0, 0.0), ("fb_b", -1.0, 1.0, 0.0),
           ("k_yaw", -1.0, 1.0, 0.0), ("k_yaw_d", -0.3, 0.3, 0.0),
           ("k_vy", -0.3, 0.3, 0.0)]
RICH = os.environ.get("XTERRA_GAIT_BALANCE", "") == "rich"


def param_spec(gait: str):
    return _P + (_P_FREE if gait == "free" else []) + (_P_RICH if RICH else [])


def unpack(x, gait):
    spec = param_spec(gait)
    lo = np.array([s[1] for s in spec]); hi = np.array([s[2] for s in spec])
    v = lo + (hi - lo) * np.clip(x, 0.0, 1.0)          # CMA works on [0, 1]
    return {s[0]: float(val) for s, val in zip(spec, v)}


def initial_x(gait):
    spec = param_spec(gait)
    return np.array([(s[3] - s[1]) / (s[2] - s[1]) for s in spec])


class GaitController:
    def __init__(self, p: dict, gait: str):
        self.p = p
        if gait == "free":
            self.off = np.array([0.0, p["off_FR"], p["off_RL"], p["off_RR"]])
        else:
            self.off = np.array(GAITS[gait])

    def targets(self, t: float, pitch: float, pitch_rate: float, height: float,
                roll: float, ramp: float, roll_rate: float = 0.0, yaw: float = 0.0,
                yaw_rate: float = 0.0, vy: float = 0.0) -> np.ndarray:
        p = self.p
        g = lambda k: p.get(k, 0.0)  # noqa: E731  (rich-balance gains: 0 if absent)
        q = DEFAULT.copy()
        steer = g("k_yaw") * yaw + g("k_yaw_d") * yaw_rate
        for i, leg in enumerate(LEGS):
            side = "F" if leg[0] == "F" else "R"
            th = 2.0 * math.pi * (p["freq"] * t + self.off[i])
            dt = dc = 0.0
            k = 1
            while f"{side}_t_a{k}" in p:
                sk, ck = math.sin(k * th), math.cos(k * th)
                dt += p[f"{side}_t_a{k}"] * sk + p[f"{side}_t_b{k}"] * ck
                dc += p[f"{side}_c_a{k}"] * sk + p[f"{side}_c_b{k}"] * ck
                k += 1
            mod = max(0.0, 1.0 + g("fb_a") * math.sin(th) + g("fb_b") * math.cos(th))
            kp_t = p["k_pitch"] + (g("k_pitch_r") if side == "R" else 0.0)
            kd_t = p["k_pitch_d"] + (g("k_pitch_d_r") if side == "R" else 0.0)
            fb_pitch = mod * (kp_t * pitch + kd_t * pitch_rate)
            sgn = 1.0 if leg[1] == "L" else -1.0
            fb_calf = mod * (g(f"k_pc_{side}") * pitch + g(f"k_pcd_{side}") * pitch_rate
                             + sgn * g("k_roll_c") * roll)
            q[4 * i + 1] = p[f"{side}_t_c0"] + ramp * dt + fb_pitch
            q[4 * i + 2] = (p[f"{side}_c_c0"] + ramp * dc + p["k_height"] * (height - NOMINAL_H)
                            + fb_calf)
            q[4 * i + 0] = float(np.clip(sgn * (p["k_roll"] * roll + g("k_roll_d") * roll_rate)
                                         + g("k_vy") * vy, -0.15, 0.15))
            # wheels are at the 45 rad/s clip, so steering can only slow one side
            w = p["wheel_scale"] * WHEEL_CLIP
            if (sgn > 0 and steer < 0) or (sgn < 0 and steer > 0):
                w *= max(0.0, 1.0 - abs(steer))
            q[4 * i + 3] = w
        return q


class Sim:
    """Evaluator-equivalent physics + actuator law, one per worker process."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j.replace("_joint", ""))
                             for j in JOINTS])
        self.is_wheel = np.array(["wheel" in j for j in JOINTS])
        sat, vnl, eff = [], [], []
        for j in JOINTS:
            for key, (s, v) in _FALLBACK_DC.items():
                if key in j:
                    sat.append(s); vnl.append(v)
            eff.append(77.42 if "calf" in j else 14.0 if "wheel" in j else 38.71)  # cl 36 dyno plateau
        self.sat, self.vnl, self.eff = np.array(sat), np.array(vnl), np.array(eff)
        self.vcorner = self.vnl * (1.0 + self.eff / self.sat)
        self.kp = np.where(self.is_wheel, 0.0, KP_LEG)
        self.kd = np.where(self.is_wheel, KD_WHEEL, KD_LEG)
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if self.base < 0:
            self.base = 1
        self.floor_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}
        self.wheel_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision") for l in LEGS}
        self.axle_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]

    def clip(self, tau, dq):
        vc = np.clip(dq, -self.vcorner, self.vcorner)
        hi = np.minimum(self.sat * (1.0 - vc / self.vnl), self.eff)
        lo = np.maximum(self.sat * (-1.0 - vc / self.vnl), -self.eff)
        return np.clip(tau, lo, hi), lo, hi

    def reset(self, v0: float, kick: tuple = (0.0, 0.0, 0.0)):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.47
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = DEFAULT
        d.qvel[0] = v0
        d.qvel[self.vadr[self.is_wheel]] = min(v0 / WHEEL_R, 40.0)
        d.qvel[3:6] = kick                       # initial roll / pitch / yaw rate [rad/s]
        mujoco.mj_forward(m, d)
        # settle onto the ground for 0.05 s holding the pose
        for _ in range(100):
            self._pd(DEFAULT)
            mujoco.mj_step(m, d)

    def _pd(self, targets):
        d = self.d
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = np.where(self.is_wheel, self.kd * (targets - dq), self.kp * (targets - q) - self.kd * dq)
        tau, lo, hi = self.clip(tau, dq)
        d.ctrl[self.act] = tau
        return tau, lo, hi

    def rollout(self, ctrl: GaitController, v0: float, duration: float, t_measure: float,
                record: bool = False, assist: float = 0.0, pd_scale: float = 1.0,
                kick: tuple = (0.0, 0.0, 0.0)) -> dict:
        """``assist`` > 0: a virtual hand holds roll and pitch level (a pure
        torque on the trunk, no force), so balance is free and the search
        finds the PROPULSION limit of the motors: an upper bound for any
        controller. assist = 0 is the honest, unaided robot.
        ``pd_scale`` scales leg Kp and Kd (training randomises them +-10 %);
        ``kick`` is an initial trunk roll / pitch / yaw rate (a disturbance)."""
        m, d = self.m, self.d
        self.kp = np.where(self.is_wheel, 0.0, KP_LEG * pd_scale)
        self.kd = np.where(self.is_wheel, KD_WHEEL, KD_LEG * pd_scale)
        self.reset(v0, kick)
        x0 = None
        n = int(round(duration / m.opt.timestep))
        dec = int(round(POLICY_DT / m.opt.timestep))
        targets = DEFAULT.copy()
        heights, pitches, rolls, loaded, sat = [], [], [], [], []
        fell, self_col, min_gap = None, False, 1.0
        rec = []
        t_start = d.time
        for k in range(n):
            t = d.time - t_start
            if k % dec == 0:
                quat = d.qpos[3:7]
                w, x, y, z = quat
                roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
                pitch_rate = d.qvel[4]
                h = d.qpos[2]
                ramp = min(t / 0.3, 1.0)
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                targets = ctrl.targets(t, pitch, pitch_rate, h, roll, ramp,
                                       roll_rate=d.qvel[3], yaw=yaw, yaw_rate=d.qvel[5],
                                       vy=d.qvel[1])
                if t >= t_measure:
                    heights.append(h); pitches.append(pitch); rolls.append(roll)
                if abs(roll) > 0.6 or abs(pitch) > 0.6 or h < 0.25:
                    fell = t
                    break
                if record:
                    rec.append([t, d.qvel[0], h, pitch, roll] + list(d.qpos[self.qadr]))
            tau, lo, hi = self._pd(targets)
            if assist > 0.0:
                qw, qx, qy, qz = d.qpos[3:7]
                r_ = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
                p_ = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
                wb = d.qvel[3:6]
                tb = np.array([-assist * r_ - 0.1 * assist * wb[0],
                               -assist * p_ - 0.1 * assist * wb[1],
                               -0.1 * assist * wb[2]])
                d.xfrc_applied[self.base, 3:6] = d.xmat[self.base].reshape(3, 3) @ tb
            mujoco.mj_step(m, d)
            if k % 4 == 0:
                lw = 0
                for c in d.contact[:d.ncon]:
                    g1, g2 = c.geom1, c.geom2
                    b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
                    if b1 != 0 and b2 != 0:
                        self_col = True
                    elif (g1 in self.floor_geoms or g2 in self.floor_geoms):
                        other = g2 if g1 in self.floor_geoms else g1
                        if other in self.wheel_geoms:
                            lw += 1
                        else:
                            fell = d.time - t_start
                if fell is not None:
                    break
                if d.time - t_start >= t_measure:
                    loaded.append(lw)
                    sat.append(np.mean((np.abs(tau - hi) < 1e-6) | (np.abs(tau - lo) < 1e-6)))
                    ax = [d.xpos[b] for b in self.axle_bodies]
                    min_gap = min(min_gap, float(np.linalg.norm(ax[0] - ax[1])),
                                  float(np.linalg.norm(ax[2] - ax[3])),
                                  float(np.linalg.norm(ax[0] - ax[2])), float(np.linalg.norm(ax[1] - ax[3])))
            if x0 is None and d.time - t_start >= t_measure:
                x0, tx0 = d.qpos[0], d.time
        out = {"fell": fell, "self_collision": self_col, "min_axle_gap": min_gap}
        if fell is None and x0 is not None:
            out["vx"] = float((d.qpos[0] - x0) / (d.time - tx0))
            out["h_mean"] = float(np.mean(heights)); out["h_std"] = float(np.std(heights))
            out["pitch_rms"] = float(np.sqrt(np.mean(np.square(pitches))))
            out["roll_rms"] = float(np.sqrt(np.mean(np.square(rolls))))
            out["y_drift"] = float(d.qpos[1])
            out["S"] = float(np.mean(loaded)) if loaded else float("nan")
            out["sat_frac"] = float(np.mean(sat)) if sat else float("nan")
        if record:
            out["trace"] = rec
        return out


def score(r: dict, duration: float) -> float:
    """Higher is better. Speed first; deployability as constraints."""
    if r["fell"] is not None:
        return -10.0 + 5.0 * (r["fell"] / duration)     # survive longer = better
    s = r["vx"]
    if r["self_collision"]:
        s -= 5.0
    s -= 20.0 * max(0.0, 0.03 + 0.054 - r["min_axle_gap"])          # 3 cm margin past wheel width
    s -= 10.0 * max(0.0, abs(r["h_mean"] - NOMINAL_H) - 0.04)         # stance height 0.40-0.48
    s -= 10.0 * max(0.0, r["h_std"] - 0.025)                          # no large height changes
    s -= 5.0 * max(0.0, r["pitch_rms"] - 0.08)                        # no nose-dive / bucking
    s -= 5.0 * max(0.0, r["roll_rms"] - 0.05)
    s -= 0.5 * max(0.0, abs(r["y_drift"]) - 0.5)                      # keeps going straight
    return s


_SIM = None


def _init():
    global _SIM
    _SIM = Sim()


# Robustness variants (--robust N uses the first N): leg Kp/Kd scale and an
# initial trunk kick (roll, pitch, yaw rate in rad/s). A gait that only works
# from one perfect start is no use to the policy or the real robot.
VARIANTS = [(1.0, (0.0, 0.0, 0.0)), (0.9, (0.3, 0.8, 0.2)), (1.1, (-0.3, -0.8, -0.2)),
            (1.0, (0.0, -1.5, 0.0)), (1.0, (0.6, 0.0, -0.3))]


def evaluate(sim: "Sim", p: dict, gait: str, v0: float, duration: float, t_measure: float,
             assist: float, robust: int) -> tuple[float, dict]:
    """Mean score over the first ``robust`` variants; the result dict is the
    nominal run plus the worst speed and the number of falls over all variants."""
    scores, res = [], []
    for pd_scale, kick in VARIANTS[:max(1, robust)]:
        r = sim.rollout(GaitController(p, gait), v0, duration, t_measure, assist=assist,
                        pd_scale=pd_scale, kick=kick)
        scores.append(score(r, duration)); res.append(r)
    out = dict(res[0])
    out["n_variants"] = len(res)
    out["n_fell"] = sum(r["fell"] is not None for r in res)
    vxs = [r.get("vx", float("nan")) if r["fell"] is None else float("nan") for r in res]
    out["vx_worst"] = float(np.nanmin(vxs)) if np.any(np.isfinite(vxs)) else float("nan")
    return float(np.mean(scores)), out


def _eval(args):
    x, gait, v0, duration, t_measure, assist, robust = args
    return evaluate(_SIM, unpack(x, gait), gait, v0, duration, t_measure, assist, robust)


def pack(p: dict, gait: str) -> np.ndarray:
    """Inverse of unpack; parameters missing from ``p`` take their initial value."""
    spec = param_spec(gait)
    x = initial_x(gait)
    for i, (name, lo, hi, _) in enumerate(spec):
        if name in p:
            x[i] = (p[name] - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0)


def optimise(gait: str, gens: int, popsize: int, workers: int, v0: float,
             duration: float, t_measure: float, sigma: float, seed: int, out_dir: Path,
             assist: float = 0.0, init: dict | None = None, robust: int = 1,
             name: str | None = None):
    import cma
    x0 = pack(init, gait) if init else initial_x(gait)
    es = cma.CMAEvolutionStrategy(x0, sigma, {"bounds": [0.0, 1.0], "popsize": popsize,
                                              "seed": seed, "verbose": -9})
    best = (-1e9, None, None)
    t0 = time.time()
    with Pool(workers, initializer=_init) as pool:
        for g in range(gens):
            xs = es.ask()
            res = pool.map(_eval, [(x, gait, v0, duration, t_measure, assist, robust) for x in xs])
            fit = [-s for s, _ in res]
            es.tell(xs, fit)
            i = int(np.argmin(fit))
            if -fit[i] > best[0]:
                best = (-fit[i], xs[i], res[i][1])
            if g % 10 == 0 or g == gens - 1:
                b = best[2] or {}
                print(f"[{gait}] gen {g:4d}  best score {best[0]:6.2f}  vx {b.get('vx', float('nan')):5.2f}  "
                      f"S {b.get('S', float('nan')):4.2f}  h {b.get('h_mean', float('nan')):.3f}  "
                      f"pitch {b.get('pitch_rms', float('nan')):.3f}  gap {b.get('min_axle_gap', float('nan')):.3f}  "
                      f"ydrift {b.get('y_drift', float('nan')):+.2f}  "
                      f"worst vx {b.get('vx_worst', float('nan')):5.2f}  fell {b.get('n_fell', 0)}/{b.get('n_variants', 1)}  "
                      f"({time.time() - t0:5.0f} s)", flush=True)
    p = unpack(best[1], gait)
    rec = {"gait": gait, "assist": assist, "score": best[0], "result": best[2], "params": p,
           "balance": "rich" if RICH else "basic", "robust": robust,
           "harmonics": HARM,
           "v0": v0, "duration": duration, "t_measure": t_measure,
           "kp": KP_LEG, "kd": KD_LEG, "kd_wheel": KD_WHEEL,
           "physics": "scene_flat.xml, 0.5 ms RK4, 50 Hz targets, leg PD Kp/Kd as above, "
                      "DC-motor torque-speed clip (real limits)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or f"{gait}{'_assist' if assist > 0 else ''}"
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1))
    rec["_file"] = str(out_dir / f"{stem}.json")
    return rec


def export_ref(rec: dict, out: Path, duration: float = 12.0, t_from: float = 6.0,
               n_bins: int = 50) -> dict:
    """Tabulate each leg's thigh / calf angle over one stride of a saved gait
    (the ACTUAL joint angles, not the targets), for xr.gait_reference."""
    gait = rec["gait"]
    ctrl = GaitController(rec["params"], gait)
    r = Sim().rollout(ctrl, rec["v0"], duration, rec["t_measure"], record=True,
                      assist=rec.get("assist", 0.0))
    tr = np.array(r["trace"])
    keep = tr[:, 0] >= t_from
    tr = tr[keep]
    f = rec["params"]["freq"]
    joints = {}
    for i, leg in enumerate(LEGS):
        ph = np.mod(f * tr[:, 0] + ctrl.off[i], 1.0)
        b = np.minimum((ph * n_bins).astype(int), n_bins - 1)
        qs = tr[:, 5:]
        th = [float(np.mean(qs[b == k, 4 * i + 1])) if np.any(b == k) else float("nan") for k in range(n_bins)]
        ca = [float(np.mean(qs[b == k, 4 * i + 2])) if np.any(b == k) else float("nan") for k in range(n_bins)]
        # fill empty bins by circular interpolation
        for arr in (th, ca):
            a = np.array(arr); idx = np.arange(n_bins); ok = np.isfinite(a)
            arr[:] = list(np.interp(idx, idx[ok], a[ok], period=n_bins))
        joints[leg] = {"thigh": th, "calf": ca}
    out_rec = {"gait": gait, "freq": f, "offsets": [float(o) for o in ctrl.off],
               "n_bins": n_bins, "joints": joints,
               "speed_mps": r.get("vx"), "assist": rec.get("assist", 0.0),
               "kp": KP_LEG, "kd": KD_LEG,
               "source": "scripts/gait_opt.py (changelog 33): evaluator physics, real motor limits"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_rec, indent=1))
    return out_rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gait", default="all", help="bound | trot | pronk | pace | free | all")
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--popsize", type=int, default=32)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--v0", type=float, default=6.0, help="starting forward speed [m/s]")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--t-measure", type=float, default=1.5, help="speed is averaged after this time")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / "analysis/gait_opt"))
    ap.add_argument("--assist", type=float, default=0.0,
                    help="N.m/rad virtual roll/pitch hold (0 = real robot; e.g. 300 = free "
                         "balance -> propulsion upper bound)")
    ap.add_argument("--init", default=None,
                    help="continue from a saved result (json): its params seed the search")
    ap.add_argument("--balance", default=None, choices=("basic", "rich"),
                    help="rich = extra balance feedback (cl 34), needed without the assist "
                         "(same as env XTERRA_GAIT_BALANCE=rich)")
    ap.add_argument("--robust", type=int, default=1,
                    help=f"score = mean over the first N of {len(VARIANTS)} variants "
                         "(Kp/Kd +-10 %%, trunk kicks); 1 = nominal only")
    ap.add_argument("--name", default=None, help="output file stem (default <gait>[_assist])")
    ap.add_argument("--replay", default=None, help="re-simulate a saved result (json)")
    ap.add_argument("--export-ref", default=None,
                    help="with --replay: write the gait's joint reference table (json) here")
    a = ap.parse_args()
    global RICH
    if a.balance:
        RICH = a.balance == "rich"
        os.environ["XTERRA_GAIT_BALANCE"] = a.balance      # worker processes see it too

    if a.replay:
        rec = json.loads(Path(a.replay).read_text())
        if a.export_ref:
            o = export_ref(rec, Path(a.export_ref))
            print(f"reference written: {a.export_ref}  (gait {o['gait']}, {o['freq']:.2f} Hz, "
                  f"offsets {o['offsets']}, speed {o['speed_mps']})")
            return 0
        sim = Sim()
        for i, (pd_scale, kick) in enumerate(VARIANTS[:max(1, a.robust)]):
            r = sim.rollout(GaitController(rec["params"], rec["gait"]), rec["v0"], a.duration,
                            rec["t_measure"], assist=rec.get("assist", 0.0),
                            pd_scale=pd_scale, kick=kick)
            print(f"variant {i}: Kp/Kd x{pd_scale}, kick {kick}")
            print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
        return 0

    init = None
    if a.init:
        init = json.loads(Path(a.init).read_text())["params"]
        need = max([int(k[-1]) for k in init if k[:2] in ("F_", "R_") and k[-2] in "ab"] or [1])
        if need > HARM:
            raise SystemExit(f"--init {a.init} uses {need} harmonics: set XTERRA_GAIT_HARMONICS={need}")
    gaits = ["bound", "trot", "pronk", "free"] if a.gait == "all" else a.gait.split(",")
    rows = []
    for g in gaits:
        rec = optimise(g, a.gens, a.popsize, a.workers, a.v0, a.duration, a.t_measure,
                       a.sigma, a.seed, Path(a.out), assist=a.assist, init=init,
                       robust=a.robust, name=a.name if len(gaits) == 1 else None)
        r = rec["result"]
        # confirm it holds for twice as long, on every robustness variant used
        _, chk = evaluate(Sim(), rec["params"], g, a.v0, 2 * a.duration, a.t_measure,
                          a.assist, a.robust)
        rows.append((g, r, chk))
        print(f"saved {rec['_file']}", flush=True)
    print(f"\n| gait | vx ({a.duration:g} s) | vx ({2 * a.duration:g} s check) | worst vx (check) | "
          "falls (check) | S | h mean | pitch rms | y drift | min axle gap | motor-sat frac |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, r, c in rows:
        f = lambda d, k: f"{d[k]:.2f}" if isinstance(d.get(k), float) else "-"  # noqa: E731
        print(f"| {g} | {f(r, 'vx')} | {f(c, 'vx')} | {f(c, 'vx_worst')} | {c['n_fell']}/{c['n_variants']} | "
              f"{f(r, 'S')} | {f(r, 'h_mean')} | {f(r, 'pitch_rms')} | {f(r, 'y_drift')} | "
              f"{f(r, 'min_axle_gap')} | {f(r, 'sat_frac')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
