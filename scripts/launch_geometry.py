#!/usr/bin/env python3
"""Changelog 65: posture / geometry of a replay, and the param7 penalties on it.

Reads a ``sim2sim_mujoco_dhav1w.py --analyze`` directory (flat ground) and
reports, per time window and overall:

  height (base z), pitch (+ = nose down), wheel track front / rear, front axle
  x relative to the hip, deepest knee fold, furthest inward hip swing, and the
  param7 penalty costs recomputed in numpy with the training thresholds
  (knee -2.45, |hip| 0.30, floor 0.38 m, nose 0.06 rad, front axle >= hip,
  track 0.26-0.48 m).

    python scripts/launch_geometry.py analysis/run/launch [--json out.json]
    python scripts/launch_geometry.py DIR --gate        # exit 1 on a gate fail
"""
from __future__ import annotations

import argparse
import csv
import os
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf", "wheel"))
HIP_X = 0.2235

# param7 thresholds (env_cfg._add_param7_rewards)
KNEE_LIMIT, HIP_LIMIT, FLOOR, NOSE_ALLOW = -2.45, 0.30, 0.38, 0.06
TRACK_LO, TRACK_HI = 0.26, 0.48
# gate (changelog 65)
# cl 67: XTERRA_GATE_NOSE_DEG / XTERRA_GATE_MIN_HEIGHT tighten the launch limits
# (the LSTM run: nose-down <= 3 deg while accelerating, height near stance).
GATE = {"launch_nose_deg": float(os.environ.get("XTERRA_GATE_NOSE_DEG", "") or 5.0),
        "min_height_m": float(os.environ.get("XTERRA_GATE_MIN_HEIGHT", "") or 0.36), "front_ahead_m": 0.0,
        "track_lo_m": 0.26, "track_hi_m": 0.48, "knee_min_rad": -2.5, "hip_abs_rad": 0.30}


def _rows(d: Path) -> list[dict]:
    sim = list(csv.DictReader(open(d / "timeseries_sim.csv")))
    pol = list(csv.DictReader(open(d / "timeseries_policy.csv")))
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(m)
    adr = [m.joint(n).qposadr[0] for n in JOINTS]
    wid = [m.body(f"{l}_wheel").id for l in LEGS]
    ts = np.array([float(r["t"]) for r in sim])
    out = []
    for p in pol:
        t = float(p["t"])
        s = sim[int(np.clip(np.searchsorted(ts, t), 0, len(sim) - 1))]
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        q = {n: float(s["q_" + n]) for n in JOINTS}
        for a, n in zip(adr, JOINTS):
            data.qpos[a] = q[n]
        mujoco.mj_kinematics(m, data)
        w = data.xpos[wid]
        inward = [(-q[f"{l}_hip_joint"] if l[1] == "L" else q[f"{l}_hip_joint"]) for l in LEGS]
        out.append({
            "t": t, "vx": float(p["v_x"]), "cmd_vx": float(p["cmd_vx"]),
            "y": float(p.get("base_y", 0.0) or 0.0), "yaw": float(p.get("yaw", 0.0) or 0.0),
            "vy": float(p.get("v_y", 0.0) or 0.0),
            "z": float(p["base_z"]), "pitch": float(p["pitch"]),
            "track_f": w[0, 1] - w[1, 1], "track_r": w[2, 1] - w[3, 1],
            "front_ahead": float(np.mean(w[:2, 0])) - HIP_X,
            "knee_min": min(q[f"{l}_calf_joint"] for l in LEGS),
            "hip_in": max(inward), "hip_abs": max(abs(q[f"{l}_hip_joint"]) for l in LEGS),
            "knee_cost": sum(max(KNEE_LIMIT - q[f"{l}_calf_joint"], 0.0) ** 2 for l in LEGS) / 0.01,
            "hip_cost": sum(max(abs(q[f"{l}_hip_joint"]) - HIP_LIMIT, 0.0) ** 2 for l in LEGS) / 0.01,
        })
    for r in out:
        r["floor_cost"] = (max(FLOOR - r["z"], 0.0) / 0.03) ** 2
        r["nose_cost"] = (max(math.sin(r["pitch"]) - math.sin(NOSE_ALLOW), 0.0) / 0.05) ** 2
        r["front_cost"] = (max(-r["front_ahead"], 0.0) / 0.03) ** 2
        r["track_cost"] = sum(((max(TRACK_LO - d, 0.0) + max(d - TRACK_HI, 0.0)) / 0.03) ** 2
                              for d in (r["track_f"], r["track_r"]))
        for k in ("knee_cost", "hip_cost", "floor_cost", "nose_cost", "front_cost", "track_cost"):
            r[k] = min(r[k], 25.0 * (4 if k in ("knee_cost", "hip_cost") else 2 if k == "track_cost" else 1))
    return out


def analyze(d: Path) -> dict:
    rows = _rows(d)
    early = [r for r in rows if r["t"] < 3.0]
    cruise = [r for r in rows if r["t"] >= max(rows[-1]["t"] - 2.0, 0.0)]
    costs = ("knee_cost", "hip_cost", "floor_cost", "nose_cost", "front_cost", "track_cost")
    res = {
        "launch_nose_deg": math.degrees(max(r["pitch"] for r in early)),
        "min_height_m": min(r["z"] for r in rows if r["t"] >= 0.3),
        "cruise_height_m": float(np.mean([r["z"] for r in cruise])),
        "cruise_vx": float(np.mean([r["vx"] for r in cruise])),
        "front_ahead_m": float(np.mean([r["front_ahead"] for r in cruise])),
        "track_f_m": float(np.mean([r["track_f"] for r in cruise])),
        # cl 66p: straight-line drift over the whole replay (review: no drift)
        "y_drift_m": rows[-1]["y"] - rows[0]["y"],
        "yaw_drift_deg": math.degrees(math.atan2(math.sin(rows[-1]["yaw"] - rows[0]["yaw"]),
                                                 math.cos(rows[-1]["yaw"] - rows[0]["yaw"]))),
        "cruise_vy_rms": float(np.sqrt(np.mean([r["vy"] ** 2 for r in cruise]))),
        "track_r_m": float(np.mean([r["track_r"] for r in cruise])),
        "knee_min_rad": min(r["knee_min"] for r in rows),
        "hip_in_rad": max(r["hip_in"] for r in rows),
        "hip_abs_rad": max(r["hip_abs"] for r in rows),
        "mean_cost": {k: float(np.mean([r[k] for r in rows])) for k in costs},
        "active_frac": {k: float(np.mean([r[k] > 0 for r in rows])) for k in costs},
    }
    g = []
    if res["launch_nose_deg"] > GATE["launch_nose_deg"]:
        g.append(f"launch nose-down {res['launch_nose_deg']:.1f} deg > {GATE['launch_nose_deg']}")
    if res["min_height_m"] < GATE["min_height_m"]:
        g.append(f"min height {res['min_height_m']:.3f} m < {GATE['min_height_m']}")
    # cl 66o: the user ruled the front-axle position is NOT a requirement (it only
    # guards against tipping forward, which the nose / height / fall checks
    # cover). Reported, not gating; XTERRA_GATE_FRONT_AXLE=1 restores the check.
    import os
    if abs(res.get("y_drift_m", 0.0)) > 1.0:
        g.append(f"drift {res['y_drift_m']:+.2f} m sideways on a straight run")
    if abs(res.get("yaw_drift_deg", 0.0)) > 10.0:
        g.append(f"heading drift {res['yaw_drift_deg']:+.1f} deg on a straight run")
    if os.environ.get("XTERRA_GATE_FRONT_AXLE", "0") == "1" and res["front_ahead_m"] < GATE["front_ahead_m"]:
        g.append(f"front axle {100 * res['front_ahead_m']:.1f} cm behind the hip")
    for k in ("track_f_m", "track_r_m"):
        if not GATE["track_lo_m"] <= res[k] <= GATE["track_hi_m"]:
            g.append(f"{k} {res[k]:.3f} outside {GATE['track_lo_m']}-{GATE['track_hi_m']}")
    if res["knee_min_rad"] < GATE["knee_min_rad"]:
        g.append(f"knee fold {res['knee_min_rad']:.2f} rad < {GATE['knee_min_rad']}")
    if res["hip_abs_rad"] > GATE["hip_abs_rad"] + 0.05:
        g.append(f"hip {res['hip_abs_rad']:.2f} rad > {GATE['hip_abs_rad']} (+0.05 grace)")
    cmd = float(np.mean([r["cmd_vx"] for r in cruise]))
    if cmd > 1.0 and res["cruise_vx"] < 0.5 * cmd:
        g.append(f"not moving: cruise {res['cruise_vx']:.2f} m/s at a {cmd:.1f} m/s command (< 50 %)")
    res["gate_fails"] = g
    res["windows"] = []
    for a, b in ((0, 0.3), (0.3, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 8), (8, 99)):
        w = [r for r in rows if a <= r["t"] < b]
        if w:
            res["windows"].append({"t": f"{a}-{b}", **{k: float(np.mean([r[k] for r in w])) for k in
                                   ("vx", "z", "pitch", "track_f", "track_r", "front_ahead")}})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--gate", action="store_true", help="exit 1 if any dir fails the gate")
    a = ap.parse_args()
    allres, fail = {}, False
    for d in a.dirs:
        r = analyze(d)
        allres[str(d)] = r
        print(f"== {d}")
        print(f"{'window':>9} {'vx':>5} {'z cm':>6} {'pitch':>6} {'trackF':>7} {'trackR':>7} {'F ahead':>8}")
        for w in r["windows"]:
            print(f"{w['t']:>9} {w['vx']:5.2f} {100 * w['z']:6.1f} {math.degrees(w['pitch']):6.1f} "
                  f"{100 * w['track_f']:7.1f} {100 * w['track_r']:7.1f} {100 * w['front_ahead']:8.1f}")
        print(f"  launch nose {r['launch_nose_deg']:.1f} deg | min height {100 * r['min_height_m']:.1f} cm"
              f" | knee min {r['knee_min_rad']:.2f} | hip inward {r['hip_in_rad']:.2f} |hip| {r['hip_abs_rad']:.2f}"
              f" | cruise {r['cruise_vx']:.2f} m/s")
        print("  mean cost  " + "  ".join(f"{k.replace('_cost', '')} {v:.3f}" for k, v in r["mean_cost"].items()))
        print("  active     " + "  ".join(f"{k.replace('_cost', '')} {100 * v:.0f}%" for k, v in r["active_frac"].items()))
        print("  GATE: " + ("PASS" if not r["gate_fails"] else "FAIL -- " + "; ".join(r["gate_fails"])))
        fail |= bool(r["gate_fails"])
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1))
    return 1 if (a.gate and fail) else 0


if __name__ == "__main__":
    sys.exit(main())
