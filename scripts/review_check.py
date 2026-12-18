#!/usr/bin/env python3
"""Changelog 51: review-meet checklist for one exported policy (CPU MuJoCo).

    python scripts/review_check.py <dir with final.pt + deploy.yaml> [--jobs 6] [--out DIR]

Runs the evaluator on the cases the organisers' review meet (2026-11-28,
``XTerra Robotics Review Meet (3).pdf``) looks at, and grades what it flags:

  case       command                       checks
  ---------  ----------------------------  -------------------------------------
  stand      0, 0, 0                       drift, pose
  vx2/4/6/9  forward 2 / 4 / 6 / 9 m/s     start nose-dive, height, knee-trunk
                                           gap, hip spread, motor saturation
                                           (front wheel ahead of COM: shown,
                                           not flagged)
  vy         0, 0.8, 0                     sideways tracking
  yaw9       9, 0, 0.3                     turning at speed
  stop9      9 m/s for 7 s, then 0         braking: peak deceleration, nose-dive

A fall anywhere = FAIL. The rest are FLAGS (the reviewers' visual judgement,
proxied by thresholds), reported with the measured value:

  knee/leg clearance  < 4.5 cm        ("leave a safe gap")
  start nose-down     > 4 deg         ("avoid nosedive at high acceleration")
  stop nose-down      > 5 deg, peak decel > 7 m/s^2 ("smooth", "no sudden motion")
  height              < 0.41 m or > 4 cm spread over the forward cases
  hip abduction       > 0.25 rad      ("keep the hip-side joint at 0")
  sideways / yaw      < 70 % of the command (yaw9: < 40 %)

Writes ``review.md`` and ``review.json`` (``pass`` = no fall; ``flags`` list).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SCENE = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
CASES = {
    "stand": ("--cmd-vel", "0", "0", "0", "--duration", "8"),
    "vx2": ("--cmd-vel", "2", "0", "0", "--duration", "8"),
    "vx4": ("--cmd-vel", "4", "0", "0", "--duration", "8"),
    "vx6": ("--cmd-vel", "6", "0", "0", "--duration", "8"),
    "vx9": ("--cmd-vel", "9", "0", "0", "--duration", "10"),
    "vy": ("--cmd-vel", "0", "0.8", "0", "--duration", "8"),
    "yaw9": ("--cmd-vel", "9", "0", "0.3", "--duration", "10"),
    "stop9": ("--cmd-schedule", "0:9,0,0;7:0,0,0", "--duration", "11"),
}
FWD = ("vx2", "vx4", "vx6", "vx9")


def _load(p: Path) -> dict:
    with open(p) as f:
        rd = csv.reader(f)
        h = next(rd)
        a = np.array([[float(x) for x in r] for r in rd])
    return {k: a[:, i] for i, k in enumerate(h)}


def _fk_front_ahead(sim: dict, t0: float) -> float:
    """Worst (min) x of a front axle ahead of the whole-robot COM, base frame."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(REPO / SCENE))
    d = mujoco.MjData(m)
    qa = {m.joint(i).name: m.jnt_qposadr[i] for i in range(m.njnt)}
    b = m.body("base").id
    worst = math.inf
    for i in np.where(sim["t"] >= t0)[0][::20]:
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        for L in LEGS:
            for j in ("hip", "thigh", "calf"):
                d.qpos[qa[f"{L}_{j}_joint"]] = sim[f"q_{L}_{j}_joint"][i]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        com = d.subtree_com[b] - d.xpos[b]
        for L in ("FL", "FR"):
            x = d.site_xpos[m.site(f"{L}_axle").id][0] - d.xpos[b][0] - com[0]
            worst = min(worst, float(x))
    return worst


def run_case(policy_dir: Path, out: Path, name: str) -> Path:
    rd = out / name
    log = out / f"{name}.log"
    cmd = [sys.executable, "scripts/sim2sim_mujoco_dhav1w.py", "--model", SCENE,
           "--policy", str(policy_dir / "final.pt"), "--deploy-cfg", str(policy_dir / "deploy.yaml"),
           *CASES[name], "--analyze", "--analyze-dir", str(rd), "--analyze-settle", "3",
           "--no-analyze-rewards", "--plot-format", "none"]
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, check=False)
    return rd


def grade(out: Path, cases=tuple(CASES)) -> dict:
    res: dict = {"cases": {}, "flags": [], "fell": []}
    for name in cases:
        rd = out / name
        try:
            M = json.loads((rd / "metrics.json").read_text())
            pol = _load(rd / "timeseries_policy.csv")
            sim = _load(rd / "timeseries_sim.csv")
        except (OSError, ValueError, KeyError) as e:
            res["cases"][name] = {"error": str(e)}
            res["fell"].append(name)
            continue
        st, tr = M["stability"], M["tracking"]
        t = pol["t"]
        s = t >= 3.0
        pitch = np.degrees(pol["pitch"])          # + = nose down
        c = {"vx": tr["achieved_vx_mean"], "vy": tr["achieved_vy_mean"], "wz": tr["achieved_wz_mean"],
             "fell": bool(st["fell"]), "z_mean": float(np.mean(pol["base_z"][s])),
             "clear_cm": 100.0 * float(M["self_collision"]["min_clearance_m"]),
             "start_nose_deg": float(np.max(pitch[t < 3.0])),
             "hip_abd_max": (M["stance"]["all"] or {}).get("abduction_abs_max"),
             "sat_max": max(M["per_joint"][f"{L}_{j}_joint"]["saturated_frac"]
                            for L in LEGS for j in ("thigh", "calf")),
             "xy_drift_10s": st["xy_drift_m_per_10s"]}
        if name in FWD or name in ("yaw9", "stop9"):
            c["front_ahead_min_cm"] = 100.0 * _fk_front_ahead(sim, 3.0)
        if name == "stop9":
            vs = np.convolve(pol["v_x"], np.ones(5) / 5, "same")
            acc = np.gradient(vs, t)
            b = t >= 7.0
            c["brake_peak_decel"] = float(-acc[b].min())
            c["brake_nose_deg"] = float(pitch[b].max())
            below = vs[b] < 0.3
            c["stop_time_s"] = float(t[b][np.argmax(below)] - 7.0) if below.any() else None
        res["cases"][name] = c
        if c["fell"]:
            res["fell"].append(name)

    C = res["cases"]
    F = res["flags"]

    def flag(cond, msg):
        if cond:
            F.append(msg)

    ok = {k: v for k, v in C.items() if "error" not in v}
    for k, v in ok.items():
        flag(v["clear_cm"] < 4.5, f"{k}: leg clearance {v['clear_cm']:.1f} cm < 4.5")
        if v.get("hip_abd_max") is not None:
            flag(v["hip_abd_max"] > 0.25, f"{k}: hip abduction {v['hip_abd_max']:.2f} rad > 0.25")
    for k in FWD:
        if k in ok:
            flag(ok[k]["start_nose_deg"] > 4.0, f"{k}: start nose-down {ok[k]['start_nose_deg']:.1f} deg > 4")
            flag(ok[k]["z_mean"] < 0.41, f"{k}: base height {ok[k]['z_mean']:.3f} m < 0.41")
    zs = [ok[k]["z_mean"] for k in FWD if k in ok]
    if zs:
        flag(max(zs) - min(zs) > 0.04, f"height spread {100 * (max(zs) - min(zs)):.1f} cm over 2-9 m/s > 4")
    if "stop9" in ok:
        v = ok["stop9"]
        flag(v["brake_peak_decel"] > 7.0, f"stop9: peak decel {v['brake_peak_decel']:.1f} m/s^2 > 7")
        flag(v["brake_nose_deg"] > 5.0, f"stop9: braking nose-down {v['brake_nose_deg']:.1f} deg > 5")
    if "vy" in ok:
        flag(abs(ok["vy"]["vy"]) < 0.7 * 0.8, f"vy: {ok['vy']['vy']:.2f} for 0.8")
    if "yaw9" in ok:
        flag(abs(ok["yaw9"]["wz"]) < 0.4 * 0.3, f"yaw9: wz {ok['yaw9']['wz']:.2f} for 0.3")
    if "stand" in ok:
        flag(ok["stand"]["xy_drift_10s"] > 0.1, f"stand: drift {ok['stand']['xy_drift_10s']:.2f} m/10 s")
    res["pass"] = not res["fell"]
    res["vx9"] = (ok.get("vx9") or {}).get("vx")
    return res


def write(out: Path, res: dict) -> None:
    (out / "review.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Review-meet check", "",
         f"**{'PASS' if res['pass'] else 'FAIL'}** (falls: {', '.join(res['fell']) or 'none'}), "
         f"{len(res['flags'])} flag(s), vx9 {res.get('vx9') or float('nan'):.2f} m/s", ""]
    L += [f"- {f}" for f in res["flags"]] or ["- no flags"]
    keys = ("vx", "vy", "wz", "z_mean", "clear_cm", "start_nose_deg", "front_ahead_min_cm",
            "hip_abd_max", "sat_max", "brake_peak_decel", "brake_nose_deg", "stop_time_s", "fell")
    L += ["", "| case | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for k, v in res["cases"].items():
        cells = []
        for key in keys:
            x = v.get(key)
            cells.append(f"{x:.3g}" if isinstance(x, float) else ("" if x is None else str(x)))
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    (out / "review.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy_dir", type=Path, help="folder with final.pt and deploy.yaml")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    a = ap.parse_args()
    out = (a.out or a.policy_dir / "review").resolve()
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(lambda n: run_case(a.policy_dir.resolve(), out, n), a.cases))
    res = grade(out, a.cases)
    write(out, res)
    print((out / "review.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
