#!/usr/bin/env python3
"""Changelog 65: pass/fail gate for param7 checkpoints, on the DEPLOYED artifact.

For each checkpoint:
  1. export final.pt with the command-rate limiter (export_final_fused.py --cmd-rate);
  2. set the declared top speed (deploy.yaml twist_command) to --declare;
  3. replay a standing start at the declared speed and measure posture
     (scripts/launch_geometry.py);
  4. run the scorecard on the organisers' motor (flipq, --long-slopes --stress);
  5. grade:
       * 0 falls and 0 self-collisions (stairs cases reported, not gating);
       * min clearance >= 2 cm outside stairs;
       * launch posture: nose-down <= 5 deg, height >= 0.36 m, front axle not
         behind the hip, track 0.26-0.48 m, knee >= -2.5 rad, |hip| <= 0.35;
       * v_y and yaw tracking on flat at +-0.5 / +-1 within 15 % (+0.05 abs).
     Among passing checkpoints the highest clean max vx wins.

    python scripts/gate_param7.py logs/.../model_2000.pt logs/.../model_4000.pt
    python scripts/gate_param7.py CKPT --declare 7.6         # trimmed range
    python scripts/gate_param7.py CKPT --quick                # launch only, no scorecard

Writes analysis/gate_param7/<run>/<model>/{final.pt, deploy.yaml, launch/,
scorecard/, gate.json} and prints a ranked table. Exit 0 if any checkpoint passes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import launch_geometry  # noqa: E402

PY = os.environ.get("PY") or (str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").exists()
                              else sys.executable)
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
# cl 67: leg motor law the candidate is graded on (flipq = organisers' quadratic
# curve both ways; quadlin = quadratic driving, linear braking), and whether
# sideways (v_y) tracking is graded (off for the hip-locked LSTM run, which
# cannot step sideways by design).
GATE_BRAKE = (os.environ.get("XTERRA_GATE_BRAKE", "") or "flipq").strip().lower()
GATE_VY = os.environ.get("XTERRA_GATE_VY", "1") != "0"


def _run(cmd: list[str], log: Path, env: dict | None = None) -> int:
    with open(log, "w") as f:
        return subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                              env={**os.environ, **(env or {})}).returncode


def _f(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _organiser_motor(dep: dict) -> None:
    """Declare the organisers' evaluation motor whatever the checkpoint was
    trained on (they fix the limits in the final eval). Our evaluator scales
    the quadratic curve by the declared limits, so a checkpoint whose
    deploy.yaml still carries the old 40 N.m / 19.03 rad/s line (param6) would
    otherwise be graded at ~32.6 N.m stall torque."""
    names = dep["joint_names"]
    leg = lambda n: "wheel" not in n  # noqa: E731
    knee = lambda n: n.endswith("_calf_joint")  # noqa: E731
    dep["effort_limit"] = [77.42 if knee(n) else 38.71 if leg(n) else 14.0 for n in names]
    act = dep.setdefault("actuator", {})
    act["kind"] = ["dc_motor"] * len(names)
    act["saturation_effort"] = [130.8433056003111 if knee(n) else 65.42165280015556 if leg(n) else 14.0
                                for n in names]
    act["velocity_limit"] = [12.16765 if knee(n) else 24.3353 if leg(n) else 45.0 for n in names]
    act["brake_law"] = [GATE_BRAKE if leg(n) else "flat" for n in names]


def grade_scorecard(csv_path: Path) -> dict:
    rows = list(csv.DictReader(open(csv_path)))
    stairs = lambda r: "stairs" in r["case"]  # noqa: E731
    fell = [f"{r['scenario']}: {r['case']}" for r in rows if r["fell"] == "True" and not stairs(r)]
    selfc = [f"{r['scenario']}: {r['case']}" for r in rows if r["self_collision"] == "True" and not stairs(r)]
    stairs_bad = [f"{r['case']}" for r in rows if stairs(r) and (r["fell"] == "True" or r["self_collision"] == "True")]
    clr = [_f(r["min_clearance_m"]) for r in rows if not stairs(r) and r["fell"] != "True"]
    track = []
    for r in rows:
        if r["scenario"] != "org_flat":
            continue
        vx, vy, wz = _f(r["cmd_vx"]), _f(r["cmd_vy"]), _f(r["cmd_wz"])
        if abs(vx) > 0.01:
            continue
        for cmd, got, axis in ((vy, _f(r["vy_mean"]), "vy"), (wz, _f(r["wz_mean"]), "wz")):
            if axis == "vy" and not GATE_VY:
                continue
            if round(abs(cmd), 2) in (0.5, 1.0) and (axis == "vy" or abs(vy) < 0.01):
                if abs(got - cmd) > 0.15 * abs(cmd) + 0.05:
                    track.append(f"{axis} {cmd:+.1f} -> {got:+.2f}")
    dash = [r for r in rows if r["scenario"] == "dash"]
    clean_vx = [_f(r["vx_mean"]) for r in dash if r["fell"] != "True" and r["self_collision"] != "True"]
    return {"fell": fell, "self_collision": selfc, "stairs_issues": stairs_bad,
            "min_clearance_m": min(clr) if clr else float("nan"), "tracking_fails": track,
            "max_clean_vx": max(clean_vx) if clean_vx else 0.0,
            "dash": {r["cmd_vx"]: round(_f(r["vx_mean"]), 2) for r in dash}}


def gate_one(ckpt: Path, args) -> dict:
    run = ckpt.parent.name
    out = (args.out or REPO / "analysis/gate_param7") / run / ckpt.stem
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"checkpoint": str(ckpt), "out": str(out), "fails": []}
    final = out / "final.pt"
    rc = _run([PY, "scripts/export_final_fused.py", str(ckpt), "--cmd-rate", *map(str, args.cmd_rate),
               "--out", str(final)], out / "export.log")
    if rc != 0:
        res["fails"].append(f"export failed (see {out / 'export.log'})")
        return res
    # cl 66u: the straight-line heading hold (scripts/add_heading_hold.py, the same
    # law as G240PH2's final.pt) is part of the candidate; XTERRA_GATE_HEADING_HOLD=0 skips it.
    if os.environ.get("XTERRA_GATE_HEADING_HOLD", "1") != "0":
        # cl 67b: XTERRA_GATE_HEADING_ARGS, e.g. "--cap 0.12" keeps the yaw
        # correction under a command-gated hip's opening threshold.
        hh_extra = (os.environ.get("XTERRA_GATE_HEADING_ARGS", "") or "").split()
        rc = _run([PY, "scripts/add_heading_hold.py", str(final), str(final),
                   "--deploy", str(out / "deploy.yaml"), *hh_extra], out / "heading_hold.log")
        if rc != 0:
            res["fails"].append(f"heading hold failed (see {out / 'heading_hold.log'})")
            return res
        res["heading_hold"] = True
    dep = yaml.safe_load(open(out / "deploy.yaml"))
    _organiser_motor(dep)
    tw = dep.setdefault("twist_command", {})
    lo = (tw.get("lin_vel_x") or [-1.5, 9.5])[0]
    tw["lin_vel_x"] = [lo, float(args.declare)]
    tw["lin_vel_x_curriculum"] = [lo, float(args.declare)]
    yaml.safe_dump(dep, open(out / "deploy.yaml", "w"), sort_keys=False)

    env = {"XTERRA_EVAL_LEG_BRAKE": GATE_BRAKE}
    rc = _run([PY, "scripts/sim2sim_mujoco_dhav1w.py", "--policy", str(final), "--model", str(SCENE),
               "--cmd-vel", str(args.declare), "0", "0", "--duration", "8", "--analyze",
               "--analyze-dir", str(out / "launch"), "--analyze-settle", "0",
               "--no-analyze-rewards", "--plot-format", "none"], out / "launch.log", env)
    if rc != 0:
        res["fails"].append("launch replay failed")
    else:
        geo = launch_geometry.analyze(out / "launch")
        res["launch"] = {k: v for k, v in geo.items() if k != "windows"}
        res["fails"] += [f"launch: {g}" for g in geo["gate_fails"]]
    if not args.quick:
        rc = _run([PY, "scripts/eval_scorecard_dhav1w.py", str(final), "--long-slopes", "--stress",
                   "--out", str(out / "scorecard")], out / "scorecard.log", env)
        csv_path = out / "scorecard/scenarios.csv"
        if not csv_path.exists():
            res["fails"].append("scorecard failed")
        else:
            sc = grade_scorecard(csv_path)
            res["scorecard"] = sc
            res["fails"] += [f"fell: {x}" for x in sc["fell"]]
            res["fails"] += [f"self-collision: {x}" for x in sc["self_collision"]]
            if sc["min_clearance_m"] < 0.02:
                res["fails"].append(f"clearance {100 * sc['min_clearance_m']:.1f} cm < 2 cm")
            res["fails"] += [f"tracking: {x}" for x in sc["tracking_fails"]]
    res["pass"] = not res["fails"]
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", type=Path, nargs="+")
    ap.add_argument("--declare", type=float, default=9.5, help="declared top speed (deploy.yaml)")
    ap.add_argument("--cmd-rate", type=float, nargs=3, default=[3.5, 3.0, 4.0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="launch posture only, skip the scorecard")
    a = ap.parse_args()
    results = []
    for ck in a.checkpoints:
        print(f"[gate] {ck} ...", flush=True)
        r = gate_one(ck, a)
        results.append(r)
        sc = r.get("scorecard", {})
        print(f"[gate] {'PASS' if r['pass'] else 'FAIL'}  max clean vx {sc.get('max_clean_vx', float('nan')):.2f}"
              f"  launch nose {r.get('launch', {}).get('launch_nose_deg', float('nan')):.1f} deg", flush=True)
        for f in r["fails"][:12]:
            print(f"         - {f}")
    results.sort(key=lambda r: (not r["pass"], -r.get("scorecard", {}).get("max_clean_vx", 0.0)))
    print("\n[gate] ranking (passing first, then clean speed):")
    for r in results:
        sc, la = r.get("scorecard", {}), r.get("launch", {})
        print(f"  {'PASS' if r['pass'] else 'fail'}  {sc.get('max_clean_vx', float('nan')):5.2f} m/s  "
              f"falls {len(sc.get('fell', []))} self {len(sc.get('self_collision', []))}  "
              f"nose {la.get('launch_nose_deg', float('nan')):4.1f}  {r['checkpoint']}")
    return 0 if any(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
