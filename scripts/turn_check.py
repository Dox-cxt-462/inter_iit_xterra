#!/usr/bin/env python3
"""Changelog 47: turning-at-speed check (falls, lean, hips, yaw tracking).

    python scripts/turn_check.py <dir with final.pt + deploy.yaml> [--out <dir>/turn]
    python scripts/turn_check.py submission

Runs the CPU evaluator for 10 s at each (vx, wz) below -- every command at or
under the training turn limit |vx * wz| <= 0.3 g -- and prints / writes
turn.md:

  yaw got / asked   mean yaw rate after 3 s vs the command (tracking %)
  lean              base roll, mean and max |roll| [deg] (the robot should
                    stay upright in a turn: target max <= 10 deg)
  hip               max |hip abduction| from default [rad] (splayed legs:
                    target <= 0.30)
  min h             lowest base height (fall / collapse check)
  side slip         mean sideways body velocity [m/s]
  verdict           OK, or what is off
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CASES = ((2.0, 1.0), (4.75, 0.62), (4.75, -0.62), (7.0, 0.42), (9.5, 0.31), (9.5, -0.31))
SCENE = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"


def _load(p: Path) -> dict:
    with open(p) as f:
        head = f.readline().strip().split(",")
    a = np.loadtxt(p, delimiter=",", skiprows=1)
    return {h: a[:, i] for i, h in enumerate(head)}


def _run(policy_dir: Path, out: Path, vx: float, wz: float, scene: str) -> Path:
    d = out / f"v{vx:g}_w{wz:+g}"
    subprocess.run([sys.executable, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"),
                    "--model", str(REPO / scene),
                    "--policy", str(policy_dir / "final.pt"),
                    "--deploy-cfg", str(policy_dir / "deploy.yaml"),
                    "--cmd-vel", str(vx), "0", str(wz), "--duration", "10",
                    "--analyze", "--analyze-dir", str(d), "--analyze-settle", "3",
                    "--no-analyze-rewards", "--plot-format", "none"],
                   cwd=REPO, stdout=open(str(d) + ".log", "w"), stderr=subprocess.STDOUT)
    return d


def summarize(d: Path, vx_cmd: float, wz_cmd: float) -> dict:
    p, s = _load(d / "timeseries_policy.csv"), _load(d / "timeseries_sim.csv")
    k, ks = p["t"] > 3.0, s["t"] > 3.0
    roll = np.degrees(p["roll"][k])
    hip = max(np.abs(s[f"q_{l}_hip_joint"][ks] - s[f"q_{l}_hip_joint"][s["t"] < 0.2].mean()).max()
              for l in ("FL", "FR", "RL", "RR"))
    r = {"vx_cmd": vx_cmd, "wz_cmd": wz_cmd, "vx": float(p["v_x"][k].mean()),
         "wz": float(p["w_z"][k].mean()), "roll_mean": float(np.abs(roll).mean()),
         "roll_max": float(np.abs(roll).max()), "hip_max": float(hip),
         "min_h": float(p["base_z"].min()), "slip": float(np.abs(p["v_y"][k]).mean())}
    r["track"] = r["wz"] / wz_cmd if wz_cmd else float("nan")
    bad = []
    if r["min_h"] < 0.25:
        bad.append("FELL")
    if r["roll_max"] > 10.0:
        bad.append(f"lean {r['roll_max']:.0f} deg")
    if r["hip_max"] > 0.30:
        bad.append(f"hips {r['hip_max']:.2f} rad")
    if not (0.7 <= r["track"] <= 1.3):
        bad.append(f"turns {r['track'] * 100:.0f} %")
    r["verdict"] = "OK" if not bad else ", ".join(bad)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy_dir")
    ap.add_argument("--out", default=None, help="default <policy_dir>/turn")
    ap.add_argument("--scene", default=SCENE)
    a = ap.parse_args()
    pd = Path(a.policy_dir).resolve()
    out = Path(a.out).resolve() if a.out else pd / "turn"
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(CASES)) as ex:
        dirs = list(ex.map(lambda c: _run(pd, out, c[0], c[1], a.scene), CASES))
    lines = [f"# Turn check: {pd.name} ({Path(a.scene).name}, 10 s each, stats after 3 s)", "",
             "| vx cmd | wz cmd | vx got | wz got | tracking | lean mean / max deg | hip max rad | min h m | side slip m/s | verdict |",
             "| --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |"]
    n_ok = 0
    for (vx, wz), d in zip(CASES, dirs):
        try:
            r = summarize(d, vx, wz)
        except (OSError, ValueError, KeyError) as e:
            lines.append(f"| {vx} | {wz:+} | - | - | - | - | - | - | - | run failed ({e}) |")
            continue
        n_ok += r["verdict"] == "OK"
        lines.append(f"| {vx} | {wz:+} | {r['vx']:.2f} | {r['wz']:+.2f} | {r['track'] * 100:.0f} % | "
                     f"{r['roll_mean']:.1f} / {r['roll_max']:.1f} | {r['hip_max']:.2f} | {r['min_h']:.3f} | "
                     f"{r['slip']:.2f} | {r['verdict']} |")
    lines += ["", f"{n_ok}/{len(CASES)} cases OK (targets: no fall, lean <= 10 deg, hips <= 0.30 rad, "
              "turn rate 70-130 % of the command)."]
    txt = "\n".join(lines) + "\n"
    (out / "turn.md").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
