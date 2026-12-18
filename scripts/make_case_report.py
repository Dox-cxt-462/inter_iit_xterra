#!/usr/bin/env python3
"""Every scorecard case of one or more models in one readable file (2026-12-03).

    python scripts/make_case_report.py OUT_DIR NAME=SCORECARD_DIR [NAME=SCORECARD_DIR ...]
    python scripts/make_case_report.py analysis/s9_full_test \
        S8_R3=analysis/s9_full_test/S8R3_BASE S9_R2=analysis/s9_full_test/S9_R2_FINAL_91PLUS

Reads each <SCORECARD_DIR>/scorecard.json (eval_scorecard_dhav1w.py, with the per-case
height-above-ground and drift columns added 2026-12-03) and writes
  OUT_DIR/ALL_CASES.md          summary, per-group summary, failures, every case side by side
  OUT_DIR/ALL_CASES_<NAME>.csv  every field of every case, one row per case

Definitions (all measured while the robot is upright, from 0.5 s on):
  height      base height above the ground straight below it (ray cast, robot parts
              skipped), so slopes and stairs read as clearance, not world z
  fwd / lat   start-to-end displacement in the robot's STARTING frame
  lat drift   = lat, only for cases whose command never asks for sideways or turning motion
  heading drift = heading change minus the commanded turn (integral of the yaw-rate command)
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


def f(x, fmt=".2f", none="-"):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return none
    return none if not math.isfinite(x) else format(x, fmt)


def result(c: dict) -> str:
    if c["fell"] and c["self_collision"]:
        return "FELL+SELF"
    if c["fell"]:
        return "FELL"
    if c["self_collision"]:
        return "SELF"
    return "ok"


def main() -> int:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    models = []
    for arg in sys.argv[2:]:
        name, d = arg.split("=", 1)
        sc = json.load(open(Path(d) / "scorecard.json"))
        models.append((name, sc))
    names = [m[0] for m in models]

    # ---- CSV per model: every field ----
    for name, sc in models:
        keys = []
        for c in sc["cases"]:
            for k in c:
                if k not in keys:
                    keys.append(k)
        with open(out / f"ALL_CASES_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for c in sc["cases"]:
                w.writerow({k: c.get(k) for k in keys})

    L = [f"# All evaluation cases: {' vs '.join(names)}", ""]
    L += ["Motor: the one declared in each model's deploy.yaml (here: organisers' quadratic driving "
          "curve on the leg motors + droop braking 0.25 / 0.50). Simulator: MuJoCo sim2sim, "
          "`scripts/eval_scorecard_dhav1w.py --long-slopes --stress`.", "",
          "**How to read the numbers** (all measured while upright, from 0.5 s on):", "",
          "- **height min / mean / max**: base height above the ground straight below it "
          "(ray cast, the robot's own legs skipped), so slopes and stairs show real clearance. "
          "Nominal standing height 0.440 m.",
          "- **lat drift**: sideways displacement in the robot's starting frame, for cases that "
          "only command forward/backward motion (no sideways, no turn). `-` = not a straight case.",
          "- **heading drift**: how far the heading turned beyond (or short of) the commanded turn.",
          "- **tilt**: largest pitch or roll. **clear.**: smallest leg/body clearance (10 cm = never close).",
          ""]

    # ---- summary ----
    L += ["## Summary", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = {}
    for name, sc in models:
        s, cs = sc["summary"], sc["cases"]
        straight = [abs(c["lat_drift_m"]) for c in cs if isinstance(c.get("lat_drift_m"), float) and math.isfinite(c["lat_drift_m"])]
        hd = [abs(c["heading_drift_deg"]) for c in cs if isinstance(c.get("heading_drift_deg"), float) and math.isfinite(c["heading_drift_deg"])]
        hmin = [c["h_min_m"] for c in cs if isinstance(c.get("h_min_m"), float) and math.isfinite(c["h_min_m"])]
        hmax = [c["h_max_m"] for c in cs if isinstance(c.get("h_max_m"), float) and math.isfinite(c["h_max_m"])]
        rows[name] = {
            "cases": str(s["n_cases"]), "falls": str(s["n_fell"]), "self-collisions": str(s["n_self_collision"]),
            "max clean speed (m/s)": f(s["max_vx_clean"]), "max speed any run (m/s)": f(s["max_vx"]),
            "best 10 m dash (s)": f(s.get("best_dash_time_s")),
            "pushes survived": f"{s.get('pushes_survived')}/{s.get('pushes_total')}",
            "smallest clearance (cm)": f(100 * s["min_clearance_m"], ".1f"),
            "base height range over all cases (m)": f"{f(min(hmin), '.3f')} .. {f(max(hmax), '.3f')}" if hmin else "-",
            "worst sideways drift, straight cases (m)": f(max(straight)) if straight else "-",
            "worst heading drift (deg)": f(max(hd), ".1f") if hd else "-",
        }
    for k in next(iter(rows.values())):
        L.append(f"| {k} | " + " | ".join(rows[n][k] for n in names) + " |")
    L.append("")

    # ---- per group ----
    L += ["## By test group", ""]
    hdr = "| group | cases | " + " | ".join(f"{n}: fell / self | {n}: height min..max (m) | {n}: worst lat drift (m) | {n}: worst heading drift (deg)" for n in names) + " |"
    L += [hdr, "|---|---|" + "---|---|---|---|" * len(names)]
    groups = []
    for c in models[0][1]["cases"]:
        if c["scenario"] not in groups:
            groups.append(c["scenario"])
    for g in groups:
        line = f"| {g} | {sum(1 for c in models[0][1]['cases'] if c['scenario'] == g)} |"
        for name, sc in models:
            cs = [c for c in sc["cases"] if c["scenario"] == g]
            fl = sum(1 for c in cs if c["fell"]); se = sum(1 for c in cs if c["self_collision"])
            hn = [c.get("h_min_m") for c in cs if isinstance(c.get("h_min_m"), float) and math.isfinite(c["h_min_m"])]
            hx = [c.get("h_max_m") for c in cs if isinstance(c.get("h_max_m"), float) and math.isfinite(c["h_max_m"])]
            ld = [abs(c["lat_drift_m"]) for c in cs if isinstance(c.get("lat_drift_m"), float) and math.isfinite(c["lat_drift_m"])]
            hd = [abs(c["heading_drift_deg"]) for c in cs if isinstance(c.get("heading_drift_deg"), float) and math.isfinite(c["heading_drift_deg"])]
            line += (f" {fl} / {se} | {f(min(hn), '.3f') if hn else '-'}..{f(max(hx), '.3f') if hx else '-'} |"
                     f" {f(max(ld)) if ld else '-'} | {f(max(hd), '.1f') if hd else '-'} |")
        L.append(line)
    L.append("")

    # ---- failures ----
    L += ["## Failed cases", ""]
    for name, sc in models:
        bad = [c for c in sc["cases"] if c["fell"] or c["self_collision"]]
        L.append(f"**{name}: {len(bad)} failed case(s)**")
        L.append("")
        for c in bad:
            why = []
            if c["fell"]:
                why.append(f"fell at {f(c.get('fall_t'), '.1f')} s ({c.get('fall_reason', '')})")
            if c["self_collision"]:
                why.append(f"self-collision from {f(c.get('self_first_t'), '.1f')} s, max {f(c.get('self_force_max_n'), '.0f')} N: {c.get('self_pairs', '')}")
            L.append(f"- {c['scenario']} / {c['case']}: " + "; ".join(why))
        L.append("")

    # ---- every case, side by side ----
    L += ["## Every case", ""]
    head = "| # | group | case | cmd vx / vy / wz |"
    sep = "|---|---|---|---|"
    for n in names:
        head += f" {n} result | {n} vx / vy (m/s), wz (rad/s) | {n} height min / mean / max (m) | {n} lat drift (m) | {n} heading drift (deg) | {n} tilt (deg) | {n} clear. (cm) |"
        sep += "---|---|---|---|---|---|---|"
    L += [head, sep]
    for i, c0 in enumerate(models[0][1]["cases"]):
        line = (f"| {i + 1} | {c0['scenario']} | {c0['case']} | "
                f"{f(c0['cmd_vx'], '.2g')} / {f(c0['cmd_vy'], '.2g')} / {f(c0['cmd_wz'], '.2g')} |")
        for name, sc in models:
            c = sc["cases"][i]
            assert c["case"] == c0["case"], (c["case"], c0["case"])
            line += (f" {result(c)} | {f(c.get('vx_mean'))} / {f(c.get('vy_mean'))}, {f(c.get('wz_mean'))} | "
                     f"{f(c.get('h_min_m'), '.3f')} / {f(c.get('h_mean_m'), '.3f')} / {f(c.get('h_max_m'), '.3f')} | "
                     f"{f(c.get('lat_drift_m'))} | {f(c.get('heading_drift_deg'), '.1f')} | "
                     f"{f(max(c.get('max_pitch_deg') or 0, c.get('max_roll_deg') or 0), '.0f')} | "
                     f"{f(100 * c['min_clearance_m'] if isinstance(c.get('min_clearance_m'), float) else None, '.1f')} |")
        L.append(line)
    (out / "ALL_CASES.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out / 'ALL_CASES.md'} and " + ", ".join(f"ALL_CASES_{n}.csv" for n in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
