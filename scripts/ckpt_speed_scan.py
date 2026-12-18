#!/usr/bin/env python3
"""Changelog 49: which checkpoint of a run is the FASTEST? One table.

    python scripts/ckpt_speed_scan.py <run dir with model_*.pt> [options]
    python scripts/ckpt_speed_scan.py <run dir>/model_3000.pt [options]   # just one

    # every 100 iterations from 2500 to 3500, 8 parallel sims, then the
    # real-world check on the 2 fastest:
    python scripts/ckpt_speed_scan.py basicmodel/params --from 2500 --to 3500 --jobs 8 --robust-top 2

For every checkpoint (``--every`` apart, inside ``--from``..``--to``) it
exports the policy, runs the CPU MuJoCo evaluator on flat ground at a
``--cmd`` m/s straight command (default 9) for ``--duration`` s and reads the
gait with stance_stats. It writes ``<out>/speed_scan.md`` (+ .csv), one row per
checkpoint:

  steady / best 1 s   mean forward speed after 3 s / best 1 s window [m/s]
  min h               lowest base height (< 0.30 = fell or collapsed)
  stride, flight      step rate [Hz], share of time with no wheel loaded
  lag F / R           front FL->FR and rear RL->RR landing gap [ms]
                      (trot ~100, gallop 10-60)
  sweep F / R         leg-sweep part of the wheel speed, front / rear [m/s]
                      (v = rim + calfspin + sweep; the wheel part is maxed,
                      sweep is where speed comes from)
  thigh / calf lim    share of stance time the thigh / calf motor is on its
                      torque-speed limit (all four legs averaged)
  hip dq              hip wobble [rad/s]

and, if a training log is found (``--log``, default ``<run>/*.train.log``),
what training saw around that iteration (+-50 it): the ``[speed-probe]`` line
nearest to it (flat dash speed, p90 leg, dash falls; logs from cl 49 on) and
the averaged ``ceiling_thigh``, ``fall_frac``, ``self_collision``, mean reward.

``--robust-top K`` then runs the real-world check (gains x0.8 / x1.2, Kd x0.5,
motors x0.85; dash + push scenarios) on the K fastest that did not fall, and
adds a PASS / FAIL column. A checkpoint must PASS before it is submitted.

Exports are cached: a re-run only simulates new checkpoints.
CPU only; ``--jobs`` sims run at once (default: half the cores, max 10).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
SCENE = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
ROBUST = [
    ("gains_x0.8", {"stiffness": 0.8, "damping": 0.8}),
    ("gains_x1.2", {"stiffness": 1.2, "damping": 1.2}),
    ("kd_x0.5", {"damping": 0.5}),
    ("motors_x0.85", {"effort_limit": 0.85, "saturation_effort": 0.85}),
]
LOG_KEYS = ("ceiling_thigh", "ceiling_calf", "speed_levels/fall_frac", "self_collision", "mean reward")


def _iter_of(p: Path) -> int:
    return int(p.stem.split("_")[1])


def _sh(cmd: list[str], log: Path) -> int:
    with open(log, "w") as f:
        return subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode


# ----------------------------------------------------------------- sim side
def _steady(d: Path) -> dict:
    p = d / "timeseries_policy.csv"
    with open(p) as f:
        head = f.readline().strip().split(",")
    a = np.loadtxt(p, delimiter=",", skiprows=1)
    c = {h: a[:, i] for i, h in enumerate(head)}
    k = c["t"] > 3.0
    vx = c["v_x"][k]
    dt = float(np.median(np.diff(c["t"])))
    n = max(1, int(round(1.0 / dt)))
    roll = np.convolve(vx, np.ones(n) / n, "valid") if len(vx) >= n else vx
    return {"steady": float(vx.mean()), "best1s": float(roll.max()), "min_h": float(c["base_z"].min()),
            "pitch": float(np.degrees(c["pitch"][k]).mean()) if "pitch" in c else float("nan")}


def _stance(txt: str) -> dict:
    out: dict = {}
    legs = {}
    for line in txt.splitlines():
        m = re.match(r"^(FL|FR|RL|RR)\s+([\d.]+)\s+(\d+)\s+\d+\s*/\s*\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            legs[m.group(1)] = {"sweep": float(m.group(6)), "sum": float(m.group(7))}
        m = re.match(r"^\s+(FL|FR|RL|RR):\s+hip.*thigh\s+\d+ %\s*\|\s*(\d+) %\s+calf\s+\d+ %\s*\|\s*(\d+) %", line)
        if m:
            legs.setdefault(m.group(1), {}).update(thigh_lim=float(m.group(2)), calf_lim=float(m.group(3)))
        if line.startswith("flight"):
            m = re.search(r"(\d+) % of the time", line)
            out["flight"] = float(m.group(1)) if m else float("nan")
        if line.startswith("foot order"):
            m = re.search(r"stride ([\d.]+) Hz", line)
            out["stride"] = float(m.group(1)) if m else float("nan")
        if line.startswith("gallop check"):
            f = re.search(r"front FL->FR\s+([+-]?\d+) ms", line)
            r = re.search(r"rear RL->RR\s+([+-]?\d+) ms", line)
            out["lag_f"] = float(f.group(1)) if f else float("nan")
            out["lag_r"] = float(r.group(1)) if r else float("nan")
        if line.startswith("wobble"):
            m = re.search(r"hip \|dq\| mean ([\d.]+)", line)
            out["hip_dq"] = float(m.group(1)) if m else float("nan")
    avg = lambda ks, f: float(np.mean([legs[k][f] for k in ks if f in legs.get(k, {})] or [np.nan]))  # noqa: E731
    out["sweep_f"], out["sweep_r"] = avg(("FL", "FR"), "sweep"), avg(("RL", "RR"), "sweep")
    out["thigh_lim"] = avg(("FL", "FR", "RL", "RR"), "thigh_lim")
    out["calf_lim"] = avg(("FL", "FR", "RL", "RR"), "calf_lim")
    return out


def scan_one(ck: Path, out: Path, cmd: float, duration: float) -> dict:
    it = _iter_of(ck)
    d = out / f"it{it:05d}"
    d.mkdir(parents=True, exist_ok=True)
    res = d / "result.json"
    key = {"ckpt": str(ck.resolve()), "mtime": ck.stat().st_mtime, "cmd": cmd, "duration": duration}
    if res.exists():
        r = json.loads(res.read_text())
        if r.get("key") == key:
            return r
    r: dict = {"iter": it, "ckpt": str(ck), "key": key, "dir": str(d)}
    if not (d / "final.pt").exists() or (d / "final.pt").stat().st_mtime < ck.stat().st_mtime:
        if _sh([PY, "scripts/export_final_fused.py", str(ck), "--out", str(d / "final.pt")], d / "export.log"):
            r["error"] = f"export failed, see {d / 'export.log'}"
            return r
    run = d / f"run{cmd:g}"
    _sh([PY, "scripts/sim2sim_mujoco_dhav1w.py", "--model", SCENE, "--policy", str(d / "final.pt"),
         "--deploy-cfg", str(d / "deploy.yaml"), "--cmd-vel", f"{cmd:g}", "0", "0",
         "--duration", f"{duration:g}", "--analyze", "--analyze-dir", str(run), "--analyze-settle", "3",
         "--no-analyze-rewards", "--plot-format", "none"], d / "sim.log")
    _sh([PY, "scripts/stance_stats.py", str(run)], d / "stance.txt")
    try:
        r.update(_steady(run))
        r.update(_stance((d / "stance.txt").read_text()))
    except (OSError, ValueError, KeyError, IndexError) as e:
        r["error"] = f"sim failed ({e}), see {d / 'sim.log'}"
        return r
    res.write_text(json.dumps(r, indent=1))
    return r


# ----------------------------------------------------------------- log side
def parse_log(path: Path, wanted: list[int], half: int = 50) -> dict[int, dict]:
    """Per wanted iteration: the nearest [speed-probe] line and +-half
    iteration averages of LOG_KEYS. Streams the (large) log once."""
    probes: list[tuple[int, dict]] = []
    sums: dict[int, dict[str, list[float]]] = {w: {k: [] for k in LOG_KEYS} for w in wanted}
    lo_hi = [(w, w - half, w + half) for w in wanted]
    it = None
    pat = re.compile(r"^\s*([\w/ .()\-]+?):\s+(-?[\d,]+\.?\d*(?:e-?\d+)?)\s*$")
    probe_re = re.compile(r"\[speed-probe\] it (\d+)\s+flat dash: v ([\d.]+) \+-([\d.]+) / cmd ([\d.]+).*?"
                          r"(?:p90 ([\d.]+).*?)?dash falls ([\d.]+) %")
    with open(path, errors="ignore") as f:
        for line in f:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = re.search(r"Learning iteration (\d+)/", line)
            if m:
                it = int(m.group(1))
                active = [w for w, a, b in lo_hi if a <= it <= b]
                continue
            if "[speed-probe]" in line:
                m = probe_re.search(line)
                if m:
                    probes.append((int(m.group(1)), {"probe_v": float(m.group(2)),
                                                     "probe_p90": float(m.group(5)) if m.group(5) else float("nan"),
                                                     "probe_falls": float(m.group(6))}))
                continue
            if it is None or not active:
                continue
            m = pat.match(line)
            if m and m.group(1).strip() in LOG_KEYS:
                for w in active:
                    sums[w][m.group(1).strip()].append(float(m.group(2).replace(",", "")))
    out: dict[int, dict] = {}
    for w in wanted:
        row = {k: (float(np.mean(v)) if v else float("nan")) for k, v in sums[w].items()}
        if probes:
            # nearest probe line at or before the checkpoint (it reports the
            # 50 iterations BEFORE it), else the nearest after
            before = [p for p in probes if p[0] <= w + 5]
            row.update((max(before, key=lambda p: p[0]) if before else min(probes, key=lambda p: abs(p[0] - w)))[1])
        out[w] = row
    return out


# ----------------------------------------------------------------- real-world check
def robust_one(r: dict, jobs: int) -> dict:
    d = Path(r["dir"])
    base = yaml.safe_load((d / "deploy.yaml").read_text())
    leg = [i for i, n in enumerate(base["joint_names"]) if "wheel" not in n]

    def one(case):
        name, scale = case
        vd = d / "robust" / name
        vd.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load((d / "deploy.yaml").read_text())
        for field, fac in scale.items():
            lst = cfg["actuator"][field] if field == "saturation_effort" else cfg[field]
            for i in leg:
                lst[i] = float(lst[i]) * fac
        (vd / "deploy.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        _sh([PY, "scripts/eval_scorecard_dhav1w.py", str(d / "final.pt"), "--deploy-cfg", str(vd / "deploy.yaml"),
             "--out", str(vd / "scorecard"), "--only", "dash", "push"], vd / "scorecard.log")
        try:
            s = json.loads((vd / "scorecard" / "scorecard.json").read_text())["summary"]
            return name, {"fell": s.get("n_fell"), "self_collision": s.get("n_self_collision"),
                          "vx": s.get("max_vx_clean")}
        except (OSError, KeyError, json.JSONDecodeError):
            return name, {"fell": None, "self_collision": None, "vx": None}

    with ThreadPoolExecutor(max_workers=min(jobs, len(ROBUST))) as ex:
        cases = dict(ex.map(one, ROBUST))
    ok = all(v["fell"] == 0 and v["self_collision"] == 0 for v in cases.values())
    return {"ok": ok, "cases": cases}


# ----------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="directory holding model_*.pt, or one model_<iter>.pt")
    ap.add_argument("--from", dest="lo", type=int, default=0)
    ap.add_argument("--to", dest="hi", type=int, default=10**9)
    ap.add_argument("--every", type=int, default=100, help="iteration spacing (default 100 = every save)")
    ap.add_argument("--cmd", type=float, default=9.0, help="forward command [m/s]")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--log", type=Path, default=None, help="training log (default <run>/*.train.log)")
    ap.add_argument("--robust-top", type=int, default=0, help="real-world check on the K fastest")
    ap.add_argument("--out", type=Path, default=None, help="default <run>/speed_scan")
    a = ap.parse_args()

    run = a.run.resolve()
    if run.is_file():                      # one checkpoint: scan just that one
        if not re.fullmatch(r"model_\d+\.pt", run.name):
            print(f"{run} is not a model_<iter>.pt checkpoint")
            return 1
        cks, run = [run], run.parent
    else:
        cks = sorted((p for p in run.glob("model_*.pt") if a.lo <= _iter_of(p) <= a.hi), key=_iter_of)
        cks = [p for p in cks if _iter_of(p) % a.every == 0] or cks
    if not cks:
        print(f"no model_*.pt in {run} within {a.lo}..{a.hi}")
        return 1
    out = (a.out or run / "speed_scan").resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"scanning {len(cks)} checkpoints ({_iter_of(cks[0])}..{_iter_of(cks[-1])}) at {a.cmd:g} m/s, "
          f"{a.jobs} at a time -> {out}", flush=True)

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(lambda c: scan_one(c, out, a.cmd, a.duration), cks):
            rows.append(r)
            if "error" in r:
                print(f"  it {r['iter']:5d}  {r['error']}", flush=True)
            else:
                print(f"  it {r['iter']:5d}  steady {r['steady']:.2f}  best 1 s {r['best1s']:.2f}  "
                      f"stride {r.get('stride', float('nan')):.2f} Hz  sweep {r['sweep_f']:.2f}/{r['sweep_r']:.2f}  "
                      f"min h {r['min_h']:.3f}", flush=True)

    logp = a.log or next(iter(sorted(run.glob("*.train.log"))), None)
    if logp and Path(logp).exists():
        print(f"reading training log {logp} ...", flush=True)
        info = parse_log(Path(logp), [r["iter"] for r in rows])
        for r in rows:
            r.update(info.get(r["iter"], {}))

    good = [r for r in rows if "error" not in r and r["min_h"] > 0.30]
    ranked = sorted(good, key=lambda r: -r["steady"])
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
    for r in ranked[: max(0, a.robust_top)]:
        print(f"real-world check it {r['iter']} ...", flush=True)
        r["robust"] = robust_one(r, a.jobs)
        print(f"  it {r['iter']}: {'PASS' if r['robust']['ok'] else 'FAIL'}  " + "  ".join(
            f"{k}: fell {v['fell']}" for k, v in r["robust"]["cases"].items()), flush=True)

    f = lambda x, n=2: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"  # noqa: E731
    has_log = any("ceiling_thigh" in r for r in rows)
    has_probe = any("probe_v" in r for r in rows)
    hdr = ["iter", "rank", "steady", "best 1 s", "min h", "stride Hz", "flight %", "lag F / R ms",
           "sweep F / R", "thigh / calf lim %", "hip dq"]
    if has_probe:
        hdr += ["train: dash v", "p90", "dash falls %"]
    if has_log:
        hdr += ["train: thigh lim", "falls", "self-col", "reward"]
    if a.robust_top:
        hdr += ["real-world"]
    lines = [f"# Checkpoint speed scan: {run.name} ({a.cmd:g} m/s straight, flat, {a.duration:g} s, stats after 3 s)", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(" --: " for _ in hdr) + "|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['iter']} | - | " + r["error"] + " |")
            continue
        top = r.get("rank") == 1
        b = (lambda s: f"**{s}**") if top else (lambda s: s)
        cells = [str(r["iter"]), str(r.get("rank", "fell")), b(f(r["steady"])), f(r["best1s"]), f(r["min_h"], 3),
                 f(r.get("stride")), f(r.get("flight"), 0), f"{f(r.get('lag_f'), 0)} / {f(r.get('lag_r'), 0)}",
                 f"{f(r['sweep_f'])} / {f(r['sweep_r'])}", f"{f(r['thigh_lim'], 0)} / {f(r['calf_lim'], 0)}",
                 f(r.get("hip_dq"))]
        if has_probe:
            cells += [f(r.get("probe_v")), f(r.get("probe_p90")), f(r.get("probe_falls"), 1)]
        if has_log:
            cells += [f(r.get("ceiling_thigh"), 3), f(r.get("speed_levels/fall_frac"), 3),
                      f(r.get("self_collision"), 3), f(r.get("mean reward"), 1)]
        if a.robust_top:
            rb = r.get("robust")
            cells += ["-" if rb is None else ("PASS" if rb["ok"] else "FAIL")]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if ranked:
        best = ranked[0]
        lines.append(f"**Fastest: it {best['iter']}** ({best['steady']:.2f} m/s steady, {best['best1s']:.2f} best 1 s): "
                     f"`{best['dir']}/final.pt` + `deploy.yaml`.")
        passed = [r for r in ranked if (r.get("robust") or {}).get("ok")]
        if a.robust_top:
            lines.append(f"Fastest that PASSED the real-world check: "
                         + (f"it {passed[0]['iter']} ({passed[0]['steady']:.2f} m/s)." if passed else "none."))
    lines += ["", "Manish (reference, same test): steady 8.03, best 1 s 8.20, lag 104 / 104 ms, stride 4.6 Hz."]
    txt = "\n".join(lines) + "\n"
    (out / "speed_scan.md").write_text(txt)
    keys = sorted({k for r in rows for k in r if k not in ("key", "robust")})
    with open(out / "speed_scan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys + ["robust_ok"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k) for k in keys},
                        "robust_ok": (r.get("robust") or {}).get("ok")})
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
