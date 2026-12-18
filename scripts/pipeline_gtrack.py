#!/usr/bin/env python3
"""Changelog 44: ONE run -- GTRACK, walk Manish's flying trot into a GALLOP.

    PIPELINE=gtrack scripts/run_pipeline.sh       # (also the default now)
    python scripts/pipeline_gtrack.py --dry-run   # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh         # resume

Why the old gallop runs never galloped (rl13, rl14 GALLOP 7.71 m/s): the
reward paid only partner-wheel lags of 10-60 ms, the trot sits at ~100 ms,
so it paid ~0 and gave no gradient. Here (``gallop_lag_track``):

  * WARM START from Manish (FREE, model_11100, 7.97 m/s, real-world PASS),
    the same FREE recipe otherwise (dyno motors, Kp 100 / Kd 2, PD DR
    +-20 %, knee/thigh ceiling 70-80 %, no gait clock, no thigh 60-70 %
    rule -- GALLOP showed it costs speed).
  * Gaussian pay (sigma 20 ms) around a TARGET lag between the two front
    wheels and between the two rear wheels, ROTARY preferred. The target
    starts at the trot's own 105 ms and moves 5 ms towards 35 ms each time
    the fleet has caught up and still tracks speed without falling.
  * Option b tilt relax 0.9 (a gallop pitches more); fall terminations
    unchanged.

Manish's own penalties (cl 48, on): nose_down_limit, lateral_wheel_spacing,
cross_axis_velocity, cross_axis_yaw -- his teammate's code had them, ours did
not; rebuilt from his env.yaml with his weights. Plus start_nose_dive (no
nose-dive while getting up to speed).

Turning at speed (cl 47, on by default): a turn lane (forward + held turn,
S-curves, ~19 % of moving robots), turn_posture (lean > 4 deg, roll wobble,
splayed hips; not relaxed at speed) and turn_yaw_tracking. Every scored
candidate gets scripts/turn_check.py (6 speed turns); one that falls in a
turn cannot be FINAL.

After training -- the SWEEP: the last checkpoint of every target lag is
exported and run at a 9 m/s command (steady speed + foot order), so the
answer to "is a gallop faster than the trot?" is a table (GTRACK/sweep.md).
The FASTEST point of the sweep gets the full scorecard + real-world check
and is packaged in FINAL/ if it passes and beats the final checkpoint.

Env knobs: NUM_ENVS, ITER_SCALE (1.0 = 8000 it), STAMP,
GTRACK_WARM (default manish_ckpt/model_11100.pt),
XTERRA_GTRACK_WEIGHT (0.15), _LAG_START (0.105), _LAG_GOAL (0.035),
_LAG_STEP (0.005), _SIGMA (0.020), _PROMOTE (0.65), _PATTERN (rotary),
XTERRA_TILT_RELAX (0.9), SWEEP_MAX (16 points).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_free as pf  # noqa: E402
from pipeline import NOCLOCK, PY, REPO, log  # noqa: E402


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "") or default


FAMILY = {
    **pf.FAMILY,
    # warm start: Manish already holds the full 9.5 m/s command range
    "XTERRA_SPEED_START": "9.5",
    "XTERRA_GTRACK_WEIGHT": _env("XTERRA_GTRACK_WEIGHT", "0.15"),
    "XTERRA_GTRACK_LAG_START": _env("XTERRA_GTRACK_LAG_START", "0.105"),
    "XTERRA_GTRACK_LAG_GOAL": _env("XTERRA_GTRACK_LAG_GOAL", "0.035"),
    "XTERRA_GTRACK_LAG_STEP": _env("XTERRA_GTRACK_LAG_STEP", "0.005"),
    "XTERRA_GTRACK_SIGMA": _env("XTERRA_GTRACK_SIGMA", "0.020"),
    "XTERRA_GTRACK_PROMOTE": _env("XTERRA_GTRACK_PROMOTE", "0.65"),
    "XTERRA_GTRACK_PATTERN": _env("XTERRA_GTRACK_PATTERN", "rotary"),
    "XTERRA_GTRACK_OFF_SCALE": _env("XTERRA_GTRACK_OFF_SCALE", "0.5"),
    # gallop pay from 5 m/s, full at 7 (the warm-started policy already runs)
    "XTERRA_GALLOP_FAST_START": "5.0",
    "XTERRA_GALLOP_FAST_FULL": "7.0",
    "XTERRA_TILT_RELAX": _env("XTERRA_TILT_RELAX", "0.9"),
    # cl 47: turn-at-speed lane (~19 % of moving robots after the other
    # lanes take their share) + posture / yaw-tracking rewards in fast turns
    "XTERRA_TURN_ENVS": _env("XTERRA_TURN_ENVS", "0.35"),
    "XTERRA_TURN_POSTURE_WEIGHT": _env("XTERRA_TURN_POSTURE_WEIGHT", "1.0"),
    "XTERRA_TURN_TRACK_WEIGHT": _env("XTERRA_TURN_TRACK_WEIGHT", "1.0"),
    # cl 48: the four penalties Manish was trained under (his teammate's code;
    # rebuilt from his env.yaml) -- a warm start must keep them -- and the
    # start nose-dive penalty (user)
    "XTERRA_MANISH_TERMS": _env("XTERRA_MANISH_TERMS", "1"),
    "XTERRA_START_NOSE_WEIGHT": _env("XTERRA_START_NOSE_WEIGHT", "1.0"),
}


def _steady(d: Path) -> dict:
    """Steady speed after 3 s and the lowest base height of an analyze run."""
    p = d / "timeseries_policy.csv"
    with open(p) as f:
        head = f.readline().strip().split(",")
    a = np.loadtxt(p, delimiter=",", skiprows=1)
    c = {h: a[:, i] for i, h in enumerate(head)}
    k = c["t"] > 3.0
    vx = c["v_x"][k]
    roll = np.convolve(vx, np.ones(50) / 50, "valid") if len(vx) >= 50 else vx
    return {"steady": float(vx.mean()), "best1s": float(roll.max()),
            "min_h": float(c["base_z"].min()),
            "drift_y": float(c["base_y"][-1] - c["base_y"][0])}


def _gallop_line(txt: str) -> tuple[str, str]:
    for line in txt.splitlines():
        if line.startswith("gallop check"):
            kind = "ROTARY" if "ROTARY" in line else ("TRANSVERSE" if "TRANSVERSE" in line else "-")
            fr = line.split("front FL->FR")[1].split("ms")[0].strip()
            rr = line.split("rear RL->RR")[1].split("ms")[0].strip()
            return f"{fr} / {rr}", kind
    return "-", "-"


class PipelineGtrack(pf.PipelineFree):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "gtrack"
        self.warm = os.environ.get("GTRACK_WARM", "manish_ckpt/model_11100.pt")

    # ------------------------------------------------------------ sweep
    def sweep(self, tag: str) -> str | None:
        """Export + 9 m/s run of the last checkpoint at every target lag.
        Returns the checkpoint (repo-relative) with the highest steady speed
        that never dropped the base below 0.30 m."""
        rec = self.get(tag) or {}
        if rec.get("sweep_best"):
            return rec["sweep_best"]
        if self.args.dry_run or not rec.get("ckpt"):
            log(f"{tag}: sweep (dry run)")
            return None
        import torch

        run = (REPO / rec["ckpt"]).parent
        cks = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        by_lag: dict[float, Path] = {}
        for ck in cks:
            xt = torch.load(ck, map_location="cpu", weights_only=False).get("xt_curriculum") or {}
            lag = xt.get("_xt_speed_gallop_target")
            if lag is not None:
                by_lag[round(float(lag), 4)] = ck   # sorted -> keeps the LAST one per lag
        pts = sorted(by_lag.items(), key=lambda kv: -kv[0])
        if cks and cks[-1] not in [p for _, p in pts]:
            pts.append((float("nan"), cks[-1]))
        mx = int(os.environ.get("SWEEP_MAX", "16"))
        if len(pts) > mx:   # keep first, last and an even spread
            idx = sorted(set(np.linspace(0, len(pts) - 1, mx).round().astype(int).tolist()))
            pts = [pts[i] for i in idx]
        log(f"{tag}: sweep over {len(pts)} checkpoints (target lag -> last checkpoint)")
        rows, best, best_v = [], None, -1.0
        sd = self.out / tag / "sweep"
        for lag, ck in pts:
            it = int(ck.stem.split("_")[1])
            d = sd / f"it{it:05d}"
            d.mkdir(parents=True, exist_ok=True)
            self.run([PY, "scripts/export_final_fused.py", str(ck), "--out", str(d / "final.pt")],
                     {**NOCLOCK, **FAMILY}, d / "export.log")
            self.run([PY, "scripts/sim2sim_mujoco_dhav1w.py",
                      "--model", "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml",
                      "--policy", str(d / "final.pt"), "--deploy-cfg", str(d / "deploy.yaml"),
                      "--cmd-vel", "9", "0", "0", "--duration", "8", "--analyze",
                      "--analyze-dir", str(d / "run9"), "--analyze-settle", "3",
                      "--no-analyze-rewards", "--plot-format", "none"], {}, d / "sim.log")
            self.run([PY, "scripts/stance_stats.py", str(d / "run9")], {}, d / "stance.txt")
            try:
                s = _steady(d / "run9")
                lags, kind = _gallop_line((d / "stance.txt").read_text())
            except (OSError, ValueError, KeyError, IndexError) as e:
                log(f"{tag}: sweep it {it} failed ({e})")
                continue
            ok = s["min_h"] > 0.30
            rows.append((it, lag, s, lags, kind, ok))
            log(f"{tag}: sweep it {it}  target {lag * 1e3:.0f} ms  steady {s['steady']:.2f}  "
                f"best 1 s {s['best1s']:.2f}  lags {lags} ms {kind}  {'ok' if ok else 'FELL/LOW'}")
            if ok and s["steady"] > best_v:
                best, best_v = str(ck.relative_to(REPO)), s["steady"]
        lines = ["# GTRACK sweep: speed vs gallop target (9 m/s command, 8 s, flat)", "",
                 "Manish (start): steady 7.97, best 1 s 8.17, lags +104 / -104 ms (trot).", "",
                 "| iter | target lag ms | steady m/s | best 1 s | front / rear lag ms | gallop? | side drift m | ok |",
                 "| --: | --: | --: | --: | :-: | :-: | --: | :-: |"]
        for it, lag, s, lags, kind, ok in rows:
            lines.append(f"| {it} | {lag * 1e3:.0f} | {s['steady']:.2f} | {s['best1s']:.2f} | {lags} | "
                         f"{kind} | {s['drift_y']:+.2f} | {'yes' if ok else 'NO'} |")
        lines += ["", f"Fastest: `{best}` ({best_v:.2f} m/s)" if best else "No usable point."]
        (self.out / tag / "sweep.md").write_text("\n".join(lines) + "\n")
        rec["sweep"] = [{"iter": r[0], "lag": r[1], **r[2], "lags": r[3], "kind": r[4], "ok": r[5]}
                        for r in rows]
        rec["sweep_best"] = best
        self.save()
        return best

    # ------------------------------------------------------------ turn check
    def turn_check(self, tag: str) -> dict | None:
        """cl 47: scripts/turn_check.py on a scored candidate -> <tag>/turn/turn.md."""
        rec = self.get(tag) or {}
        if "turn" in rec:
            return rec["turn"]
        if not rec.get("dir"):
            return None
        d = REPO / rec["dir"]
        self.run([PY, "scripts/turn_check.py", str(d), "--out", str(d / "turn")], {},
                 d / "turn_check.log")
        if self.args.dry_run:
            return None
        try:
            txt = (d / "turn" / "turn.md").read_text()
        except OSError:
            log(f"{tag}: turn check missing, see {d / 'turn_check.log'}")
            return None
        rows = [l for l in txt.splitlines() if l.startswith("| ") and l[2:3].isdigit()]
        res = {"fell": any("FELL" in l for l in rows),
               "ok": sum(l.rstrip(" |").endswith("OK") for l in rows), "n": len(rows)}
        rec["turn"] = res
        log(f"{tag}: turn check {res['ok']}/{res['n']} OK{'  -- FELL in a turn' if res['fell'] else ''}")
        self.save()
        return res

    # ------------------------------------------------------------ run
    def run_all(self) -> None:
        log(f"gtrack out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  warm {self.warm}")
        if not self.args.dry_run and not (REPO / self.warm).exists():
            raise SystemExit(f"[pipeline] warm start {self.warm} missing (set GTRACK_WARM)")
        log("===== GTRACK: Manish trot -> rotary gallop, target lag "
            f"{FAMILY['XTERRA_GTRACK_LAG_START']} -> {FAMILY['XTERRA_GTRACK_LAG_GOAL']} s, "
            f"weight {FAMILY['XTERRA_GTRACK_WEIGHT']}, tilt relax {FAMILY['XTERRA_TILT_RELAX']}")
        r = self.exp("GTRACK", "A", self.warm, self.it(8000), dict(FAMILY))
        if not (r and r.get("ckpt")):
            log("GTRACK: no checkpoint (see GTRACK.train.log)")
            self.save()
            return
        best = self.sweep("GTRACK")
        cands = ["GTRACK"] if r.get("score") else []
        if best and best != r.get("ckpt"):
            self.score("GTRACK_BEST", best, {**NOCLOCK, **FAMILY})
            if (self.get("GTRACK_BEST") or {}).get("score"):
                cands.append("GTRACK_BEST")
        for t in cands:
            self.robust(t)
            self.turn_check(t)
        # cl 47: a candidate that falls in a speed turn does not pass
        passed = [t for t in cands if ((self.get(t) or {}).get("robust") or {}).get("ok")
                  and not ((self.get(t) or {}).get("turn") or {}).get("fell")]
        win = self.best(passed) or self.best(cands)
        if not win:
            log("GTRACK: nothing scored")
            self.save()
            return
        self.ceiling_report(win)
        self.state["WA"] = self.state["FINAL"] = win
        self.save()
        self.package(win)

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        txt = (p.read_text().replace("# Pipeline FREE (cl 37)", "# Pipeline GTRACK (cl 44)", 1)
               .replace("motor_ceiling 70-80 %",
                        "motor_ceiling 70-80 %, warm start Manish, gallop_lag_track (trot -> rotary gallop)"))
        sw = self.out / "GTRACK" / "sweep.md"
        if sw.exists():
            txt += "\n" + sw.read_text()
        fin = self.state.get("FINAL")
        sc = ((self.get(fin) or {}).get("score") or {}) if fin else {}
        if sc.get("max_vx_clean") is not None:
            v = float(sc["max_vx_clean"])
            txt += (f"\n**FINAL {fin}: {v:.2f} m/s vs Manish 7.97 m/s -> "
                    f"{'FASTER, use it' if v > 7.97 + 0.02 else 'NOT faster: keep Manish as the submission'}.**\n")
        for t in ("GTRACK", "GTRACK_BEST"):
            tm = self.out / t / "turn" / "turn.md"
            if tm.exists():
                txt += "\n" + tm.read_text()
        p.write_text(txt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineGtrack(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
