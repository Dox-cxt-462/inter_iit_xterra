#!/usr/bin/env python3
"""Changelog 49: SPEED -- a short top-speed fine-tune of the fastest model.

    PIPELINE=speed NUM_ENVS=4096 FOREGROUND=1 scripts/run_pipeline.sh
    python scripts/pipeline_speed.py --dry-run    # print the plan, run nothing
    STAMP=<stamp> PIPELINE=speed scripts/run_pipeline.sh   # resume

What GTRACK (cl 44) taught us:
  * the gallop target stalled at 75 ms from iteration ~450 on; the robot kept
    Manish's flying trot (landing gaps ~100 ms) and only stepped faster
    (4.6 -> 5.0 Hz);
  * flat 9 m/s speed PEAKED near iteration 3000 (8.17 m/s, Manish 8.03) and
    then fell (4600: 7.37, 5000: 7.75): training reward kept rising because
    the robot fell and hit itself less, by pushing its legs less hard (sweep
    4.5 -> 4.0 m/s, thigh on its limit 20 % -> 0 % of stance). Nothing in
    training watches flat top speed on its own.

So this run:
  1. WARM START from GTRACK model_3000 (``speed_ckpt/model_3000.pt``), 2000 it.
  2. More sprinting, less of the rest: at-cap lane 30 -> 45 % of moving
     robots, turn lane 35 -> 10 %, gallop reward OFF, speed_bonus weight
     0.45 -> 0.65 (the progressive top-speed pay), so falling less is no longer
     worth more than running fast.
  2b. Lower body at speed (the fastest model rides lowest): stance floor
     0.4455 -> 0.41 m and base_height's speed target 0.41 m; the wheel stays
     under the hip (stance_axle_placement full strength); start_nose_dive
     2.5x stronger and charging from 2 deg (was 2.9) so it does not nose-dive
     while accelerating.
  3. Every safety term is unchanged: fall limits (60 deg hard, 40-60 soft),
     fall penalty up to x5 at speed, Manish's four penalties, start nose-dive,
     tilt relax 0.9 as GTRACK, PD gains randomised +-20 %.
  4. The ``[speed-probe]`` line (new, every 50 it) shows the flat top speed
     training sees; Curriculum/speed_probe/* in TensorBoard.
  5. After training, scripts/ckpt_speed_scan.py tests EVERY saved checkpoint
     (each 100 it) at 9 m/s and runs the real-world check on the 3 fastest.
     The fastest that PASSES gets the full scorecard + turn check -> FINAL/,
     and the summary says whether it beats model_3000 (8.17 m/s, same test).

Env knobs: NUM_ENVS, ITER_SCALE (1.0 = 2000 it), STAMP,
SPEED_WARM (default speed_ckpt/model_3000.pt), XTERRA_ATCAP_ENVS (0.45),
XTERRA_TURN_ENVS (0.10), XTERRA_SPEED_BONUS_WEIGHT (0.65),
XTERRA_STANCE_TARGET (0.41), XTERRA_CROUCH_DH (0.0305),
XTERRA_START_NOSE_WEIGHT (2.5), XTERRA_START_NOSE_ALLOW (0.035),
XTERRA_START_NOSE_SECS (3.5),
SCAN_ROBUST_TOP (3), SCAN_JOBS (half the cores, max 10).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_gtrack as pg  # noqa: E402
from pipeline import NOCLOCK, PY, REPO, log  # noqa: E402

BASELINE = 8.17   # model_3000, steady speed at a 9 m/s command (ckpt_speed_scan test)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "") or default


FAMILY = {
    **pg.FAMILY,
    "XTERRA_GTRACK_WEIGHT": "0",                       # gallop reward off
    "XTERRA_ATCAP_ENVS": _env("XTERRA_ATCAP_ENVS", "0.45"),
    "XTERRA_TURN_ENVS": _env("XTERRA_TURN_ENVS", "0.10"),
    "XTERRA_SPEED_BONUS_WEIGHT": _env("XTERRA_SPEED_BONUS_WEIGHT", "0.65"),
    # Body height at speed: the fastest model rides lowest (evaluator, 9 m/s:
    # model_3000 0.428 m / 8.17 m/s ... model_4600 0.464 m / 7.37 m/s). The
    # stance floor drops 0.4455 -> 0.41 m and base_height's speed target to
    # 0.41 m too (crouch 0.0305 from nominal 0.4405), training heights.
    # stance_axle_placement stays at full strength (wheel under the hip).
    "XTERRA_STANCE_TARGET": _env("XTERRA_STANCE_TARGET", "0.41"),
    "XTERRA_CROUCH_DH": _env("XTERRA_CROUCH_DH", "0.0305"),
    # No nose-dive while accelerating: model_3000 still pitched 5.3 deg
    # nose-down at 2 s (6.4 m/s) with weight 1.0 / allowance 2.9 deg.
    "XTERRA_START_NOSE_WEIGHT": _env("XTERRA_START_NOSE_WEIGHT", "2.5"),
    "XTERRA_START_NOSE_ALLOW": _env("XTERRA_START_NOSE_ALLOW", "0.035"),
    # cl 50: ...but only during the start (first 3.5 s after the target
    # changes). Without this the speed gates left it 35-55 % on during steady
    # sprints (training tops out at ~77 % of the at-cap target) and the 2 deg
    # allowance charged the normal running pitch: SPEED run 1 went flat
    # (probe v 7.00 -> 6.85-6.98, dash falls 2.2 -> 5.4 %, it 50-250).
    "XTERRA_START_NOSE_SECS": _env("XTERRA_START_NOSE_SECS", "3.5"),
}


def _scan_robust(d) -> dict:
    """The real-world check ckpt_speed_scan ran in ``d/robust/<case>``, in
    the pipeline's own record format."""
    cases = {}
    for sub in sorted((d / "robust").glob("*/scorecard/scorecard.json")):
        try:
            s = json.loads(sub.read_text())["summary"]
            cases[sub.parent.parent.name] = {"fell": s.get("n_fell"),
                                             "self_collision": s.get("n_self_collision"),
                                             "vx": s.get("max_vx_clean")}
        except (OSError, KeyError, json.JSONDecodeError):
            cases[sub.parent.parent.name] = {"fell": None, "self_collision": None, "vx": None}
    ok = len(cases) == 4 and all(v["fell"] == 0 and v["self_collision"] == 0 for v in cases.values())
    return {"ok": ok, "cases": cases, "from_scan": str(d)}


class PipelineSpeed(pg.PipelineGtrack):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "speed"
        self.warm = os.environ.get("SPEED_WARM", "speed_ckpt/model_3000.pt")

    def scan(self, tag: str) -> dict | None:
        """ckpt_speed_scan over every saved checkpoint of the run. Returns the
        fastest checkpoint that passed the real-world check (compared with
        BASELINE, model_3000 under the same test)."""
        rec = self.get(tag) or {}
        if "scan_best" in rec:
            return rec["scan_best"]
        if self.args.dry_run or not rec.get("ckpt"):
            log(f"{tag}: checkpoint scan (dry run)")
            return None
        run = (REPO / rec["ckpt"]).parent
        out = self.out / tag / "scan"
        top = _env("SCAN_ROBUST_TOP", "3")
        cmd = [PY, "scripts/ckpt_speed_scan.py", str(run), "--every", "100", "--robust-top", top,
               "--log", str(self.out / f"{tag}.train.log"), "--out", str(out)]
        if os.environ.get("SCAN_JOBS"):
            cmd += ["--jobs", os.environ["SCAN_JOBS"]]
        self.run(cmd, {}, self.out / tag / "scan.log")
        import csv

        best = None
        try:
            with open(out / "speed_scan.csv") as f:
                rows = list(csv.DictReader(f))
        except OSError:
            log(f"{tag}: scan missing, see {self.out / tag / 'scan.log'}")
            rows = []
        ok = [r for r in rows if r.get("robust_ok") == "True" and r.get("steady")]
        if ok:
            b = max(ok, key=lambda r: float(r["steady"]))
            best = {"iter": int(b["iter"]), "ckpt": b["ckpt"], "steady": float(b["steady"]),
                    "best1s": float(b["best1s"]), "dir": b["dir"]}
            log(f"{tag}: fastest that passed the real-world check: it {best['iter']}  "
                f"steady {best['steady']:.2f} (model_3000: {BASELINE})")
        else:
            log(f"{tag}: no scanned checkpoint passed the real-world check")
        rec["scan_best"] = best
        self.save()
        return best

    def run_all(self) -> None:
        log(f"speed out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  warm {self.warm}")
        if not self.args.dry_run and not (REPO / self.warm).exists():
            raise SystemExit(f"[pipeline] warm start {self.warm} missing (set SPEED_WARM)")
        log(f"===== SPEED: at-cap {FAMILY['XTERRA_ATCAP_ENVS']}, turn {FAMILY['XTERRA_TURN_ENVS']}, "
            f"speed_bonus {FAMILY['XTERRA_SPEED_BONUS_WEIGHT']}, gallop off, safety unchanged")
        r = self.exp("SPEED", "A", self.warm, self.it(2000), dict(FAMILY), scored=False)
        if not (r and r.get("ckpt")):
            log("SPEED: no checkpoint (see SPEED.train.log)")
            self.save()
            return
        best = self.scan("SPEED")
        if not best:
            self.save()
            return
        # full scorecard + turn check on the winner; the scan already ran the
        # real-world check on it
        tag = "SPEED_BEST"
        ck = str((REPO / best["ckpt"]).resolve().relative_to(REPO))
        self.score(tag, ck, {**NOCLOCK, **FAMILY})
        rec = self.get(tag) or {}
        if rec.get("score") and "robust" not in rec:
            rec["robust"] = _scan_robust(REPO / best["dir"])
            log(f"{tag}: real-world check (from the scan) "
                f"{'PASS' if rec['robust']['ok'] else 'FAIL'}")
            self.save()
        self.turn_check(tag)
        if ((self.get(tag) or {}).get("turn") or {}).get("fell"):
            log(f"{tag}: fell in a speed turn -- not packaged")
            self.save()
            return
        self.ceiling_report(tag)
        self.state["WA"] = self.state["FINAL"] = tag
        self.save()
        self.package(tag)

    def write_summary(self) -> None:
        pg.pf.PipelineFree.write_summary(self)
        p = self.out / "summary.md"
        txt = p.read_text().replace("# Pipeline FREE (cl 37)", "# Pipeline SPEED (cl 49)", 1)
        sc = self.out / "SPEED" / "scan" / "speed_scan.md"
        if sc.exists():
            txt += "\n" + sc.read_text()
        best = (self.get("SPEED") or {}).get("scan_best")
        if best:
            v = best["steady"]
            txt += (f"\n**Fastest passing checkpoint: it {best['iter']}, {v:.2f} m/s at a 9 m/s command "
                    f"vs model_3000 {BASELINE:.2f} -> "
                    f"{'FASTER, use FINAL/' if v > BASELINE + 0.03 else 'NOT faster: keep model_3000'}.**\n")
        tm = self.out / "SPEED_BEST" / "turn" / "turn.md"
        if tm.exists():
            txt += "\n" + tm.read_text()
        p.write_text(txt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineSpeed(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
