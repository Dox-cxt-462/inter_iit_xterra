#!/usr/bin/env python3
"""Changelog 52: GALLOP-60 -- a gallop from scratch, walked in from the trot.

    PIPELINE=gallop60 NUM_ENVS=4096 FOREGROUND=1 scripts/run_pipeline.sh
    python scripts/pipeline_g60.py --dry-run     # print the plan, run nothing
    STAMP=<stamp> PIPELINE=gallop60 scripts/run_pipeline.sh   # resume

Why the earlier gallops failed:
  * rl13 (cl 42): the gallop reward paid wheel chatter, the robot only rolled.
  * rl14 (cl 43/44): reward only for a 10-60 ms pair lag; the trot sits at
    ~100 ms, where it paid ~0: no gradient, it trotted (7.71 m/s).
  * GTRACK (cl 44/49): moving lag target from Manish's trot; the robot just
    stepped faster (a trot's pair lag is half a stride), the target stalled
    at 75 ms and the foot ORDER never changed.

What is different here:
  1. A GAIT CLOCK (cl 26, inside final.pt: the robot interface is unchanged,
     deploy.yaml still lists 60 inputs). The clock fixes the stride rate
     (XTERRA_GAIT_FREQ, 4.5 Hz: Manish 4.6, model_3000 5.0), so "step
     faster" no longer shortens the lag; only changing the foot order does.
  2. gallop_clock_schedule (reward 1.5): where each wheel should be loaded
     in the clock cycle. TRANSVERSE gallop FL 0, FR d, RL 0.5, RR 0.5+d with
     d = target lag x 4.5 Hz. It starts at d = 0.5, which IS a trot (111 ms),
     so learning to run from scratch is not blocked, then slides into a
     gallop as the target walks down to 60 ms (d = 0.27).
  3. gallop_lag_guard (penalty 0.15, heavy): every footfall whose pair lag is
     beyond target + 10 ms (or a bound, < 15 ms) pays ((excess)/20 ms)^2, up to
     4, per footfall. At the 60 ms goal a trot costs ~ -3/s, more than all the
     speed pay. Gated by the COMMAND, so slowing down does not avoid it.
  4. The target moves 5 ms at a time (every 50 it at most) only when the
     fleet already runs (speed cap >= 6 m/s), follows the current target
     (score >= 0.6), tracks speed (rel err <= 0.4) and rarely falls (<= 12 %).
     Log: ``[gallop-60] target 111 ms  score 0.71  cap 6.40 ... -> 106 ms``.
  5. Kp 150 / Kd 2.5, PD gains randomised +-10 % (user).
  6. Yaw and vx at high speed: turn lane 35 %, turn tracking 1.5, turn
     posture 1.0, NEW yaw_smooth (yaw acceleration above 2 rad/s^2 beyond the
     command's own) so turn-ins and S-curves are smooth.
  7. Braking (cl 51, kept on request): the organisers' flipped braking curve
     in training / export / evaluator, and smooth braking (stop commands on
     20 % of sprints, penalty above 4 m/s^2 and for nose-diving). The cl 51
     POSTURE terms are reverted (they made the legs too wide): no knee-gap or
     front-wheel-ahead penalty, hip weight 0.10, normal effort ramp, no
     torque-limit randomisation. Base = the SPEED family (cl 49/50): every
     smoothness / CoT term, start nose-dive, Manish's 4 terms; height 0.4155 m.
  8. Mirror (symmetry) loss OFF: a left-lead gallop mirrors into a right-
     lead one, not into itself, so the mirror loss would fight the clock.

After training (15000 it from scratch, ~10 h on a B200 MIG 3g.90gb at 4096
envs): checkpoint scan every 200 it from 3000 at 9 m/s (flip braking), real-
world check on the 3 fastest. Pick = the fastest checkpoint that passes AND
gallops (front and rear pair lag <= 70 ms); if none gallops, the fastest that
passes, and the summary says so. Then scorecard, turn check, review check;
packaged only if it never falls.

Knobs: every XTERRA_* below can be overridden from the shell. NUM_ENVS,
ITER_SCALE (1.0 = 15000 it), STAMP, G60_WARM (optional warm start, must be a
clock checkpoint), G60_SCAN_FROM (3000), G60_SCAN_EVERY (200), G60_GALLOP_MS
(70), SCAN_ROBUST_TOP, SCAN_JOBS, REVIEW_JOBS.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_speed as ps  # noqa: E402
from pipeline import NOCLOCK, PY, REPO, log  # noqa: E402

BASELINE = ps.BASELINE   # model_3000, 9 m/s command, FLAT braking (falls under flip)
_env = ps._env

# cl 51 braking only (the posture part of cl 51 is reverted)
BRAKE = {
    "XTERRA_LEG_BRAKE": _env("XTERRA_LEG_BRAKE", "flip"),
    "XTERRA_BRAKE_ENVS": _env("XTERRA_BRAKE_ENVS", "0.2"),
    "XTERRA_BRAKE_WEIGHT": _env("XTERRA_BRAKE_WEIGHT", "1.0"),
    "XTERRA_BRAKE_A_MAX": _env("XTERRA_BRAKE_A_MAX", "4.0"),
}

G60 = {
    # --- gallop: gait clock + transverse schedule + heavy lag penalty
    "XTERRA_GAIT_CLOCK": "1",
    "XTERRA_GAIT_FREQ": _env("XTERRA_GAIT_FREQ", "4.5"),
    "XTERRA_GAIT_WEIGHT": "0",          # the old fixed-offset schedule stays off
    "XTERRA_DIAG_GAIT": "0",            # diagonal_gait pays a trot: off
    "XTERRA_PAIR_WEIGHT": "0",
    "XTERRA_GTRACK_WEIGHT": "0",
    "XTERRA_GALLOP_WEIGHT": "0",
    "XTERRA_SYMMETRY": "0",
    "XTERRA_G60_SCHED_WEIGHT": _env("XTERRA_G60_SCHED_WEIGHT", "1.5"),
    "XTERRA_G60_LAG_WEIGHT": _env("XTERRA_G60_LAG_WEIGHT", "0.15"),
    "XTERRA_G60_GOAL": _env("XTERRA_G60_GOAL", "0.060"),
    "XTERRA_G60_STEP": _env("XTERRA_G60_STEP", "0.005"),
    "XTERRA_G60_TOL": _env("XTERRA_G60_TOL", "0.010"),
    "XTERRA_G60_CAP_MIN": _env("XTERRA_G60_CAP_MIN", "6.0"),
    "XTERRA_G60_PROMOTE": _env("XTERRA_G60_PROMOTE", "0.60"),
    "XTERRA_G60_DUTY": _env("XTERRA_G60_DUTY", "0.25"),
    "XTERRA_G60_LEAD": _env("XTERRA_G60_LEAD", "left"),
    "XTERRA_G60_FAST_START": _env("XTERRA_G60_FAST_START", "3.5"),
    "XTERRA_G60_FAST_FULL": _env("XTERRA_G60_FAST_FULL", "5.0"),
    "XTERRA_TILT_RELAX": _env("XTERRA_TILT_RELAX", "0.9"),
    # --- gains (user): Kp 150 / Kd 2.5, +-10 %
    "XTERRA_KP": _env("XTERRA_KP", "150"),
    "XTERRA_KD": _env("XTERRA_KD", "2.5"),
    "XTERRA_PD_DR": _env("XTERRA_PD_DR", "0.1"),
    # --- yaw + vx at high speed, smooth turning
    "XTERRA_TURN_ENVS": _env("XTERRA_TURN_ENVS", "0.35"),
    "XTERRA_TURN_TRACK_WEIGHT": _env("XTERRA_TURN_TRACK_WEIGHT", "1.5"),
    "XTERRA_TURN_POSTURE_WEIGHT": _env("XTERRA_TURN_POSTURE_WEIGHT", "1.0"),
    "XTERRA_YAW_SMOOTH_WEIGHT": _env("XTERRA_YAW_SMOOTH_WEIGHT", "0.5"),
    # --- from scratch: speed curriculum from its floor, default LR / entropy,
    #     terrain from row 0, no donor std scaling
    "XTERRA_SPEED_START": "",
    # --- body height 0.4155 m (user, 2026-11-28; nominal 0.4405 - 0.025)
    "XTERRA_STANCE_TARGET": _env("XTERRA_STANCE_TARGET", "0.4155"),
    "XTERRA_CROUCH_DH": _env("XTERRA_CROUCH_DH", "0.025"),
}
# cl 53: leg action-rate / smoothness weights x (100/Kp)^2, from scratch and
# warm alike, so the same physical leg motion costs what it did at Kp 100
# (model_3000): 1.0 at Kp 100, 0.444 at Kp 150, 1.5625 at Kp 80.
G60["XTERRA_LEG_ACT_PEN_SCALE"] = _env("XTERRA_LEG_ACT_PEN_SCALE",
                                       f"{(100.0 / float(G60['XTERRA_KP'])) ** 2:.4f}")
FAMILY = {**ps.FAMILY, **BRAKE, **G60}

# Changelog 53: SPEED fine-tune from a gallop checkpoint (G60_WARM=<ckpt>).
# G60 run 1 (pipe_20261129_0221_G60) galloped (rear pair 56 ms) but stalled at
# 6.24 m/s (evaluator, it 6000; the same under flat braking, so the braking
# rule is not the limit): leg sweep 3.17 / 2.56 m/s vs model_3000's 4.48 /
# 4.20, thigh on its limit 43 %, knee 0 %, action-rate / smoothness penalties
# 2.5x rl14's. Cause: leg action scale = 40/Kp, so at Kp 150 the squared
# action penalties charge the same leg motion 2.25x what they did at Kp 100.
WARM_SPEED = {
    "XTERRA_SPEED_START": "9.5",                                     # cap at full speed
    "XTERRA_G60_START": _env("XTERRA_G60_START", "0.060"),           # gallop stays at 60 ms
    "XTERRA_STD_SCALE": _env("XTERRA_STD_SCALE", "0.75"),            # less noise (std 0.81)
    "XTERRA_ENTROPY": _env("XTERRA_ENTROPY", "0.002"),
}

# Children (scan export, evaluator) build the same leg motors and actor layout.
for _k in ("XTERRA_LEG_BRAKE", "XTERRA_GAIT_CLOCK", "XTERRA_GAIT_FREQ"):
    os.environ[_k] = FAMILY[_k]
os.environ["XTERRA_EVAL_LEG_BRAKE"] = FAMILY["XTERRA_LEG_BRAKE"]


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


class PipelineG60(ps.PipelineSpeed):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "gallop60"
        self.warm = os.environ.get("G60_WARM", "").strip() or None

    def review(self, tag: str) -> dict | None:
        """scripts/review_check.py on the winner (8 CPU cases); FAIL = a fall."""
        rec = self.get(tag) or {}
        if "review" in rec:
            return rec["review"]
        if self.args.dry_run or not rec.get("dir"):
            log(f"{tag}: review check (dry run)")
            return None
        import json
        d = REPO / rec["dir"]
        cmd = [PY, "scripts/review_check.py", str(d), "--out", str(d / "review")]
        if os.environ.get("REVIEW_JOBS"):
            cmd += ["--jobs", os.environ["REVIEW_JOBS"]]
        self.run(cmd, {}, self.out / tag / "review.log")
        try:
            res = json.loads((d / "review" / "review.json").read_text())
        except (OSError, json.JSONDecodeError):
            log(f"{tag}: review check missing, see {self.out / tag / 'review.log'}")
            return None
        rec["review"] = {"pass": res["pass"], "fell": res["fell"], "flags": res["flags"], "vx9": res.get("vx9")}
        log(f"{tag}: review check {'PASS' if res['pass'] else 'FAIL (fell: ' + ', '.join(res['fell']) + ')'}"
            f", {len(res['flags'])} flag(s)")
        self.save()
        return rec["review"]

    def _scan_dir(self, tag: str, run, out, extra: list[str]) -> list[dict]:
        top = _env("SCAN_ROBUST_TOP", "3")
        cmd = [PY, "scripts/ckpt_speed_scan.py", str(run), "--robust-top", top,
               "--log", str(self.out / f"{tag}.train.log"), "--out", str(out), *extra]
        if os.environ.get("SCAN_JOBS"):
            cmd += ["--jobs", os.environ["SCAN_JOBS"]]
        self.run(cmd, {}, out.parent / f"{out.name}.log")
        try:
            with open(out / "speed_scan.csv") as f:
                return list(csv.DictReader(f))
        except OSError:
            log(f"{tag}: scan missing, see {out.parent / (out.name + '.log')}")
            return []

    def scan(self, tag: str) -> dict | None:
        """Fastest checkpoint that passes the real-world check AND gallops."""
        rec = self.get(tag) or {}
        if "scan_best" in rec:
            return rec["scan_best"]
        if self.args.dry_run or not rec.get("ckpt"):
            log(f"{tag}: checkpoint scan (dry run)")
            return None
        run = (REPO / rec["ckpt"]).parent
        lim = float(_env("G60_GALLOP_MS", "70"))
        rows = self._scan_dir(tag, run, self.out / tag / "scan",
                              ["--from", _env("G60_SCAN_FROM", "0" if self.warm else "3000"),
                               "--every", _env("G60_SCAN_EVERY", "100" if self.warm else "200")])

        def gallops(r):
            return abs(_f(r.get("lag_f"))) <= lim and abs(_f(r.get("lag_r"))) <= lim

        ok = [r for r in rows if r.get("steady")]
        gal = sorted([r for r in ok if gallops(r)], key=lambda r: -_f(r["steady"]))
        # the robust check only ran on the fastest K: make sure the fastest
        # GALLOPING checkpoint gets one too
        if gal and gal[0].get("robust_ok") not in ("True", "False"):
            one = self._scan_dir(tag, gal[0]["ckpt"], self.out / tag / "scan_gallop", [])
            if one:
                gal[0] = {**gal[0], "robust_ok": one[0].get("robust_ok"), "dir": one[0].get("dir", gal[0]["dir"])}
        passed_gal = [r for r in gal if r.get("robust_ok") == "True"]
        passed = sorted([r for r in ok if r.get("robust_ok") == "True"], key=lambda r: -_f(r["steady"]))
        b = passed_gal[0] if passed_gal else (passed[0] if passed else None)
        best = None
        if b:
            best = {"iter": int(b["iter"]), "ckpt": b["ckpt"], "steady": _f(b["steady"]),
                    "best1s": _f(b.get("best1s")), "dir": b["dir"],
                    "lag_f": _f(b.get("lag_f")), "lag_r": _f(b.get("lag_r")), "gallop": bool(passed_gal)}
            log(f"{tag}: pick it {best['iter']}  steady {best['steady']:.2f}  lag F/R "
                f"{best['lag_f']:.0f}/{best['lag_r']:.0f} ms  "
                f"{'GALLOP' if best['gallop'] else 'NOT a gallop (no passing gallop checkpoint)'}")
        else:
            log(f"{tag}: no scanned checkpoint passed the real-world check")
        rec["scan_best"] = best
        self.save()
        return best

    def run_all(self) -> None:
        log(f"gallop60 out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  start {self.warm or 'SCRATCH'}")
        fam = dict(FAMILY)
        if self.warm:
            if not self.args.dry_run and not (REPO / self.warm).exists():
                raise SystemExit(f"[pipeline] warm start {self.warm} missing (G60_WARM)")
            fam.update(WARM_SPEED)
            log("===== SPEED fine-tune from the gallop: " + "  ".join(f"{k[7:]}={v}" for k, v in WARM_SPEED.items()))
        log("===== GALLOP-60: " + "  ".join(f"{k[7:]}={v}" for k, v in G60.items()))
        n_it = int(_env("G60_ITERS", "2500" if self.warm else "15000"))
        r = self.exp("G60", "A", self.warm, self.it(n_it), fam, scored=False)
        if not (r and r.get("ckpt")):
            log("G60: no checkpoint (see G60.train.log)")
            self.save()
            return
        best = self.scan("G60")
        if not best:
            self.save()
            return
        tag = "G60_BEST"
        ck = str((REPO / best["ckpt"]).resolve().relative_to(REPO))
        self.score(tag, ck, {**NOCLOCK, **fam})
        rec = self.get(tag) or {}
        if rec.get("score") and "robust" not in rec:
            rec["robust"] = ps._scan_robust(REPO / best["dir"])
            log(f"{tag}: real-world check (from the scan) {'PASS' if rec['robust']['ok'] else 'FAIL'}")
            self.save()
        self.turn_check(tag)
        if ((self.get(tag) or {}).get("turn") or {}).get("fell"):
            log(f"{tag}: fell in a speed turn -- not packaged")
            self.save()
            return
        rv = self.review(tag)
        if rv is not None and not rv["pass"]:
            log(f"{tag}: fell in the review check -- not packaged")
            self.save()
            return
        self.ceiling_report(tag)
        self.state["WA"] = self.state["FINAL"] = tag
        self.save()
        self.package(tag)
        rv_dir = REPO / rec.get("dir", "") / "review"
        if not self.args.dry_run and rv_dir.exists():
            import shutil
            shutil.copytree(rv_dir, self.out / "FINAL" / "review", dirs_exist_ok=True)

    def write_summary(self) -> None:
        ps.pg.pf.PipelineFree.write_summary(self)
        p = self.out / "summary.md"
        txt = p.read_text().replace("# Pipeline FREE (cl 37)", "# Pipeline GALLOP-60 (cl 52)", 1)
        sc = self.out / "G60" / "scan" / "speed_scan.md"
        if sc.exists():
            txt += "\n" + sc.read_text()
        best = (self.get("G60") or {}).get("scan_best")
        if best:
            v = best["steady"]
            txt += (f"\n**Pick: it {best['iter']}, {v:.2f} m/s at 9 m/s (flip braking), pair lag F/R "
                    f"{best['lag_f']:.0f} / {best['lag_r']:.0f} ms -> "
                    f"{'GALLOP' if best['gallop'] else 'NOT a gallop'}; model_3000 {BASELINE:.2f} "
                    f"(flat braking) -> {'speed kept' if v >= BASELINE - 0.1 else 'SLOWER than model_3000'}.**\n")
        rm = REPO / ((self.get("G60_BEST") or {}).get("dir") or "_none_") / "review" / "review.md"
        if rm.exists():
            txt += "\n" + rm.read_text()
        tm = self.out / "G60_BEST" / "turn" / "turn.md"
        if tm.exists():
            txt += "\n" + tm.read_text()
        p.write_text(txt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineG60(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
