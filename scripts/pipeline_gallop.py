#!/usr/bin/env python3
"""Changelog 39-41: ONE run -- GALLOP, FROM SCRATCH, 20000 iterations.

    scripts/run_pipeline.sh                      # runs THIS file (PIPELINE=gallop, the default)
    python scripts/pipeline_gallop.py --dry-run  # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

Robot setup as FREE: dyno motors (cl 36), Kp 100 / Kd 2, leg PD DR +-20 %,
no gait clock. The speed curriculum starts at its floor (a fresh run).
Rewards on top of FREE's, all only at fast commands:

  1. THIGHS on their ceiling 60-70 % of the time (motor_ceiling_thigh, 2.0),
     faded in as the fleet's speed cap goes 6 -> 8 m/s (cl 43);
     knees 70-80 % (motor_ceiling, 0.5).        ramp 5 -> 7 m/s
  2. ROTARY GALLOP (gallop_lag, 0.1 per footfall): the two FRONT wheels land
     10-60 ms apart, and the two REAR wheels too, with the front pair led by
     the OTHER side than the rear pair (e.g. RL, RR, FR, FL -- round the
     body). A transverse footfall pays x0.3.     ramp 3.5 -> 5 m/s (option b)
  3. HIP WOBBLE (hip_wobble, 0.1).               ramp 5 -> 7 m/s
  No trot pairing.

Option b (cl 41, ON by default since 2026-11-26):
  gallop reward from 3.5 m/s (full at 5.0), so the gait is formed as a
      gallop from the start (XTERRA_GALLOP_FAST_START / _FULL)
  90 % of the body-tilt penalties lifted at speed (was 50 % / 75 %), room for
      the 16-20 deg pitch of a two-flight gallop (XTERRA_TILT_RELAX)
  Turn off: XTERRA_GALLOP_FAST_START=5.0 XTERRA_GALLOP_FAST_FULL=7.0 XTERRA_TILT_RELAX=-1
The fall terminations (60 deg hard, 40-60 deg soft) and the speed-scaled
fall penalty are NOT changed by either.

Report in GALLOP/ceiling.txt: motor ceiling per joint, foot order, "gallop
check" (front / rear lag in ms, ROTARY / TRANSVERSE), wobble.

Env knobs: NUM_ENVS, ITER_SCALE (1.0 = 20000 it), STAMP, GALLOP_WARM=<ckpt>
(warm start instead of scratch), XTERRA_GALLOP_WEIGHT (0.1),
XTERRA_GALLOP_PATTERN (rotary), XTERRA_CEILING_THIGH_WEIGHT (2.0),
XTERRA_WOBBLE_WEIGHT (0.1).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_trot as tr  # noqa: E402
from pipeline import REPO, log  # noqa: E402

FAMILY = {
    **tr.FAMILY,
    "XTERRA_PAIR_WEIGHT": "0",          # trot pairing removed
    "XTERRA_PAIR_KIND": "bound",        # (unused while the weight is 0)
    "XTERRA_GALLOP_WEIGHT": tr._env("XTERRA_GALLOP_WEIGHT", "0.1"),
    "XTERRA_GALLOP_LAG_LO": tr._env("XTERRA_GALLOP_LAG_LO", "0.010"),
    "XTERRA_GALLOP_LAG_HI": tr._env("XTERRA_GALLOP_LAG_HI", "0.060"),
    "XTERRA_GALLOP_LAG_FADE": tr._env("XTERRA_GALLOP_LAG_FADE", "0.110"),
    # cl 40: ROTARY gallop (front pair led by the other side than the rear
    # pair); a transverse footfall pays x0.3
    "XTERRA_GALLOP_PATTERN": tr._env("XTERRA_GALLOP_PATTERN", "rotary"),
    "XTERRA_GALLOP_OFF_SCALE": tr._env("XTERRA_GALLOP_OFF_SCALE", "0.3"),
    # cl 43: thighs on their ceiling 60-70 % (user), and the thigh term only
    # fades in once the FLEET's speed cap passes 6 -> 8 m/s (the robots can
    # already run), so it cannot hold back learning to run (rl13).
    "XTERRA_CEILING_THIGH_LO": tr._env("XTERRA_CEILING_THIGH_LO", "0.60"),
    "XTERRA_CEILING_THIGH_HI": tr._env("XTERRA_CEILING_THIGH_HI", "0.70"),
    "XTERRA_CEILING_THIGH_CAP_START": tr._env("XTERRA_CEILING_THIGH_CAP_START", "6.0"),
    "XTERRA_CEILING_THIGH_CAP_FULL": tr._env("XTERRA_CEILING_THIGH_CAP_FULL", "8.0"),
    # cl 41 option b, ON by default (user, 2026-11-26): gallop reward from
    # 3.5 m/s (full at 5) and 90 % of the body-tilt penalties lifted at speed.
    # Turn off: XTERRA_GALLOP_FAST_START=5.0 XTERRA_GALLOP_FAST_FULL=7.0 XTERRA_TILT_RELAX=-1
    "XTERRA_GALLOP_FAST_START": tr._env("XTERRA_GALLOP_FAST_START", "3.5"),
    "XTERRA_GALLOP_FAST_FULL": tr._env("XTERRA_GALLOP_FAST_FULL", "5.0"),
    "XTERRA_TILT_RELAX": tr._env("XTERRA_TILT_RELAX", "0.9"),
    # cl 41: from scratch -> the speed curriculum starts at its floor
    "XTERRA_SPEED_START": "",
}


class PipelineGallop(tr.PipelineTrot):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "gallop"

    def run_all(self) -> None:
        warm = os.environ.get("GALLOP_WARM", "").strip() or None
        fam = dict(FAMILY)
        if warm:   # optional warm start: FREE-style run already holds 9.5
            fam["XTERRA_SPEED_START"] = "9.5"
        log(f"gallop out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  start {warm or 'SCRATCH'}")
        if warm and not self.args.dry_run and not (REPO / warm).exists():
            raise SystemExit(f"[pipeline] warm start {warm} missing (GALLOP_WARM)")
        log("===== GALLOP: from " + (warm or "scratch") + ", Kp 100 / Kd 2, no clock, thighs 60-70 % (cap>6), "
            "knees 70-80 %, ROTARY gallop, no hip wobble, option b "
            f"(gallop from {fam['XTERRA_GALLOP_FAST_START']} m/s, tilt relax {fam['XTERRA_TILT_RELAX']})")
        r = self.exp("GALLOP", "A", warm, self.it(20000), fam)
        if not (r and r.get("score")):
            log("GALLOP: no score (see GALLOP.train.log / GALLOP/scorecard.log)")
            self.save()
            return
        self.robust("GALLOP")
        self.ceiling_report("GALLOP")
        self.state["WA"] = self.state["FINAL"] = "GALLOP"
        self.save()
        self.package("GALLOP")

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        p.write_text(p.read_text().replace("# Pipeline TROT (cl 38)", "# Pipeline GALLOP (cl 39)", 1)
                     .replace("trot pairs, hip wobble.", "ROTARY gallop footfalls (10-60 ms), hip wobble, no trot pairing."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineGallop(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
