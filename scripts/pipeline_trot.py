#!/usr/bin/env python3
"""Changelog 38: ONE run -- TROT, warm start from FREE (rl12, 7.57 / 7.79 m/s).

    scripts/run_pipeline.sh                      # runs THIS file (PIPELINE=trot, the default)
    python scripts/pipeline_trot.py --dry-run    # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

Same robot setup as FREE: dyno motors, Kp 100 / Kd 2, leg PD DR +-20 %, no
gait clock. Three new pushes, all only at fast commands (ramp 5 -> 7 m/s):

  1. THIGHS on their ceiling 50-60 % of the time (motor_ceiling_thigh,
     weight 2.0). FREE: front 30 %, rear 2 %. Penalty per thigh, so the rear
     thighs cannot hide behind the front ones. Knees keep their own 70-80 %
     band (motor_ceiling, weight 0.5; FREE 61-65 %).
  2. DIAGONAL PAIRS land together: FL with RR, FR with RL (pair_stance_sync,
     trot pairs, weight 1.0). FREE: RR lands 0.07 of a stride after FL, RL
     0.08 after FR; stance overlap FL+RR 0.50, FR+RL 0.33 (target ~1).
  3. HIP WOBBLE: hip_wobble = mean hip speed^2 + 4 x yaw-rate error^2
     (weight 0.1). FREE: hip |dq| 1.97 rad/s, yaw-rate rms 0.48 (DYN 1.26 / 0.17).

4000 iterations (ITER_SCALE scales it). Speed cap starts at 9.5 (FREE already
holds it). After training: scorecard, real-world check, and TROT/ceiling.txt
(speed budget, motor ceiling per joint, foot order, wobble) at 9 m/s.

Env knobs: NUM_ENVS, ITER_SCALE, STAMP, FREE_CKPT (default
free_ckpt/model_11999.pt), XTERRA_CEILING_THIGH_WEIGHT (2.0),
XTERRA_PAIR_WEIGHT (1.0), XTERRA_WOBBLE_WEIGHT (0.1).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_free as pf  # noqa: E402
from pipeline import REPO, log  # noqa: E402


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "") or default


FAMILY = {
    **pf.FAMILY,
    # knees: same 70-80 % band as FREE
    "XTERRA_CEILING_WEIGHT": _env("XTERRA_CEILING_WEIGHT", "0.5"),
    # thighs: own term, 50-60 %
    "XTERRA_CEILING_THIGH_WEIGHT": _env("XTERRA_CEILING_THIGH_WEIGHT", "2.0"),
    "XTERRA_CEILING_THIGH_LO": _env("XTERRA_CEILING_THIGH_LO", "0.50"),
    "XTERRA_CEILING_THIGH_HI": _env("XTERRA_CEILING_THIGH_HI", "0.60"),
    # diagonal pairs land together
    "XTERRA_PAIR_KIND": "trot",
    "XTERRA_PAIR_WEIGHT": _env("XTERRA_PAIR_WEIGHT", "1.0"),
    # sideways leg swing + yaw wobble
    "XTERRA_WOBBLE_WEIGHT": _env("XTERRA_WOBBLE_WEIGHT", "0.1"),
    # warm start: FREE already holds the full 9.5 m/s command range
    "XTERRA_SPEED_START": "9.5",
}


class PipelineTrot(pf.PipelineFree):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "trot"
        self.donor_free = os.environ.get("FREE_CKPT", "free_ckpt/model_11999.pt")

    def run_all(self) -> None:
        log(f"trot out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  warm {self.donor_free}")
        if not self.args.dry_run and not (REPO / self.donor_free).exists():
            raise SystemExit(f"[pipeline] warm start {self.donor_free} missing (set FREE_CKPT)")
        log("===== TROT: from FREE, thighs 50-60 % on ceiling, FL+RR / FR+RL together, no hip wobble")
        r = self.exp("TROT", "A", self.donor_free, self.it(4000), dict(FAMILY))
        if not (r and r.get("score")):
            log("TROT: no score (see TROT.train.log / TROT/scorecard.log)")
            self.save()
            return
        self.robust("TROT")
        self.ceiling_report("TROT")
        self.state["WA"] = self.state["FINAL"] = "TROT"
        self.save()
        self.package("TROT")

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        p.write_text(p.read_text().replace("# Pipeline FREE (cl 37)", "# Pipeline TROT (cl 38)", 1)
                     .replace("motor_ceiling 70-80 %.",
                              "knee ceiling 70-80 %, thigh ceiling 50-60 %, trot pairs, hip wobble. "
                              "References: DYN 7.79 / 7.92, FREE 7.57 / 7.79."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineTrot(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
