#!/usr/bin/env python3
"""Changelog 37: ONE run -- FREE, from scratch, no gait clock, motors on their
ceiling.

    scripts/run_pipeline.sh                      # runs THIS file (PIPELINE=free, the default)
    python scripts/pipeline_free.py --dry-run    # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

  FREE  dyno motors (organiser curve, cl 36), Kp 100 / Kd 2, FROM SCRATCH,
        no gait clock (no clock input, no gait_schedule / pair / diagonal
        gait rewards): the policy picks its own gait.
        NEW: motor_ceiling reward -- at fast commands (ramp 5 -> 7 m/s) each
        thigh and knee motor is pushed to spend 70-80 % of the time DRIVING on
        its torque-speed ceiling (>= 90 % of the DC curve). DYN for reference:
        thigh 11-25 %, knee 54-71 %, wheel already 100 %.
        12000 iterations (ITER_SCALE scales it).

After training: scorecard, real-world check (gains x0.8 / x1.2, Kd x0.5,
motors x0.85; any fall or self-collision fails it), and a 9 m/s ceiling
report (FREE/ceiling.txt). The result is packaged in FINAL/ either way, with
the real-world verdict in summary.md.

Env knobs: NUM_ENVS, ITER_SCALE, STAMP, XTERRA_CEILING_WEIGHT (default 0.5),
XTERRA_CEILING_LO / _HI (0.70 / 0.80).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_v5 as v5  # noqa: E402
from pipeline import PY, REPO, log  # noqa: E402

FAMILY = {
    "XTERRA_KP": "100", "XTERRA_KD": "2",
    **v5.MOTOR, **v5.FREE_GAIT, **v5.PD_DR_NEW,
    "XTERRA_PAIR_WEIGHT": "0", "XTERRA_REF_WEIGHT": "0", "XTERRA_SUPPORT_WEIGHT": "0",
    "XTERRA_CEILING_WEIGHT": os.environ.get("XTERRA_CEILING_WEIGHT", "0.5") or "0.5",
    "XTERRA_CEILING_LO": os.environ.get("XTERRA_CEILING_LO", "0.70") or "0.70",
    "XTERRA_CEILING_HI": os.environ.get("XTERRA_CEILING_HI", "0.80") or "0.80",
    # "" = speed curriculum starts at its floor (a fresh run), not at 9.5
    "XTERRA_SPEED_START": "",
}


class PipelineFree(v5.PipelineV5):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = "free"

    def ceiling_report(self, tag: str) -> None:
        rec = self.get(tag) or {}
        if not rec.get("dir"):
            return
        d = REPO / rec["dir"]
        out = d / "ceiling_9ms"
        self.run([PY, "scripts/sim2sim_mujoco_dhav1w.py",
                  "--model", "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml",
                  "--policy", str(d / "final.pt"), "--deploy-cfg", str(d / "deploy.yaml"),
                  "--cmd-vel", "9", "0", "0", "--duration", "8", "--analyze",
                  "--analyze-dir", str(out), "--analyze-settle", "3",
                  "--no-analyze-rewards", "--plot-format", "none"], {}, d / "ceiling_sim.log")
        self.run([PY, "scripts/stance_stats.py", str(out)], {}, d / "ceiling.txt")
        if not self.args.dry_run and (d / "ceiling.txt").exists():
            log(f"{tag}: speed budget + motor ceiling at 9 m/s:\n" + (d / "ceiling.txt").read_text())

    def run_all(self) -> None:
        log(f"free out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}")
        log("===== FREE: from scratch, Kp 100 / Kd 2, no gait clock, motors on their ceiling")
        r = self.exp("FREE", "A", None, self.it(12000), dict(FAMILY))
        if not (r and r.get("score")):
            log("FREE: no score (see FREE.train.log / FREE/scorecard.log)")
            self.save()
            return
        self.robust("FREE")
        self.ceiling_report("FREE")
        self.state["WA"] = self.state["FINAL"] = "FREE"
        self.save()
        self.package("FREE")

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        p.write_text(p.read_text().replace("# Pipeline v5", "# Pipeline FREE (cl 37)", 1)
                     .replace("Kp 100 / Kd 2, gait clock, leg PD +-10 %",
                              "Kp 100 / Kd 2, NO gait clock, leg PD +-20 %, dyno motors, "
                              "motor_ceiling 70-80 %"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineFree(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
