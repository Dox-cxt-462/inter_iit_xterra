#!/usr/bin/env python3
"""Changelog 33: speed pipeline v4 -- teach the policy the offline-optimised gallop.

    scripts/run_pipeline.sh                      # runs THIS file (background + log)
    python scripts/pipeline_v4.py --dry-run      # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

Why. v1-v3 (35+ experiments, four reward designs) all stayed on ROB's
one-wheel hop at 6.5-7.13 m/s. ``scripts/gait_opt.py`` searched gaits directly
in the evaluator's physics under the REAL motor limits (Kp 100 / Kd 2, DC-motor
torque-speed clip): with free balance, bound and trot top out at ~7.5 m/s
steady, but a GALLOP (front pair 0.15 stride apart, rear pair half a stride
later, ~3.9 Hz) holds 8.2 m/s with stance height 0.45 m and no self-collision.
The motors are not the 7.1 wall -- the gait is.

v4 gives PPO that gallop as a reference (``gait_reference`` reward on thigh /
calf angles vs the gait clock), then releases it so the speed terms refine it
and the policy keeps its own balance:

  ROB       reference, scored as is
  GAL       gallop A (8.19 m/s offline, body 0.45 m), ref weight 2.0   3000 it
  GAL_R     release: ref weight 0.5                                     2000 it
  GALF      gallop B (8.44 m/s offline, body 0.48 m), ref weight 2.0   3000 it
  GALF_R    release: ref weight 0.5                                     2000 it
  FINAL = best (ranked first, then steady speed) -> <out>/FINAL

All runs: gallop clock (frequency and offsets from the reference file),
symmetry loss off (a gallop is not left/right symmetric), trot/schedule priors
off, Kp 100 / Kd 2, leg PD +-10 %, football ground, real limits, warm start
from ROB at LR 1e-4. About 10,000 iterations (~7 h on a B200 MIG 3g.90gb).

Env knobs: NUM_ENVS, ITER_SCALE, STAMP, SKIP="GALF GALF_R", ROB_CKPT,
REF_FILE / REF_FAST_FILE (default .../gaits/gallop_ref.json, gallop_fast_ref.json).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_v2 as v2  # noqa: E402
from pipeline import REPO, log  # noqa: E402

DEFAULT_REF = "xterra_loco/mjlab/assets/dhav1w/gaits/gallop_ref.json"
DEFAULT_REF_FAST = "xterra_loco/mjlab/assets/dhav1w/gaits/gallop_fast_ref.json"


class PipelineV4(v2.PipelineV2):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = 4
        self.ref = os.environ.get("REF_FILE", DEFAULT_REF)
        self.ref_fast = os.environ.get("REF_FAST_FILE", DEFAULT_REF_FAST)

    def gallop_family(self, ref_file: str) -> dict:
        if not (REPO / ref_file).exists():          # dry run without the file
            return dict(v2.ROB_FAMILY)
        ref = json.loads((REPO / ref_file).read_text())
        return {**v2.ROB_FAMILY,
                "XTERRA_GAIT_KIND": "gallop",
                "XTERRA_GAIT_FREQ": f"{ref['freq']:.4f}",
                "XTERRA_GAIT_OFFSETS": ",".join(f"{o:.4f}" for o in ref["offsets"]),
                "XTERRA_GAIT_WEIGHT": "0", "XTERRA_DIAG_GAIT": "0",
                "XTERRA_SYMMETRY": "0",
                "XTERRA_REF_FILE": str(REPO / ref_file)}

    def run_all(self) -> None:
        log(f"v4 out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  skip {sorted(self.skip)}  "
            f"ref {self.ref}")
        if not self.args.dry_run:
            for f in (self.rob,):
                if not (REPO / f).exists():
                    raise SystemExit(f"[pipeline] {f} missing")
        log("===== v4: learn the offline-optimised gallop")
        rob_fam = dict(v2.ROB_FAMILY)
        self.state["exps"].setdefault("ROB", {"phase": "A", "family": dict(rob_fam), "ckpt": self.rob})
        self.score("ROB", self.rob, dict(rob_fam))
        cands = ["ROB"]
        for tag, ref in (("GAL", self.ref), ("GALF", self.ref_fast)):
            if not self.args.dry_run and not (REPO / ref).exists():
                log(f"{tag}: {ref} missing, skipped")
                continue
            fam = {**self.gallop_family(ref), "XTERRA_REF_WEIGHT": "2.0", "XTERRA_REF_SIGMA": "0.30"}
            r = self.exp(tag, "A", self.rob, self.it(3000), fam)
            if r and r.get("ckpt"):
                cands.append(tag)
                rr = self.exp(f"{tag}_R", "A", r["ckpt"], self.it(2000),
                              {**fam, "XTERRA_REF_WEIGHT": "0.5"})
                if rr and rr.get("ckpt"):
                    cands.append(f"{tag}_R")
        final = self.best(cands) or "ROB"
        self.state["WA"] = final
        self.state["FINAL"] = final
        log(f"FINAL = {final}")
        self.save()
        self.package(final)

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        p.write_text(p.read_text().replace("# Pipeline v2", "# Pipeline v4", 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineV4(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
