#!/usr/bin/env python3
"""Changelog 32: speed pipeline v3 -- raise the number of supporting wheels.

    scripts/run_pipeline.sh                      # runs THIS file (background + log)
    python scripts/pipeline_v3.py --dry-run      # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume
    python scripts/check_reward_math.py          # the reward checks behind it

What v2 (stamp 20261121_0440) showed: nothing beat ROB (7.13 m/s). Its
two-wheel term (pair_load_share) compared forces at one instant per 20 ms tick
against ~30 ms stances, so it stayed negative all run (a pure tax), and it
paid +1 for plain rolling. Every policy kept ROB's gait: S = mean number of
loaded wheels ~0.6, load per loaded wheel = m g / S ~370 N, calf and wheel on
their torque-speed curves 65-100 % / 76 % of stance.

v3 pays S directly (``wheel_support``) and, optionally, coincident pair
stances (``pair_stance_sync``, Jaccard index of the two stance sets). Both are
measured on every 5 ms physics substep, are 0 at or below the 3.44 m/s
rolling ceiling, are multiplied by speed progress (never pay a slower gait
more than a faster one with the same shape), and are bounded by 1. A shaping
weight w can buy away at most w * 0.6 / 2.4 m/s of speed (w = 1.5 -> 0.38,
release w = 0.3 -> 0.08).

All runs: football ground, real motor limits, Kp 100 / Kd 2, gait clock,
leg Kp/Kd +-10 %, warm start from ROB (rob_ckpt/model_2999.pt), starting LR
1e-4. Each shaped run is followed by a release run.

  ROB      reference, scored as is
  SUP      wheel_support 1.5                                    2000 it
  SUP_R    wheel_support 0.3                                    1000 it
  SUPB     wheel_support 1.0 + pair_stance_sync 1.0, bound      2000 it
  SUPB_R   0.3 + 0.2                                            1000 it
  SUPT     wheel_support 1.0 + pair_stance_sync 1.0, trot clock 2000 it
  SUPT_R   0.3 + 0.2                                            1000 it
  FINAL = best (ranked first, then steady speed) -> <out>/FINAL

About 9,000 iterations. Env knobs: NUM_ENVS, ITER_SCALE, STAMP,
SKIP="SUPT SUPT_R", ROB_CKPT.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_v2 as v2  # noqa: E402
from pipeline import REPO, log  # noqa: E402


class PipelineV3(v2.PipelineV2):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = 3

    def shaped3(self, tag: str, iters: int, family: dict, release: dict) -> list[str]:
        done = []
        r = self.exp(tag, "A", self.rob, iters, family)
        if r and r.get("ckpt"):
            done.append(tag)
            rr = self.exp(f"{tag}_R", "A", r["ckpt"], self.it(1000), {**family, **release})
            if rr and rr.get("ckpt"):
                done.append(f"{tag}_R")
        return done

    def run_all(self) -> None:
        log(f"v3 out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  skip {sorted(self.skip)}")
        if not self.args.dry_run and not (REPO / self.rob).exists():
            raise SystemExit(f"[pipeline] donor {self.rob} missing (set ROB_CKPT)")
        log("===== v3: more supporting wheels at speed")
        rob_fam = dict(v2.ROB_FAMILY)
        self.state["exps"].setdefault("ROB", {"phase": "A", "family": dict(rob_fam), "ckpt": self.rob})
        self.score("ROB", self.rob, dict(rob_fam))
        cands = ["ROB"]
        cands += self.shaped3("SUP", self.it(2000),
                              {**rob_fam, "XTERRA_SUPPORT_WEIGHT": "1.5"},
                              {"XTERRA_SUPPORT_WEIGHT": "0.3"})
        cands += self.shaped3("SUPB", self.it(2000),
                              {**rob_fam, "XTERRA_GAIT_KIND": "bound",
                               "XTERRA_SUPPORT_WEIGHT": "1.0", "XTERRA_PAIR_WEIGHT": "1.0"},
                              {"XTERRA_SUPPORT_WEIGHT": "0.3", "XTERRA_PAIR_WEIGHT": "0.2"})
        cands += self.shaped3("SUPT", self.it(2000),
                              {**rob_fam, "XTERRA_GAIT_KIND": "trot",
                               "XTERRA_SUPPORT_WEIGHT": "1.0", "XTERRA_PAIR_WEIGHT": "1.0"},
                              {"XTERRA_SUPPORT_WEIGHT": "0.3", "XTERRA_PAIR_WEIGHT": "0.2"})
        final = self.best(cands) or "ROB"
        self.state["WA"] = final
        self.state["FINAL"] = final
        log(f"FINAL = {final}")
        self.save()
        self.package(final)

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        p.write_text(p.read_text().replace("# Pipeline v2", "# Pipeline v3", 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineV3(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
