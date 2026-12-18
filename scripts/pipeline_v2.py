#!/usr/bin/env python3
"""Changelog 31: speed pipeline v2 -- two-wheel landing, posture, low-noise polish.

    scripts/run_pipeline.sh                      # runs THIS file (background + log)
    python scripts/pipeline_v2.py --dry-run      # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

What pipeline v1 (stamp 20261119_2150) found, at a 9 m/s command in the
evaluator, ROB = 7.13 m/s mean / 7.28 peak:
  * calf at its torque limit 70 % of the time, wheel 76 %, thigh 50 %, hip 0 %;
  * airborne 51 % of the time, ONE wheel loaded 37 %, two wheels only 12 %;
  * gait_schedule (weight 2) earned ~0.005/s: the clock barely shaped the gait;
  * training plateaus after ~600-1000 iterations;
  * the lifted-limit step-down (L15 -> L125 -> LR) lost 0.2 m/s: dropped.
Two wheels landing together halve the load per leg, so every motor runs
further from its torque-speed limit. v2 pays exactly that
(``pair_load_share``), with a much stronger clock, then releases the
shaping so the speed terms take over again.

All runs: football ground, real motor limits, Kp 100 / Kd 2, gait clock on,
leg Kp/Kd randomized +-10 % (as ROB), warm start from ROB
(rob_ckpt/model_2999.pt) unless noted.

  Phase A  gait (each shaped run is followed by a release run)
    ROB        reference, scored as is
    BND        bound clock, GAIT_WEIGHT 6,  PAIR_WEIGHT 1.0 (front pair / rear pair)  1200 it
    BND_R      release: GAIT_WEIGHT 2, PAIR_WEIGHT 0.3                                  800 it
    BNDX       bound clock, GAIT_WEIGHT 10, PAIR_WEIGHT 2.0                             1200 it
    BNDX_R     release                                                                  800 it
    TROT       trot clock,  GAIT_WEIGHT 6,  PAIR_WEIGHT 1.0 (diagonal pairs)            1200 it
    TROT_R     release                                                                  800 it
    SCRATCH    (only with SCRATCH=1) bound shaping from a random network               12000 it
    SCRATCH_R  release                                                                  800 it
  Phase B  posture, from the phase-A winner WA
    LOW        ride 3 cm BELOW nominal at speed (now: 0.5-1 cm above)                   1000 it
    HIGH       stance-height floor +2 cm (straighter knee, shorter calf lever)          1000 it
  Phase C  low-noise polish, from the phase-B winner WB
    POLISH     entropy 0.005 -> 0.001, action std x0.6, front-leg gap weight 0.2 -> 0.5 1000 it
  FINAL = POLISH if ranked and within 0.10 m/s of WB, else WB -> <out>/FINAL

About 9,000 iterations (+12,800 with SCRATCH=1). Winner = ranked first, then
the highest clean steady speed; the summary also lists the peak speed, which
is what the leaderboard appears to report (boba: peak 6.32 = leaderboard).

Env knobs: NUM_ENVS, ITER_SCALE, STAMP, SKIP="TROT BNDX", SCRATCH=1,
ROB_CKPT (default rob_ckpt/model_2999.pt).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as v1  # noqa: E402
from pipeline import REPO, log  # noqa: E402

ROB_FAMILY = {
    "XTERRA_GAIT_CLOCK": "1", "XTERRA_GAIT_KIND": "bound", "XTERRA_GAIT_WEIGHT": "2.0",
    "XTERRA_KP": "100", "XTERRA_KD": "2", "XTERRA_PD_DR": "0.1",
}
RELEASE = {"XTERRA_GAIT_WEIGHT": "2.0", "XTERRA_PAIR_WEIGHT": "0.3"}
# Starting learning rate for warm-started runs (changelog 31, see rl_cfg.py).
WARM_LR = {"XTERRA_LR": "1e-4"}


class PipelineV2(v1.Pipeline):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.rob = os.environ.get("ROB_CKPT", "rob_ckpt/model_2999.pt")
        self.scratch = os.environ.get("SCRATCH", "0") not in ("", "0")
        self.state.setdefault("version", 2)

    # peak speed next to the steady one (leaderboard ~ peak)
    def score(self, tag: str, ckpt: str | None, env: dict) -> dict | None:
        summ = super().score(tag, ckpt, env)
        rec = self.get(tag) or {}
        if summ and "peak_vx_clean" not in summ and rec.get("dir"):
            try:
                cases = json.loads((REPO / rec["dir"] / "scorecard" / "scorecard.json").read_text())["cases"]
                pk = [c["vx_peak"] for c in cases
                      if c.get("counts_for_speed") and not c.get("fell") and not c.get("self_collision")
                      and c.get("vx_peak") == c.get("vx_peak")]
                summ["peak_vx_clean"] = max(pk) if pk else float("nan")
                rec["score"] = summ
                self.save()
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                pass
        return summ

    def exp(self, tag: str, phase: str, warm: str | None, iters: int, family: dict,
            extra: dict | None = None, scored: bool = True) -> dict | None:
        extra = {**(WARM_LR if warm else {}), **(extra or {})}
        return super().exp(tag, phase, warm, iters, family, extra, scored)

    def shaped(self, tag: str, warm: str | None, iters: int, family: dict) -> list[str]:
        """Shaped run + its release run; returns the tags that exist."""
        done = []
        r = self.exp(tag, "A", warm, iters, family)
        if r and r.get("ckpt"):
            done.append(tag)
            rfam = {**family, **RELEASE}
            rr = self.exp(f"{tag}_R", "A", r["ckpt"], self.it(800), rfam)
            if rr and rr.get("ckpt"):
                done.append(f"{tag}_R")
        return done

    def run_all(self) -> None:
        log(f"v2 out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  skip {sorted(self.skip)}  "
            f"scratch {self.scratch}")
        if not self.args.dry_run and not (REPO / self.rob).exists():
            raise SystemExit(f"[pipeline] donor {self.rob} missing (set ROB_CKPT)")

        # ---- phase A
        log("===== PHASE A: two-wheel landing gait")
        self.state["exps"].setdefault("ROB", {"phase": "A", "family": dict(ROB_FAMILY), "ckpt": self.rob})
        self.score("ROB", self.rob, dict(ROB_FAMILY))
        cands = ["ROB"]
        bound = {**ROB_FAMILY, "XTERRA_GAIT_KIND": "bound"}
        cands += self.shaped("BND", self.rob, self.it(1200),
                             {**bound, "XTERRA_GAIT_WEIGHT": "6.0", "XTERRA_PAIR_WEIGHT": "1.0"})
        cands += self.shaped("BNDX", self.rob, self.it(1200),
                             {**bound, "XTERRA_GAIT_WEIGHT": "10.0", "XTERRA_PAIR_WEIGHT": "2.0"})
        cands += self.shaped("TROT", self.rob, self.it(1200),
                             {**ROB_FAMILY, "XTERRA_GAIT_KIND": "trot",
                              "XTERRA_GAIT_WEIGHT": "6.0", "XTERRA_PAIR_WEIGHT": "1.0"})
        if self.scratch:
            cands += self.shaped("SCRATCH", None, self.it(12000),
                                 {**bound, "XTERRA_GAIT_WEIGHT": "6.0", "XTERRA_PAIR_WEIGHT": "1.0",
                                  "XTERRA_SPEED_START": ""})
        wa = self.best(cands) or "ROB"
        self.state["WA"] = wa
        log(f"PHASE A winner WA = {wa}")
        self.save()

        # ---- phase B
        log("===== PHASE B: posture from WA")
        war = self.get(wa)
        fam = war.get("family", {})
        # base_height target at speed = 0.44049 - CROUCH_DH; TALL_DH > 0 adds a
        # stance-height floor at 0.44049 + TALL_DH (and zeroes the crouch).
        self.exp("LOW", "B", war["ckpt"], self.it(1000),
                 {**fam, "XTERRA_TALL_DH": "0", "XTERRA_CROUCH_DH": "0.03"})
        self.exp("HIGH", "B", war["ckpt"], self.it(1000), {**fam, "XTERRA_TALL_DH": "0.02"})
        wb = self.best([wa, "LOW", "HIGH"]) or wa
        self.state["WB"] = wb
        log(f"PHASE B winner WB = {wb}")
        self.save()

        # ---- phase C
        log("===== PHASE C: low-noise polish from WB")
        wbr = self.get(wb)
        self.exp("POLISH", "C", wbr["ckpt"], self.it(1000), wbr.get("family", {}),
                 {"XTERRA_ENTROPY": "0.001", "XTERRA_STD_SCALE": "0.6", "XTERRA_SAFE_WEIGHT": "0.5"})
        final = wb
        pol = self.get("POLISH")
        if pol and self.key(pol)[0] == 1:
            vp = pol["score"]["max_vx_clean"]
            vw = (wbr.get("score") or {}).get("max_vx_clean", 0.0)
            if vp >= vw - 0.10:
                final = "POLISH"
        self.state["FINAL"] = final
        self.save()
        self.package(final)

    def write_summary(self) -> None:
        L = [f"# Pipeline v2 {self.stamp}", "",
             f"WA = {self.state.get('WA', '-')}, WB = {self.state.get('WB', '-')}, "
             f"FINAL = {self.state.get('FINAL', '-')}", "",
             "| exp | phase | iters | ranked | steady vx | peak vx | fell | self-coll | 10 m dash s | CoT top | yaw err | env | checkpoint |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        skip = set(v1.NODWELL) | set(v1.NOCLOCK) | {"XTERRA_GAIT_CLOCK", "XTERRA_KP", "XTERRA_KD", "XTERRA_PD_DR"}
        for tag, r in self.state["exps"].items():
            s = r.get("score") or {}
            f = lambda k: f"{s[k]:.2f}" if isinstance(s.get(k), (int, float)) else "-"  # noqa: E731
            env = " ".join(f"{k.replace('XTERRA_', '')}={v}" for k, v in (r.get("env") or r.get("family") or {}).items()
                           if k not in skip)
            L.append(f"| {tag} | {r.get('phase', '')} | {r.get('iters', '')} | "
                     f"{'yes' if s.get('ranked') else ('no' if s else '')} | {f('max_vx_clean')} | "
                     f"{f('peak_vx_clean')} | {s.get('n_fell', '')} | {s.get('n_self_collision', '')} | "
                     f"{f('best_dash_time_s')} | {f('cot_at_top_clean_dash')} | "
                     f"{f('yaw_err_rms_at_speed')} | {env} | `{r.get('ckpt', '')}` |")
        L += ["", "All runs: football ground, real limits, Kp 100 / Kd 2, gait clock, leg PD +-10 %."]
        (self.out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineV2(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
