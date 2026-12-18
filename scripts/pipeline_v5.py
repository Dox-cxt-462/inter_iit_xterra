#!/usr/bin/env python3
"""Changelog 35: speed pipeline v5 -- free the thigh (lower Kd), free gait from
scratch, and a real-world fall check on every candidate.

    scripts/run_pipeline.sh                      # runs THIS file (background + log)
    python scripts/pipeline_v5.py --dry-run      # print the plan, run nothing
    STAMP=<stamp> scripts/run_pipeline.sh        # resume

Why (changelog 34/35, measured on ROB in the evaluator at a 9 m/s command):
  * speed in stance = wheel rim + calf rotation + leg sweep = 2.97 + 1.1 + 3.6.
    Legs cannot push the robot forward through a free wheel; they carry the
    weight and sweep the wheel back under the body. Each +1 rad/s of thigh
    speed in stance is about +0.5 m/s.
  * the thigh sweeps at ~9 rad/s in stance, where the DC line leaves ~21 N.m;
    Kd = 2 spends 18 of them on damping (mjlab clips Kp*e - Kd*dq AFTER the PD).
    Kd 1 frees ~9 N.m, Kd 0.5 ~13 N.m.
  * v2-v4 all warm-started from ROB with a small extra reward and all ended on
    ROB's gait; the gallop needed an external hand to work (changelog 34).

  ROB      reference (Kp 100 / Kd 2, trained on the OLD motor line),
           scored on the dyno motors as is (6.91 m/s steady in a quick check)
  DYN      dyno motors, Kp 100 / Kd 2, warm start from ROB      3000 it
  DYN_KD1  dyno motors, Kp 100 / Kd 1, warm start from ROB      3000 it
  FREE     dyno motors, Kp 100 / Kd 1, FROM SCRATCH, no gait clock and no
           gait reward: the policy picks its own gait         12000 it
  FINAL = best candidate that is ranked AND passes the real-world check.

Changelog 36: the organiser posted the DYNO-measured leg-motor curve on
2026-11-21: 38.71 N.m flat to 9.94 rad/s, zero at 24.3 rad/s (knee x2 torque,
/2 speed). The old model (40 N.m falling to 0 at 19.03 rad/s) had about HALF
the torque at the thigh's stance speed (21 vs 38.7 N.m at 9 rad/s) and the
knee 46 vs 77 N.m at 4 rad/s. Every earlier run trained on the weak line.

Real-world check (``robust``): the scorecard's dash and 250 N push cases are
re-run with a changed deploy.yaml, i.e. the robot differs from training:
  gains x0.8, gains x1.2   leg Kp and Kd off by 20 %
  kd x0.5                  leg damping half of what was trained
  motors x0.85             leg torque 15 % lower (review: hardware motors are
                           derated, do not rely on peak torque)
A candidate that falls or self-collides in any of them is not chosen.

All runs: football ground, real motor limits, leg Kp/Kd +-20 % in training (ROB +-10 %),
Kp kept at 100 (Kp * action scale constant, so warm starts are clean).
About 18,000 iterations (~12 h on a B200 MIG 3g.90gb).
Env knobs: NUM_ENVS, ITER_SCALE, STAMP, SKIP="FREE", ROB_CKPT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_v2 as v2  # noqa: E402
from pipeline import PY, REPO, log  # noqa: E402

# (name, {deploy.yaml field: factor}) -- leg joints only, wheels untouched.
ROBUST = [
    ("gains_x0.8", {"stiffness": 0.8, "damping": 0.8}),
    ("gains_x1.2", {"stiffness": 1.2, "damping": 1.2}),
    ("kd_x0.5", {"damping": 0.5}),
    ("motors_x0.85", {"effort_limit": 0.85, "saturation_effort": 0.85}),
]
FREE_GAIT = {"XTERRA_GAIT_CLOCK": "0", "XTERRA_GAIT_WEIGHT": "0", "XTERRA_DIAG_GAIT": "0"}
# New runs train with leg Kp/Kd randomised +-20 % (ROB: +-10 %), so a real
# robot whose gains differ from the sim does not surprise the policy.
PD_DR_NEW = {"XTERRA_PD_DR": "0.2"}
# Changelog 36: the organiser's measured leg-motor curve (pinned explicitly so
# a resumed run never mixes motor models).
MOTOR = {"XTERRA_MOTOR": "dyno"}


def motorize(deploy_path) -> None:
    """Rewrite the LEG entries of a deploy.yaml's motor model to the current
    one (changelog 36, env XTERRA_MOTOR, default dyno). export_final_fused
    copies the deploy.yaml the run was TRAINED with, so a checkpoint trained
    before cl 36 (ROB) would otherwise be scored on the old, weaker line --
    while the final eval fixes one motor model for every team."""
    if (os.environ.get("XTERRA_MOTOR", "") or "dyno").strip().lower() != "dyno":
        return
    plateau, corner, zero = 38.71, 9.9361, 24.3353
    sat = plateau * zero / (zero - corner)
    cfg = yaml.safe_load(open(deploy_path))
    act = cfg.get("actuator") or {}
    if not act.get("saturation_effort"):
        return
    for i, n in enumerate(cfg["joint_names"]):
        if "wheel" in n:
            continue
        k = 2.0 if "calf" in n else 1.0
        cfg["effort_limit"][i] = plateau * k
        act["saturation_effort"][i] = sat * k
        act["velocity_limit"][i] = zero / k
    open(deploy_path, "w").write(yaml.safe_dump(cfg, sort_keys=False))


class PipelineV5(v2.PipelineV2):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.state["version"] = 5

    def run(self, cmd: list[str], env: dict, logfile) -> int:
        # Every scorecard (score() and the real-world check) sees the current
        # leg-motor model; robust() then scales from the motorized file.
        if (not self.args.dry_run and len(cmd) > 1 and cmd[1].endswith("eval_scorecard_dhav1w.py")
                and "--deploy-cfg" in cmd):
            p = cmd[cmd.index("--deploy-cfg") + 1]
            if os.path.basename(os.path.dirname(p)) not in dict(ROBUST):   # base file only
                motorize(p)
        return super().run(cmd, env, logfile)

    # ------------------------------------------------------------ real-world check
    def robust(self, tag: str) -> dict | None:
        rec = self.get(tag) or {}
        if "robust" in rec:
            return rec["robust"]
        if not rec.get("dir"):
            return None
        d = REPO / rec["dir"]
        base = yaml.safe_load((d / "deploy.yaml").read_text()) if not self.args.dry_run else {}
        names = base.get("joint_names", [])
        leg = [i for i, n in enumerate(names) if "wheel" not in n]
        out = {}
        for name, scale in ROBUST:
            vd = d / "robust" / name
            vd.mkdir(parents=True, exist_ok=True)
            if not self.args.dry_run:
                cfg = yaml.safe_load((d / "deploy.yaml").read_text())
                for field, f in scale.items():
                    lst = cfg["actuator"][field] if field == "saturation_effort" else cfg[field]
                    for i in leg:
                        lst[i] = float(lst[i]) * f
                (vd / "deploy.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            self.run([PY, "scripts/eval_scorecard_dhav1w.py", str(d / "final.pt"),
                      "--deploy-cfg", str(vd / "deploy.yaml"), "--out", str(vd / "scorecard"),
                      "--only", "dash", "push"], {}, vd / "scorecard.log")
            if self.args.dry_run:
                out[name] = {"fell": 0, "self_collision": 0, "vx": 0.0}
                continue
            try:
                s = json.loads((vd / "scorecard" / "scorecard.json").read_text())["summary"]
                out[name] = {"fell": s.get("n_fell"), "self_collision": s.get("n_self_collision"),
                             "vx": s.get("max_vx_clean")}
            except (OSError, KeyError, json.JSONDecodeError):
                out[name] = {"fell": None, "self_collision": None, "vx": None}
        ok = all(v["fell"] == 0 and v["self_collision"] == 0 for v in out.values())
        res = {"ok": ok, "cases": out}
        rec["robust"] = res
        log(f"{tag}: real-world check {'PASS' if ok else 'FAIL'}  " + "  ".join(
            f"{k}: fell {v['fell']} vx {v['vx']}" for k, v in out.items()))
        self.save()
        return res

    def key(self, rec: dict | None) -> tuple:   # noqa: D401  (instance, not static)
        k = v2.PipelineV2.key(rec)
        ok = 1 if ((rec or {}).get("robust") or {}).get("ok") else 0
        return (ok,) + k

    def best(self, tags: list[str]) -> str | None:
        cands = [t for t in tags if self.get(t) and self.get(t).get("score")]
        return max(cands, key=lambda t: self.key(self.get(t))) if cands else None

    # ------------------------------------------------------------ plan
    def run_all(self) -> None:
        log(f"v5 out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  skip {sorted(self.skip)}")
        if not self.args.dry_run and not (REPO / self.rob).exists():
            raise SystemExit(f"[pipeline] donor {self.rob} missing (set ROB_CKPT)")
        log("===== v5: lower Kd, free gait from scratch, real-world check")
        rob_fam = dict(v2.ROB_FAMILY)
        self.state["exps"].setdefault("ROB", {"phase": "A", "family": dict(rob_fam), "ckpt": self.rob})
        self.score("ROB", self.rob, dict(rob_fam))
        self.robust("ROB")
        cands = ["ROB"]
        # Changelog 36: every run trains on the organiser's DYNO leg-motor curve
        # (dhav1w_constants XTERRA_MOTOR=dyno, the default). ROB was trained on
        # the old, weaker straight line; DYN lets it adapt with the same gains.
        for tag, kd in (("DYN", "2"), ("DYN_KD1", "1")):
            r = self.exp(tag, "A", self.rob, self.it(3000),
                         {**rob_fam, **MOTOR, **PD_DR_NEW, "XTERRA_KD": kd})
            if r and r.get("score"):
                self.robust(tag)
                cands.append(tag)
        r = self.exp("FREE", "A", None, self.it(12000),
                     {**rob_fam, **MOTOR, **FREE_GAIT, **PD_DR_NEW, "XTERRA_KD": "1",
                      "XTERRA_SPEED_START": ""})
        if r and r.get("score"):
            self.robust("FREE")
            cands.append("FREE")
        final = self.best(cands) or "ROB"
        self.state["WA"] = final
        self.state["FINAL"] = final
        log(f"FINAL = {final}")
        self.save()
        self.package(final)

    def write_summary(self) -> None:
        super().write_summary()
        p = self.out / "summary.md"
        txt = p.read_text().replace("# Pipeline v2", "# Pipeline v5", 1)
        rows = ["", "## Real-world check (dash + 250 N push with a changed robot)", "",
                "| exp | result | " + " | ".join(n for n, _ in ROBUST) + " |",
                "|---|---|" + "---|" * len(ROBUST)]
        for tag, r in self.state["exps"].items():
            rb = r.get("robust")
            if not rb:
                continue
            cells = []
            for n, _ in ROBUST:
                c = rb["cases"].get(n, {})
                vx = c.get("vx")
                cells.append(f"fell {c.get('fell')}, vx {vx:.2f}" if isinstance(vx, (int, float))
                             else f"fell {c.get('fell')}")
            rows.append(f"| {tag} | {'PASS' if rb['ok'] else 'FAIL'} | " + " | ".join(cells) + " |")
        p.write_text(txt + "\n".join(rows) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = PipelineV5(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
