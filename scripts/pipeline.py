#!/usr/bin/env python3
"""Changelog 30: the whole speed plan as ONE resumable command.

    scripts/run_pipeline.sh                    # background + log (recommended)
    python scripts/pipeline.py                 # foreground
    python scripts/pipeline.py --dry-run       # print the plan, run nothing
    STAMP=20261120 python scripts/pipeline.py  # resume / reuse a stamp

Every experiment trains on the football ground (plane + grass bumps + some
rough / slope / drop tiles, grass grip and rolling resistance; changelog 29-30)
with the REAL motor limits unless it is a step-down stage, and every candidate
is graded by ``scripts/eval_scorecard_dhav1w.py`` (41 cases: fell /
self-collision / max vx, the leaderboard rules). Winner = ranked (no fall, no
self-collision) first, then the highest clean max vx.

  Phase 2  pick the gait and the gains   (each from the best so far)
    BOBA     reference, not trained (boba/model_9999.pt scored as is)
    BASE     boba continued on the new ground                 2500 it
    TP       T's torque-x1.5 gait continued on real limits    2500 it
    GP       bound gait clock (front pair / rear pair)        2500 it
    P80      Kp 80  Kd 1   from the best of BASE/TP/GP         1500 it
    P80D2    Kp 80  Kd 2                                       1500 it
    P100D2   Kp 100 Kd 2                                       1500 it
  Phase 3  limit step-down from the phase-2 winner (W2)
    L15      leg torque x1.5 + knee speed x1.5  (never scored) 1500 it
    L125     both x1.25                         (never scored)  750 it
    LR       real limits again                                 2500 it
  Phase 4  robustness for the real run, from the best of W2 / LR
    ROB      leg Kp/Kd randomized +-10 % per episode           3000 it
  Phase 5  FINAL = ROB if it is ranked and within 0.15 m/s of its parent,
           else the parent. Copied to <out>/FINAL (final.pt, deploy.yaml,
           final_weights.pt, agent.yaml, scorecard, MODEL_CARD.md).

Env knobs: NUM_ENVS (default 1536), ITER_SCALE (x all iterations, default 1),
STAMP, DONOR (default boba/model_9999.pt), T_CKPT (T's checkpoint),
SKIP="GP P100D2" (skip experiments). State lives in <out>/state.json, so a
re-run with the same STAMP continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

NODWELL = {"XTERRA_STANCE_DWELL": "0", "XTERRA_THIGH_BRAKE": "0"}
NOCLOCK = {"XTERRA_GAIT_CLOCK": "0"}
BOUND = {"XTERRA_GAIT_CLOCK": "1", "XTERRA_GAIT_KIND": "bound", "XTERRA_GAIT_WEIGHT": "2.0"}
GROUND = {"XTERRA_PLANE_GROUND": "1", "XTERRA_FOOTBALL": "1"}
DIAG_KEYS = ("XTERRA_DIAG_LEG_TORQUE", "XTERRA_DIAG_KNEE_SPEED", "XTERRA_DIAG_WHEEL_SPEED")


def log(msg: str) -> None:
    print(f"[pipeline {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


class Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stamp = os.environ.get("STAMP") or time.strftime("%Y%m%d_%H%M")
        self.out = REPO / "analysis" / f"pipeline_{self.stamp}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"exps": {}}
        self.scale = float(os.environ.get("ITER_SCALE", "1") or 1)
        self.skip = set(os.environ.get("SKIP", "").split())
        self.donor = os.environ.get("DONOR", "boba/model_9999.pt")
        self.t_ckpt = os.environ.get(
            "T_CKPT",
            "logs/him_rsl_rl/mjlab/highspeed/phase1/"
            "2026-11-19_09-12-17_plan_20261119_wall_T/model_1499.pt")

    # ------------------------------------------------------------ helpers
    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=1))
        self.write_summary()

    def it(self, n: int) -> int:
        return max(1, int(round(n * self.scale)))

    def run(self, cmd: list[str], env: dict, logfile: Path) -> int:
        full = {**os.environ, "PY": PY, **env}  # train_hs_dhav1w.sh uses $PY
        log(f"$ {' '.join(cmd)}  > {logfile.relative_to(REPO)}")
        if self.args.dry_run:
            return 0
        with open(logfile, "w") as fh:
            return subprocess.call(cmd, cwd=REPO, env=full, stdout=fh, stderr=subprocess.STDOUT)

    def find_ckpt(self, run_name: str) -> str | None:
        runs = sorted(p for p in (REPO / "logs" / "him_rsl_rl").rglob(f"*_{run_name}") if p.is_dir())
        if not runs:
            return None
        cks = sorted(runs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        return str(cks[-1].relative_to(REPO)) if cks else None

    def get(self, tag: str) -> dict | None:
        return self.state["exps"].get(tag)

    # ------------------------------------------------------------ steps
    def train(self, tag: str, warm: str | None, iters: int, env: dict) -> str | None:
        rec = self.state["exps"].setdefault(tag, {})
        if rec.get("ckpt") and (REPO / rec["ckpt"]).exists():
            log(f"{tag}: already trained -> {rec['ckpt']}")
            return rec["ckpt"]
        run_name = f"pipe_{self.stamp}_{tag}"
        tenv = {"XTERRA_SPEED_START": "9.5", **GROUND, **env,
                "FOREGROUND": "1", "MAX_ITER": str(iters), "RUN_NAME": run_name}
        cmd = ["bash", "scripts/train_hs_dhav1w.sh"] + (["--warm_start", warm] if warm else [])
        log(f"{tag}: train {iters} it from {warm or 'scratch'}  env {env}")
        rc = self.run(cmd, tenv, self.out / f"{tag}.train.log")
        ck = self.find_ckpt(run_name) if not self.args.dry_run else f"<{tag}.pt>"
        rec.update({"warm": warm, "iters": iters, "env": env, "train_rc": rc, "ckpt": ck})
        if not ck:
            log(f"{tag}: NO CHECKPOINT (rc {rc}), see {tag}.train.log")
        self.save()
        return ck

    def score(self, tag: str, ckpt: str | None, env: dict) -> dict | None:
        rec = self.state["exps"].setdefault(tag, {})
        if rec.get("score"):
            return rec["score"]
        if not ckpt:
            return None
        d = self.out / tag
        d.mkdir(exist_ok=True)
        senv = {**GROUND, **env}
        rc = self.run([PY, "scripts/export_final_fused.py", ckpt, "--out", str(d / "final.pt")],
                      senv, d / "export.log")
        if rc != 0 and not self.args.dry_run:
            log(f"{tag}: export failed, see {d / 'export.log'}")
            return None
        self.run([PY, "scripts/eval_scorecard_dhav1w.py", str(d / "final.pt"),
                  "--deploy-cfg", str(d / "deploy.yaml"), "--out", str(d / "scorecard")],
                 senv, d / "scorecard.log")
        if self.args.dry_run:
            return {"ranked": True, "max_vx_clean": 0.0, "max_vx": 0.0}
        try:
            summ = json.loads((d / "scorecard" / "scorecard.json").read_text())["summary"]
        except (OSError, KeyError, json.JSONDecodeError):
            log(f"{tag}: scorecard missing, see {d / 'scorecard.log'}")
            return None
        summ = {k: v for k, v in summ.items() if not isinstance(v, (dict, list))}
        rec.update({"ckpt": ckpt, "score": summ, "dir": str(d.relative_to(REPO))})
        log(f"{tag}: {'RANKED' if summ['ranked'] else 'NOT RANKED'}  max vx clean "
            f"{summ['max_vx_clean']:.2f}  (fell {summ['n_fell']}, self-coll {summ['n_self_collision']})")
        self.save()
        return summ

    def exp(self, tag: str, phase: str, warm: str | None, iters: int, family: dict,
            extra: dict | None = None, scored: bool = True) -> dict | None:
        """Train (if needed) and score one experiment; returns its record."""
        if tag in self.skip:
            log(f"{tag}: skipped (SKIP)")
            return None
        if warm is not None and not self.args.dry_run and not (REPO / warm).exists():
            log(f"{tag}: warm start {warm} missing, skipped")
            return None
        env = {**NODWELL, **NOCLOCK, **family, **(extra or {})}
        ck = self.train(tag, warm, iters, env)
        rec = self.state["exps"][tag]
        rec.update({"phase": phase, "family": family, "parent_ckpt": warm})
        if scored:
            self.score(tag, ck, {**NOCLOCK, **family})
        self.save()
        return rec

    @staticmethod
    def key(rec: dict | None) -> tuple:
        s = (rec or {}).get("score")
        if not s:
            return (-1, -1.0)
        vx = s.get("max_vx_clean") if s.get("ranked") else s.get("max_vx")
        return (1 if s.get("ranked") else 0, float(vx if vx == vx else -1.0))

    def best(self, tags: list[str]) -> str | None:
        cands = [t for t in tags if self.key(self.get(t))[0] >= 0]
        return max(cands, key=lambda t: self.key(self.get(t))) if cands else None

    # ------------------------------------------------------------ phases
    def run_all(self) -> None:
        log(f"out {self.out.relative_to(REPO)}  ITER_SCALE {self.scale}  "
            f"NUM_ENVS {os.environ.get('NUM_ENVS', '1536 (default)')}  skip {sorted(self.skip)}")
        donor_clock = self.donor[:-3] + "_clock.pt"
        if not self.args.dry_run and not (REPO / donor_clock).exists():
            self.run([PY, "scripts/expand_checkpoint_clock.py", self.donor, donor_clock], {},
                     self.out / "expand_clock.log")

        # ---- phase 2
        log("===== PHASE 2: gait and PD gains")
        boba = self.state["exps"].setdefault("BOBA", {"phase": "2", "family": {}, "ckpt": self.donor})
        self.score("BOBA", self.donor, {**NOCLOCK})
        self.exp("BASE", "2", self.donor, self.it(2500), {})
        self.exp("TP", "2", self.t_ckpt, self.it(2500), {})
        self.exp("GP", "2", donor_clock, self.it(2500), dict(BOUND))
        g = self.best(["BASE", "TP", "GP"]) or "BOBA"
        gp = self.get(g)
        log(f"gait winner: {g}")
        for tag, kp, kd in (("P80", 80, 1), ("P80D2", 80, 2), ("P100D2", 100, 2)):
            fam = {**gp.get("family", {}), "XTERRA_KP": str(kp), "XTERRA_KD": str(kd)}
            self.exp(tag, "2", gp["ckpt"], self.it(1500), fam)
        w2 = self.best(["BOBA", "BASE", "TP", "GP", "P80", "P80D2", "P100D2"]) or "BOBA"
        self.state["W2"] = w2
        log(f"PHASE 2 winner W2 = {w2}")
        self.save()

        # ---- phase 3
        log("===== PHASE 3: limit step-down from W2")
        w2r = self.get(w2)
        fam = w2r.get("family", {})
        lift = {"XTERRA_DIAG_LEG_TORQUE": "1.5", "XTERRA_DIAG_KNEE_SPEED": "1.5"}
        half = {"XTERRA_DIAG_LEG_TORQUE": "1.25", "XTERRA_DIAG_KNEE_SPEED": "1.25"}
        r15 = self.exp("L15", "3", w2r["ckpt"], self.it(1500), fam, lift, scored=False)
        r125 = self.exp("L125", "3", (r15 or {}).get("ckpt"), self.it(750), fam, half, scored=False) if r15 else None
        if r125 and r125.get("ckpt"):
            self.exp("LR", "3", r125["ckpt"], self.it(2500), fam)
        w3 = self.best([w2, "LR"]) or w2
        self.state["W3"] = w3
        log(f"PHASE 3 winner W3 = {w3}")
        self.save()

        # ---- phase 4
        log("===== PHASE 4: robustness (leg PD randomization) from W3")
        w3r = self.get(w3)
        self.exp("ROB", "4", w3r["ckpt"], self.it(3000), w3r.get("family", {}),
                 {"XTERRA_PD_DR": "0.1"})

        # ---- phase 5
        log("===== PHASE 5: final pick")
        final = w3
        rob = self.get("ROB")
        if rob and self.key(rob)[0] == 1:
            vr = rob["score"]["max_vx_clean"]
            vw = (w3r.get("score") or {}).get("max_vx_clean", 0.0)
            if vr >= vw - 0.15:
                final = "ROB"
        self.state["FINAL"] = final
        self.save()
        self.package(final)

    def package(self, tag: str) -> None:
        rec = self.get(tag)
        src = REPO / rec["dir"] if rec and rec.get("dir") else None
        dst = self.out / "FINAL"
        if self.args.dry_run or src is None:
            log(f"FINAL = {tag} (nothing packaged)")
            return
        dst.mkdir(exist_ok=True)
        for f in ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        if (src / "scorecard").exists():
            shutil.copytree(src / "scorecard", dst / "scorecard", dirs_exist_ok=True)
        s = rec["score"]
        fam = rec.get("family", {})
        (dst / "MODEL_CARD.md").write_text(
            f"# DHAV-Hy policy `{tag}` (pipeline {self.stamp})\n\n"
            f"- Source checkpoint: `{rec['ckpt']}` (warm start `{rec.get('parent_ckpt')}`)\n"
            f"- Trained on the football ground (plane + grass bumps + rough/slope/drop), "
            f"real motor limits, policy 50 Hz\n"
            f"- Leg PD: Kp {fam.get('XTERRA_KP', '40')}, Kd {fam.get('XTERRA_KD', '1')}; "
            f"gait clock: {'bound' if fam.get('XTERRA_GAIT_CLOCK') == '1' else 'none'}\n"
            f"- Scorecard: {'RANKED' if s['ranked'] else 'NOT RANKED'}, max vx (clean) "
            f"{s['max_vx_clean']:.2f} m/s, {s['n_cases']} cases, fell {s['n_fell']}, "
            f"self-collision {s['n_self_collision']}, best 10 m dash {s.get('best_dash_time_s', float('nan')):.2f} s, "
            f"pushes {s.get('pushes_survived')}/{s.get('pushes_total')}\n\n"
            "Check before submitting: `python scripts/export_final_fused.py --check final.pt`, "
            "watch it in the viewer, then copy final.pt / final_weights.pt / deploy.yaml / "
            "agent.yaml / MODEL_CARD.md into submission/ and commit together with the code.\n")
        log(f"FINAL = {tag}: packaged in {dst.relative_to(REPO)}")

    def write_summary(self) -> None:
        L = [f"# Pipeline {self.stamp}", "",
             f"W2 = {self.state.get('W2', '-')}, W3 = {self.state.get('W3', '-')}, "
             f"FINAL = {self.state.get('FINAL', '-')}", "",
             "| exp | phase | iters | ranked | max vx clean | max vx | fell | self-coll | 10 m dash s | CoT top | yaw err | env | checkpoint |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, r in self.state["exps"].items():
            s = r.get("score") or {}
            f = lambda k, fmt="{:.2f}": fmt.format(s[k]) if isinstance(s.get(k), (int, float)) else "-"  # noqa: E731
            env = " ".join(f"{k.replace('XTERRA_', '')}={v}" for k, v in (r.get("env") or {}).items()
                           if k not in NODWELL and k not in NOCLOCK)
            L.append(f"| {tag} | {r.get('phase', '')} | {r.get('iters', '')} | "
                     f"{'yes' if s.get('ranked') else ('no' if s else '')} | {f('max_vx_clean')} | "
                     f"{f('max_vx')} | {s.get('n_fell', '')} | {s.get('n_self_collision', '')} | "
                     f"{f('best_dash_time_s')} | {f('cot_at_top_clean_dash')} | "
                     f"{f('yaw_err_rms_at_speed')} | {env} | `{r.get('ckpt', '')}` |")
        (self.out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    p = Pipeline(ap.parse_args())
    p.run_all()
    log("done. " + str((p.out / "summary.md").relative_to(REPO)))
    print((p.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
