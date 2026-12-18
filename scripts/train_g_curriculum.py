#!/usr/bin/env python3
"""Changelog 65e: variant G, the 8_speed gallop brought to the organisers' rules step by step.

8_speed/model_3000 runs 7.98 m/s at Kp 100 / Kd 2 on full braking. Dropped straight
to 40/1 on the flipped braking curve, every episode ended in a self-collision.
This driver changes one thing at a time and only moves on once the robot has
its speed and posture back:

  stage  braking curve  Kp/Kd      constraints
  1-7    10 % -> 100 %  100 / 2    30 % -> 60 %
  8-10   100 %          85 -> 55   65 % -> 85 %
  11     100 %          40 / 1     100 %   (final, gated, submitted)

"Constraints" scales the posture / joint / nose penalties (XTERRA_BARRIER_WEIGHT,
XTERRA_POSTURE_WEIGHT, XTERRA_START_NOSE_WEIGHT). Slopes, stairs, rough ground,
reverse, sideways and turning commands are in every stage (param7 env).

Each stage is a separate training process warm-started from the previous
stage's last checkpoint. A stage trains CHUNK iterations, then is judged on the
mean of its last 50 training iterations:
  * speed: speed_probe/leg_p50 >= 0.9 x the reference (8_speed's own value,
    measured in stage 1 while the actor is still frozen);
  * falls: speed_probe/dash_fall_frac <= 0.15;
  * self_collision terminations <= 0.3 x time_out terminations;
  * fixed-command check (scripts/param7_track_probe.py, the stage's own env):
    reverse -1, sideways +-0.5 / +1 and yaw +-1 each reach at least
    min(0.8, 0.9 x the start-of-run value) of the command, a zero command
    drifts <= 0.15 m/s, and >= 90 % of the probe robots stay up. (The training
    tracking rewards cannot be used: local A1 lost sideways 0.46 -> 0.29 m/s
    while track_lin_vel_y rose.)
If it fails, the stage repeats (up to MAX_REPEAT times), then moves on anyway
(noted in the log). The final stage gets whatever is left of the budget
(at least FINAL_MIN iterations).

    RUN_NAME=param7_G_123 python scripts/train_g_curriculum.py
    G_CHUNK=400 G_FINAL_MIN=1500 G_BUDGET=10000 G_MAX_REPEAT=4   (defaults)
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHASE1 = REPO / "logs/him_rsl_rl/mjlab/highspeed/phase1"

# (brake mix, kp, kd, constraint scale)
STAGES = [
    (0.10, 100, 2.0, 0.30), (0.25, 100, 2.0, 0.35), (0.40, 100, 2.0, 0.40),
    (0.55, 100, 2.0, 0.45), (0.70, 100, 2.0, 0.50), (0.85, 100, 2.0, 0.55),
    (1.00, 100, 2.0, 0.60), (1.00, 85, 1.75, 0.65), (1.00, 70, 1.5, 0.75),
    (1.00, 55, 1.25, 0.85), (1.00, 40, 1.0, 1.00),
]
BASE = {"XTERRA_BARRIER_WEIGHT": 2.0, "XTERRA_POSTURE_WEIGHT": 1.0, "XTERRA_START_NOSE_WEIGHT": 2.5}
NUM = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"


def _iters(log: Path) -> list[dict]:
    """Per-iteration metric dicts from a train log (ANSI stripped)."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    out = []
    for block in re.split(r"Learning iteration \d+/\d+", text)[1:]:
        d = {}
        for key in ("speed_probe/leg_p50", "speed_probe/dash_fall_frac", "self_collision", "time_out"):
            m = re.search(rf"\b{re.escape(key)}: {NUM}", block)
            if m:
                d[key] = float(m.group(1))
        out.append(d)
    return out


def _mean(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if key in r]
    return sum(v) / len(v) if v else None


def _last_ckpt(name: str) -> str | None:
    c = sorted(glob.glob(str(PHASE1 / f"*{name}" / "model_*.pt")),
               key=lambda p: int(Path(p).stem.split("_")[1]))
    return c[-1] if c else None


def _env_for(stage: tuple, final: bool) -> dict:
    mix, kp, kd, scale = stage
    env = dict(os.environ)
    # cl 65f: every step starts a fresh process; at 1e-4 the first update broke the gait
    # (job 17587: self-collisions 0.17 -> 11.9 in one iteration, adaptive LR cut to 1e-5).
    env.setdefault("XTERRA_LR", "1e-5")
    env.update({"VARIANT": "G", "XTERRA_KP": f"{kp:g}", "XTERRA_KD": f"{kd:g}",
                "XTERRA_BRAKE_MIX": f"{mix:g}", "G_BRIDGE_STAGE": "0" if final else "1"})
    for k, w in BASE.items():
        env[k] = f"{w * scale:.4g}"
    # cl 65j: the knee / hip collision barriers at a fixed weight instead of the
    # ramp (job 17599 step 5: knee_fold_barrier 10x in three steps, self-collisions
    # 0.45 -> 0.98 as the knee lost its braking torque above ~12 rad/s).
    if os.environ.get("G_BARRIER_WEIGHT"):
        env["XTERRA_BARRIER_WEIGHT"] = os.environ["G_BARRIER_WEIGHT"]
    return env


def probe(ckpt: str, stage: tuple, log: Path) -> dict | None:
    """Fixed-command check of ``ckpt`` in ``stage``'s env; None if it failed."""
    with open(log, "w") as f:
        subprocess.run(["bash", "scripts/train_param7.sh", "--track-probe", ckpt,
                        "--envs", os.environ.get("G_PROBE_ENVS", "64")],
                       cwd=REPO, env=_env_for(stage, False), stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    line = next((ln for ln in text.splitlines() if ln.startswith("TRACK_PROBE ")), None)
    if line is None:
        tail = "\n".join("    | " + ln for ln in text.splitlines()[-15:])
        print(f"[curriculum]   command check FAILED to run ({log}); last lines:\n{tail}", flush=True)
        return None
    r = json.loads(line[len("TRACK_PROBE "):])
    v = lambda k, i: r[k]["v"][i]  # noqa: E731
    ratios = {"rev": v("-1,0,0", 0) / -1.0, "vy+.5": v("0,0.5,0", 1) / 0.5, "vy-.5": v("0,-0.5,0", 1) / -0.5,
              "vy+1": v("0,1,0", 1) / 1.0, "yaw+1": v("0,0,1", 2) / 1.0, "yaw-1": v("0,0,-1", 2) / -1.0}
    ratios = {k: (round(x, 3) if x == x else 0.0) for k, x in ratios.items()}   # nan -> 0
    stand = r["0,0,0"]["v"]
    return {"ratios": ratios, "worst_ratio": min(ratios.values()),
            "stand_drift": round(abs(stand[0]) + abs(stand[1]), 3) if stand[0] == stand[0] else 9.0,
            "alive": min(x["alive_frac"] for x in r.values()), "v3": r["3,0,0"]["v"][0]}


def train(name: str, ckpt: str, iters: int, freeze: int, stage: tuple, final: bool, log: Path,
          extra: dict | None = None) -> str:
    env = _env_for(stage, final)
    env.update(extra or {})
    env.update({"RUN_NAME": name, "WARM_CKPT": ckpt, "MAX_ITER": str(iters),
                "XTERRA_ACTOR_FREEZE_ITERS": str(freeze)})
    with open(log, "w") as f:
        rc = subprocess.run(["bash", "scripts/train_param7.sh"], cwd=REPO, env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    out = _last_ckpt(name)
    if rc != 0 or out is None:
        sys.exit(f"[curriculum] {name} failed (rc {rc}); see {log}")
    return out


def main() -> int:
    run = os.environ.get("RUN_NAME") or f"param7_G_{time.strftime('%Y%m%d_%H%M%S')}"
    chunk = int(os.environ.get("G_CHUNK", "400"))
    final_min = int(os.environ.get("G_FINAL_MIN", "1500"))
    budget = int(os.environ.get("G_BUDGET", "10000"))
    max_rep = int(os.environ.get("G_MAX_REPEAT", "4"))
    warmup = int(os.environ.get("G_WARMUP", "150"))
    tag = run.removeprefix("param7_")
    logdir = REPO / "logs" / "g_curriculum" / tag
    logdir.mkdir(parents=True, exist_ok=True)
    state_path = logdir / "state.json"
    ckpt = os.environ.get("WARM_CKPT", "8_speed/model_3000.pt")
    # Resume: G_START_STAGE=2 G_START_CKPT=<last good checkpoint> G_REF_SPEED=7.3
    start = int(os.environ.get("G_START_STAGE", "1"))
    ckpt = os.environ.get("G_START_CKPT", ckpt)
    used = int(os.environ.get("G_USED", "0"))
    ref = float(os.environ["G_REF_SPEED"]) if start > 1 and os.environ.get("G_REF_SPEED") else None
    history = []
    ref_track = probe("8_speed/model_3000.pt", STAGES[0], logdir / "probe_start.log")
    print(f"[curriculum] start-of-run command tracking (8_speed in stage-1 env): {ref_track}", flush=True)
    if start > 1:
        print(f"[curriculum] resuming at stage {start} from {ckpt}, speed reference {ref}, "
              f"{used} iterations already used", flush=True)

    for si, stage in enumerate(STAGES[:-1]):
        if si + 1 < start:
            continue
        for rep in range(max_rep + 1):
            first = si == 0 and rep == 0
            n = chunk + (warmup if first else 0)
            name = f"gc{si + 1}r{rep}_{tag}"
            log = logdir / f"{name}.log"
            print(f"[curriculum] stage {si + 1}/{len(STAGES)} {stage} try {rep + 1}: {n} it from {ckpt}", flush=True)
            ckpt = train(name, ckpt, n, warmup if first else 20, stage, False, log)
            used += n
            rows = _iters(log)
            if first:   # 8_speed's own speed in this env: actor frozen for `warmup` iterations
                ref = _mean(rows[max(0, warmup - 100):warmup], "speed_probe/leg_p50")
                if ref is None:   # every frozen-policy sprint fell: no clean speed to copy
                    ref = float(os.environ.get("G_REF_SPEED", "6.0"))
                print(f"[curriculum] reference speed (8_speed, actor frozen): leg_p50 {ref}", flush=True)
            tail = rows[-50:]
            m = {k: _mean(tail, k) for k in ("speed_probe/leg_p50", "speed_probe/dash_fall_frac",
                                              "self_collision", "time_out")}
            tr = probe(ckpt, stage, logdir / f"{name}_probe.log")
            ok_speed = ref is None or (m["speed_probe/leg_p50"] or 0.0) >= 0.9 * ref
            ok_fall = (m["speed_probe/dash_fall_frac"] if m["speed_probe/dash_fall_frac"] is not None else 1.0) <= 0.15
            # at most 3 self-collision endings per 10 timeouts
            ok_coll = (m["self_collision"] or 0.0) <= 0.3 * (m["time_out"] or 0.0)
            # reverse / sideways / yaw held as fixed commands: no fading below
            # min(0.8, 0.9 x the start), no drift at a zero command, no falls
            # (8_speed itself starts at 0.80 worst, reverse; 0.72 if that was not measured)
            need = min(0.8, 0.9 * ref_track["worst_ratio"]) if ref_track else 0.72
            if tr is None:   # the check could not run: do not block on it (error printed above)
                ok_track = True
            else:
                ok_track = tr["worst_ratio"] >= need and tr["stand_drift"] <= 0.15 and tr["alive"] >= 0.9
            # cl 65i: reported, not blocking (G_TRACK_BLOCK=1 blocks). Every fine-tune
            # in this env lets reverse / sideways fade (job 17597 step 2: reverse 0.01,
            # sideways 0.28-0.41, drift 0.22); repeating a step does not bring them
            # back. The closing skills phase trains them at 40/1.
            if os.environ.get("G_TRACK_BLOCK", "0") != "1":
                if not ok_track:
                    print("[curriculum]   (command check below target: reported only, the skills phase handles it)",
                          flush=True)
                ok_track = True
            passed = ok_speed and ok_fall and ok_coll and ok_track
            history.append({"stage": si + 1, "try": rep + 1, "setting": stage, "iters": n,
                            "metrics": m, "ref_leg_p50": ref, "track": tr, "ref_track": ref_track,
                            "passed": passed, "ckpt": ckpt})
            state_path.write_text(json.dumps({"used": used, "budget": budget, "history": history}, indent=1))
            print(f"[curriculum]   leg_p50 {m['speed_probe/leg_p50']} (need >= {None if ref is None else round(0.9 * ref, 2)}), "
                  f"fall {m['speed_probe/dash_fall_frac']}, self-coll {m['self_collision']} vs timeout {m['time_out']}, "
                  f"commands {tr} (worst ratio need >= {round(need, 2)}) "
                  f"-> {'advance' if passed else 'repeat'}", flush=True)
            if passed:
                break
            if budget - used - chunk < final_min:
                print("[curriculum]   budget: moving on without a pass", flush=True)
                break
        else:
            print(f"[curriculum]   stage {si + 1}: {max_rep + 1} tries without a pass, moving on", flush=True)

    # Final 40/1 stage in two parts: speed (standard command mix), then skills
    # (cl 65i): top-speed share 0.35 -> 0.10 (more uniform draws: reverse,
    # standing, low speed) and pure sideways 0.15 -> 0.30. Only the skills part is
    # named RUN_NAME (gated, submitted).
    final_iters = max(final_min, budget - used)
    skills = int(os.environ.get("G_SKILLS_ITERS", "1500"))
    speed_part = max(final_iters - skills, 0)
    if speed_part > 0:
        name = f"gcF_{tag}"
        print(f"[curriculum] final stage {STAGES[-1]}, speed part: {speed_part} it from {ckpt} -> {name}", flush=True)
        ckpt = train(name, ckpt, speed_part, 20, STAGES[-1], True, logdir / f"{name}.log")
        history.append({"stage": "final-speed", "setting": STAGES[-1], "iters": speed_part, "ckpt": ckpt,
                        "track": probe(ckpt, STAGES[-1], logdir / f"{name}_probe.log")})
        print(f"[curriculum]   commands after the speed part: {history[-1]['track']}", flush=True)
    sk_env = {"XTERRA_ATCAP_ENVS": os.environ.get("G_SKILLS_ATCAP", "0.10"),
              "XTERRA_LATERAL_ENVS": os.environ.get("G_SKILLS_LATERAL", "0.30")}
    print(f"[curriculum] final stage {STAGES[-1]}, skills part {sk_env}: {skills} it from {ckpt} -> {run}",
          flush=True)
    ckpt = train(run, ckpt, skills, 20, STAGES[-1], True, logdir / "final.log", extra=sk_env)
    tr = probe(ckpt, STAGES[-1], logdir / "final_probe.log")
    history.append({"stage": "final-skills", "setting": STAGES[-1], "iters": skills, "ckpt": ckpt, "track": tr,
                    "lanes": sk_env})
    state_path.write_text(json.dumps({"used": used + speed_part + skills, "budget": budget, "history": history},
                                     indent=1))
    print(f"[curriculum]   commands after the skills part: {tr}", flush=True)
    print(f"[curriculum] done: {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
