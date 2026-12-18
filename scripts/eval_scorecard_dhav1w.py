"""README scorecard for one DHAV-1W policy: fell / self-collision / max vx.

The leaderboard in ``README.md`` ranks a policy on three things -- did it fall,
did it self-collide, and the max forward speed it reached -- and a policy is
only RANKED if it neither fell nor self-collided "in any evaluation scenario".
The organisers' scenario list is not published, so this script builds one from
everything else the README says is scored or part of the operating envelope:

  scenario   README source
  ---------  ---------------------------------------------------------------
  stand      "the dash starts from standing" / "command zero, let it settle,
             compare against default_joint_pos"
  dash       "Speed is the main criterion" / "Evaluate the whole command
             range" / "Acceleration off the line is part of your time"
  box        "staying controllable": reverse, lateral and in-place yaw at the
             trained command-box limits (deploy.yaml twist_command)
  yaw        "yaw control at speed"
  push       "lateral push 250 N for 0.1 s" / "push recovery"
  payload    "payload >=10 kg on top; COM shifts +-7 cm in x/y, +14 cm in z"
  friction   "surface friction unknown"
  terrain    "obstacles to ~10 cm, uneven terrain"

Every rollout is graded with the same three checks:

* **fell** -- |pitch| or |roll| reaches 70 deg ("70 deg pitch/roll = fall = run
  over"), or the trunk touches the ground (the training ``base_contact``
  termination). Checked at the physics rate.
* **self-collision** -- any robot-vs-robot contact carrying at least
  ``--self-force-n`` of normal force BEFORE a fall (tumbling after a fall is a
  consequence, not a second finding). The smallest cross-leg / trunk-leg
  clearance is reported too, because the collision primitives are slimmer than
  the real links: a clean run with ~1 cm clearance is a near miss.
* **max vx** -- highest steady-state mean body-frame vx over the ``dash`` runs
  (nominal flat ground, no payload: speed depends on the world it is measured
  on, so the payload / friction runs do not set it). Reported twice: over all
  dash runs (the leaderboard shows the speed even for unranked teams) and over
  clean dash runs only.

Also reported, because the README says they count: cost of transport, yaw
tracking at speed, push recovery time, dash time from standing, and the
standing-pose drift from ``default_joint_pos``.

It reuses the policy loader, controller and ``deploy.yaml`` contract of
``eval_policy_dhav1w.py``, so the policy is replayed exactly as that evaluator
replays it. These are a PROXY for the organisers' scenarios, not a copy.

    python scripts/eval_scorecard_dhav1w.py submission/final.pt
    python scripts/eval_scorecard_dhav1w.py submission/final.pt --only dash push
    XTERRA_EVAL_LEG_BRAKE=flipq python scripts/eval_scorecard_dhav1w.py submission/final.pt --stress
    python scripts/eval_scorecard_dhav1w.py logs/.../model_4000.pt --viewer

Writes ``scorecard.md``, ``scorecard.json`` and ``scenarios.csv`` under
``analysis/scorecard/<run>/<checkpoint>/`` (or ``--out``). Exit code is 0 when
the policy would be ranked (no fall, no self-collision), 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402
from _scene_load import PAYLOAD_BODY, load_model  # noqa: E402

G = 9.81

# ---- README numbers -------------------------------------------------------- #
FALL_TILT_DEG = 70.0        # "70 deg pitch/roll = fall = run over"
PUSH_FORCE_N = 250.0        # "lateral push 250 N for 0.1 s"
PUSH_DUR_S = 0.1
PAYLOAD_KG = 10.0           # "payload >=10 kg on top"
PAYLOAD_COM_XY = 0.07       # "COM shifts +-7 cm in x/y"
PAYLOAD_COM_Z = 0.14        # "+14 cm in z"
OBSTACLE_M = 0.10           # "obstacles to ~10 cm, uneven terrain"
# Leaderboard reference rows from the 2026-11-29 organiser README.
LEADERBOARD_REF = (("IIT_8511 (2026-11-29)", 8.48), ("xTerra baseline (2026-11-29)", 5.37))

SCENARIOS = ("stand", "dash", "box", "yaw", "push", "payload", "friction", "terrain",
             "org_flat", "org_terrain")
# Changelog 59: the organisers' own batteries (scripts/eval_hs_dhav1w.sh of the
# challenge repo), graded here with the same fall / self-collision referee:
#   org_flat     flat pass: forward x10, lateral x7, yaw x9, pose x15 (41)
#   org_terrain  TERRAIN=1 pass on flat / uneven (6 cm) / stairs (8 cm):
#                forward x7, lateral x5, yaw x5 per terrain (51), each command
#                spawned facing into the terrain feature (their auto-yaw).
# Together with the 41 README cases above: 133 cases.
ORG_FLAT_VX = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
ORG_FLAT_VY = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
ORG_FLAT_WZ = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
ORG_TERRAINS = (("flat", "flat"), ("uneven 6 cm", "uneven:0.06"), ("stairs 8 cm", "stairs:0.08"))
ORG_TERRAIN_VX = (-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
ORG_TERRAIN_VY = (-1.0, -0.5, 0.0, 0.5, 1.0)
ORG_TERRAIN_WZ = (-1.5, -0.5, 0.0, 0.5, 1.5)


# --------------------------------------------------------------------------- #
# Physics-rate referee. Passed to ev.rollout() as its ``probe``: the rollout
# calls read() after every mj_step, which is exactly the hook needed to watch
# for falls / self-contact and to apply the push, without touching the rollout.
# --------------------------------------------------------------------------- #
@dataclass
class Push:
    force_n: float          # signed, along the base's +y (left) axis
    start_s: float
    dur_s: float = PUSH_DUR_S


class Referee:
    def __init__(self, model, base_id: int, self_force_n: float,
                 push: Push | None = None) -> None:
        self._grf = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
        self._self = SelfContactProbe(model)
        self.n = self._grf.n
        self.base_id = base_id
        self.self_force_n = float(self_force_n)
        self.push = push
        self._robot_geom = np.asarray(model.geom_bodyid) != 0
        self._trunk_geom = np.asarray(model.geom_bodyid) == base_id
        self._names = self._self._names
        self._f6 = np.zeros(6)
        self._t0 = None

        self.fall_t = None          # sim time of the first fall, None = upright
        self.fall_reason = ""
        self.max_pitch_deg = 0.0
        self.max_roll_deg = 0.0
        self.self_first_t = None
        self.self_force_max = 0.0
        self.self_pairs: dict[str, int] = {}
        self.min_clearance = float("inf")
        # 2026-12-03: track for height above the ground (ray straight down, robot geoms
        # skipped) and position / heading for drift. Sampled every 5th physics step.
        self.track: list[tuple] = []        # (t, x, y, yaw, h_above_ground)
        self._n_read = 0
        self._ray_geom = np.zeros(1, dtype=np.int32)

    def _ground_height_below(self, model, data, p) -> float:
        """Height of the base above the first NON-robot surface straight below it."""
        pnt = np.array(p, dtype=np.float64)
        down = np.array([0.0, 0.0, -1.0])
        travelled = 0.0
        for _ in range(8):
            d = mujoco.mj_ray(model, data, pnt, down, None, 1, -1, self._ray_geom)
            g = int(self._ray_geom[0])
            if g < 0 or d < 0:
                return float("nan")
            travelled += d
            if not self._robot_geom[g]:
                return travelled
            pnt = pnt + down * (d + 1e-4)    # hit our own leg / wheel: continue below it
            travelled += 1e-4
        return float("nan")

    def _fall(self, t: float, reason: str) -> None:
        if self.fall_t is None:
            self.fall_t, self.fall_reason = t, reason

    def read(self, model, data):
        if self._t0 is None:
            self._t0 = float(data.time)
        t = float(data.time) - self._t0
        out = self._grf.read(model, data)
        n_touch, _, clearance = self._self.read(model, data)
        # mj_geomDistance can return a spurious 0 for cylinder pairs (the two
        # front wheels, 30 cm apart). The collision pipeline is the authority:
        # a non-positive distance with no robot-robot contact is not a reading.
        if clearance <= 0.0 and n_touch == 0:
            clearance = float("inf")

        # Tilt in the training convention: pitch = asin(gx), roll =
        # atan2(-gy, -gz) of gravity projected into the base frame.
        rot = data.xmat[self.base_id].reshape(3, 3)
        gx, gy, gz = -rot[2, 0], -rot[2, 1], -rot[2, 2]
        pitch = abs(math.degrees(math.asin(max(-1.0, min(1.0, gx)))))
        roll = abs(math.degrees(math.atan2(-gy, -gz)))

        self._n_read += 1
        if self.fall_t is None and self._n_read % 5 == 1:
            bp = data.xpos[self.base_id]
            self.track.append((t, float(bp[0]), float(bp[1]), math.atan2(rot[1, 0], rot[0, 0]),
                               self._ground_height_below(model, data, bp)))

        if self.fall_t is None:
            self.max_pitch_deg = max(self.max_pitch_deg, pitch)
            self.max_roll_deg = max(self.max_roll_deg, roll)
            self.min_clearance = min(self.min_clearance, clearance)
            if pitch >= FALL_TILT_DEG or roll >= FALL_TILT_DEG:
                self._fall(t, f"tilt {max(pitch, roll):.0f} deg")

        if self.fall_t is None:
            for ci in range(data.ncon):
                con = data.contact[ci]
                r1, r2 = self._robot_geom[con.geom1], self._robot_geom[con.geom2]
                if r1 and r2:
                    mujoco.mj_contactForce(model, data, ci, self._f6)
                    f = abs(float(self._f6[0]))
                    if f < self.self_force_n:
                        continue
                    self.self_force_max = max(self.self_force_max, f)
                    key = " | ".join(sorted((self._names[con.geom1],
                                             self._names[con.geom2])))
                    self.self_pairs[key] = self.self_pairs.get(key, 0) + 1
                    if self.self_first_t is None:
                        self.self_first_t = t
                elif self._trunk_geom[con.geom1] or self._trunk_geom[con.geom2]:
                    mujoco.mj_contactForce(model, data, ci, self._f6)
                    if abs(float(self._f6[0])) >= 1.0:
                        self._fall(t, "trunk hit the ground")

        # Push: a force along the base's own lateral axis, kept horizontal, set
        # here so it acts over the following physics steps.
        if self.push is not None:
            on = self.push.start_s <= t < self.push.start_s + self.push.dur_s
            data.xfrc_applied[self.base_id, :] = 0.0
            if on:
                y = np.array([rot[0, 1], rot[1, 1], 0.0])
                y /= max(np.linalg.norm(y), 1e-9)
                data.xfrc_applied[self.base_id, :3] = self.push.force_n * y
        return out

    @property
    def self_collided(self) -> bool:
        return self.self_first_t is not None


# --------------------------------------------------------------------------- #
# Scenario table.
# --------------------------------------------------------------------------- #
@dataclass
class Case:
    scenario: str
    name: str
    cmd: tuple
    duration: float
    terrain: str = "flat"                 # scene token for _scene_builder
    payload: tuple | None = None          # (kg, com_x, com_y, com_z)
    friction: float | None = None         # wheel + ground sliding friction
    push: Push | None = None
    counts_for_speed: bool = False
    extra: dict = field(default_factory=dict)
    pose: tuple | None = None             # base-pose command override (org_flat pose axis)
    auto_yaw: bool = False                # public sweep heading, -atan2(vy, vx)
    cmd_changes: tuple = ()
    motor_scale: float = 1.0
    measure_100m: bool = False


def stress_cases(top: float, cruise: float, wz_hi: float) -> list[Case]:
    """Probe changes in command and perturbation timing on the existing robot."""
    sprint = (top, 0.0, 0.0)
    stopped = (0.0, 0.0, 0.0)
    wz = min(wz_hi, 0.30 * G / top)
    cases = [
        Case("stress", "100 m dash", sprint, 24.0, measure_100m=True),
        Case("stress", "100 m dash, motors x0.85", sprint, 24.0, motor_scale=0.85,
             measure_100m=True),
        Case("stress", "sprint to stop", sprint, 12.0, cmd_changes=((5.0, stopped),)),
        Case("stress", "sprint to stop, low grip", sprint, 12.0, friction=0.4,
             cmd_changes=((5.0, stopped),)),
        Case("stress", "sprint to stop, loaded and derated", sprint, 12.0,
             payload=(PAYLOAD_KG, PAYLOAD_COM_XY, 0.0, PAYLOAD_COM_Z),
             motor_scale=0.85, cmd_changes=((5.0, stopped),)),
        Case("stress", "cruise to sprint to stop", (cruise, 0.0, 0.0), 14.0,
             cmd_changes=((3.0, sprint), (8.0, stopped))),
    ]
    for side in (-1.0, 1.0):
        turn = (top, 0.0, side * wz)
        cases.append(Case("stress", f"turn {side * wz:+.2f} after sprint", sprint, 12.0,
                          cmd_changes=((4.0, turn), (8.0, sprint))))
        for delay in (0.0, 0.06, 0.12, 0.18):
            push = Push(side * PUSH_FORCE_N, 4.0 + delay)
            cases.append(Case("stress", f"push {push.force_n:+g} N at {push.start_s:.2f} s",
                              sprint, 9.0, push=push))
        for mu in (0.4, 1.2):
            payload = (PAYLOAD_KG, side * PAYLOAD_COM_XY, -side * PAYLOAD_COM_XY, PAYLOAD_COM_Z)
            cases.append(Case("stress", f"loaded mu {mu:g}, push {side * PUSH_FORCE_N:+g} N",
                              sprint, 10.0, friction=mu, payload=payload, motor_scale=0.85,
                              push=Push(side * PUSH_FORCE_N, 4.0)))
    return cases


def long_slope_cases() -> list[Case]:
    """Local replays of the reported mid-speed and late-climb failures."""
    cases = []
    for grade in (15, 25):
        terrain = f"slope:{grade}"
        for speed in (4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 9.5):
            cases.append(Case("long_slope", f"{grade} deg uphill vx {speed:g}",
                              (speed, 0., 0.), 20., terrain=terrain))
        cases.append(Case("long_slope", f"{grade} deg reverse uphill", (-1., 0., 0.),
                          20., terrain=terrain, auto_yaw=True))
        for yaw in (-1., 1.):
            cases.append(Case("long_slope", f"{grade} deg uphill then yaw {yaw:+g}",
                              (2.5, 0., 0.), 20., terrain=terrain,
                              cmd_changes=((8., (0., 0., yaw)),)))
    return cases


def _speed_ladder(vmax: float) -> list[float]:
    """1, 2, ... m/s up to and including the trained forward limit."""
    vals = [float(v) for v in range(1, int(math.floor(vmax + 1e-9)) + 1)]
    if not vals or vmax - vals[-1] > 1e-6:
        vals.append(float(vmax))
    return vals


def build_cases(args, box: dict, pose_meta: dict | None = None) -> list[Case]:
    vx_lo, vx_hi = box["lin_vel_x"]
    vy_hi = box["lin_vel_y"][1]
    wz_hi = box["ang_vel_z"][1]
    dash = args.dash_vx or _speed_ladder(vx_hi)
    top = max(dash)
    cruise = args.cruise_vx if args.cruise_vx is not None else round(0.5 * top, 2)
    d = args.duration if args.duration is not None else 8.0
    cases: list[Case] = []

    cases.append(Case("stand", "zero command", (0.0, 0.0, 0.0), 5.0))

    for v in dash:
        cases.append(Case("dash", f"vx {v:g}", (v, 0.0, 0.0), d, counts_for_speed=True))

    if vx_lo < 0:
        cases.append(Case("box", f"reverse vx {vx_lo:g}", (vx_lo, 0.0, 0.0), d))
    for s in (1.0, -1.0):
        cases.append(Case("box", f"lateral vy {s * vy_hi:+g}", (0.0, s * vy_hi, 0.0), d))
        cases.append(Case("box", f"spin wz {s * wz_hi:+g}", (0.0, 0.0, s * wz_hi), d))

    # Yaw at speed. The command is capped the way training caps it
    # (|vx * wz| <= 0.30 g) so the policy is not graded on a turn it was never
    # asked to make.
    for v in sorted({cruise, top}):
        wz = min(wz_hi, 0.30 * G / max(v, 1e-6))
        for s in (1.0, -1.0):
            cases.append(Case("yaw", f"vx {v:g} wz {s * wz:+.2f}", (v, 0.0, s * wz), d))

    for label, v in (("standing", 0.0), (f"vx {cruise:g}", cruise), (f"vx {top:g}", top)):
        for s, side in ((1.0, "from right"), (-1.0, "from left")):
            cases.append(Case(
                "push", f"{label}, {PUSH_FORCE_N:g} N {side}", (v, 0.0, 0.0), d,
                push=Push(s * PUSH_FORCE_N, start_s=args.push_at)))

    z = PAYLOAD_COM_Z
    for cx, cy in ((0.0, 0.0), (PAYLOAD_COM_XY, PAYLOAD_COM_XY),
                   (-PAYLOAD_COM_XY, -PAYLOAD_COM_XY)):
        for v in sorted({0.0, cruise, top}):
            cases.append(Case(
                "payload", f"{PAYLOAD_KG:g} kg com({cx * 100:+.0f},{cy * 100:+.0f},"
                f"{z * 100:+.0f}) cm, vx {v:g}", (v, 0.0, 0.0), d,
                payload=(PAYLOAD_KG, cx, cy, z)))

    for mu in args.friction:
        for v in sorted({cruise, top}):
            cases.append(Case("friction", f"mu {mu:g}, vx {v:g}", (v, 0.0, 0.0), d,
                              friction=mu))

    # The bump field is bounded (about +-7.7 m), so speed x time stays inside it.
    for v in args.terrain_vx:
        t = min(d, 7.0 / max(v, 1e-6))
        cases.append(Case("terrain", f"{OBSTACLE_M * 100:g} cm bumps, vx {v:g}",
                          (v, 0.0, 0.0), t, terrain=f"uneven:{OBSTACLE_M}"))

    # cl 59: the organisers' flat pass.
    for v in ORG_FLAT_VX:
        cases.append(Case("org_flat", f"forward vx {v:+g}", (v, 0.0, 0.0), d, auto_yaw=True))
    for v in ORG_FLAT_VY:
        cases.append(Case("org_flat", f"lateral vy {v:+g}", (0.0, v, 0.0), d, auto_yaw=True))
    for v in ORG_FLAT_WZ:
        cases.append(Case("org_flat", f"yaw wz {v:+g}", (0.0, 0.0, v), d))
    if pose_meta:
        for axis, rng_key, k in (("height", "height_range", 0), ("pitch", "pitch_range", 1),
                                 ("roll", "roll_range", 2)):
            lo, hi = pose_meta[rng_key]
            for v in sorted({round(x, 6) for x in (lo, lo / 2, 0.0, hi / 2, hi)}):
                pose = [0.0, 0.0, 0.0]
                pose[k] = v
                cases.append(Case("org_flat", f"pose {axis} {v:+.3g}", (0.0, 0.0, 0.0), d,
                                  pose=tuple(pose)))

    # cl 59: the organisers' terrain pass (TERRAIN=1).
    terrain_duration = args.duration if args.duration is not None else 6.0
    for tname, token in ORG_TERRAINS:
        for v in ORG_TERRAIN_VX:
            cases.append(Case("org_terrain", f"{tname}, forward vx {v:+g}", (v, 0.0, 0.0), terrain_duration,
                              terrain=token, auto_yaw=True))
        for v in ORG_TERRAIN_VY:
            cases.append(Case("org_terrain", f"{tname}, lateral vy {v:+g}", (0.0, v, 0.0), terrain_duration,
                              terrain=token, auto_yaw=True))
        for v in ORG_TERRAIN_WZ:
            cases.append(Case("org_terrain", f"{tname}, yaw wz {v:+g}", (0.0, 0.0, v), terrain_duration,
                              terrain=token, auto_yaw=True))

    if "stress" in args.only and top > 0:
        cases.extend(stress_cases(top, cruise, wz_hi))
    if "long_slope" in args.only:
        cases.extend(long_slope_cases())
    return [c for c in cases if c.scenario in args.only]


# --------------------------------------------------------------------------- #
# World construction (cached per terrain/payload) and per-case tweaks.
# --------------------------------------------------------------------------- #
class Worlds:
    def __init__(self) -> None:
        self._cache: dict = {}

    def get(self, case: Case):
        key = (case.terrain, case.payload)
        if key not in self._cache:
            path = scenebuild.resolve_scene(case.terrain)
            if case.payload:
                kg, cx, cy, cz = case.payload
                model = load_model(str(path), kg, cz)
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY)
                # load_model only places the payload in z; shift it in x/y too.
                model.body_pos[bid] = (cx, cy, cz)
                mujoco.mj_setConst(model, mujoco.MjData(model))
            else:
                model = load_model(str(path))
            data = mujoco.MjData(model)
            self._cache[key] = (model, data, ev.index_model(model),
                                model.geom_friction.copy())
        return self._cache[key]


def set_friction(model, base_friction, mu: float | None) -> None:
    """Sliding friction of the wheels and of every ground geom, or restore."""
    model.geom_friction[:] = base_friction
    if mu is None:
        return
    wheels = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
              for n in drv.FOOT_GEOM_NAMES]
    ground = np.flatnonzero(np.asarray(model.geom_bodyid) == 0)
    for g in list(wheels) + list(ground):
        model.geom_friction[g][0] = mu


# --------------------------------------------------------------------------- #
# Reduction of one rollout to a row.
# --------------------------------------------------------------------------- #
def _moving_max(x: np.ndarray, n: int) -> float:
    if len(x) < n or n < 1:
        return float(x.max()) if len(x) else float("nan")
    return float(np.convolve(x, np.ones(n) / n, mode="valid").max())


def reduce_case(case: Case, log: dict, ref: Referee, mass: float, policy_dt: float,
                transient: float, dash_m: float) -> dict:
    t = log["t"] - log["t"][0]
    alive = t < (ref.fall_t if ref.fall_t is not None else np.inf)
    ss = alive & (t >= min(transient, 0.5 * case.duration))
    if case.push is not None:
        # Steady state is what the policy holds BEFORE the push.
        ss &= t < case.push.start_s
    cx, cy, cw = case.cmd
    vx, vy, wz = log["vx"], log["vy"], log["yaw"]
    cmd_vx, cmd_vy, cmd_wz = log["commands"].T

    row = {
        "scenario": case.scenario, "case": case.name,
        "cmd_vx": cx, "cmd_vy": cy, "cmd_wz": cw,
        "fell": ref.fall_t is not None,
        "fall_t": ref.fall_t if ref.fall_t is not None else float("nan"),
        "fall_reason": ref.fall_reason,
        "self_collision": ref.self_collided,
        "self_first_t": (ref.self_first_t if ref.self_collided else float("nan")),
        "self_force_max_n": ref.self_force_max,
        "self_pairs": "; ".join(
            f"{k} x{v}" for k, v in sorted(ref.self_pairs.items(),
                                           key=lambda kv: -kv[1])[:3]),
        "min_clearance_m": ref.min_clearance,
        "max_pitch_deg": ref.max_pitch_deg, "max_roll_deg": ref.max_roll_deg,
        "motor_scale": case.motor_scale,
        "friction": case.friction,
        "payload": case.payload,
        "push_at_s": case.push.start_s if case.push else None,
        "command_changes": case.cmd_changes,
    }
    nan = float("nan")
    if ss.sum() >= 3:
        speed = np.hypot(vx[ss], vy[ss]).mean()
        row.update(
            vx_mean=float(vx[ss].mean()), vy_mean=float(vy[ss].mean()),
            wz_mean=float(wz[ss].mean()),
            vx_err_rms=float(np.sqrt(np.mean((vx[ss] - cmd_vx[ss]) ** 2))),
            vy_err_rms=float(np.sqrt(np.mean((vy[ss] - cmd_vy[ss]) ** 2))),
            wz_err_rms=float(np.sqrt(np.mean((wz[ss] - cmd_wz[ss]) ** 2))),
            cot=(float(log["power"][ss].mean() / (mass * G * speed))
                 if speed > 0.05 else nan),
            height_mean=float(log["pz"][ss].mean()),
        )
    else:
        row.update(vx_mean=nan, vy_mean=nan, wz_mean=nan, vx_err_rms=nan,
                   vy_err_rms=nan, wz_err_rms=nan, cot=nan, height_mean=nan)
    # 2026-12-03: height above the ground (min / mean / max) and drift, from the referee's
    # track while upright, skipping the first 0.5 s (drop-in from the spawn height).
    tr = np.asarray(ref.track, dtype=np.float64).reshape(-1, 5)
    keep = tr[:, 0] >= 0.5 if len(tr) else np.zeros(0, dtype=bool)
    h = tr[keep, 4] if len(tr) else np.zeros(0)
    h = h[np.isfinite(h)]
    row.update(h_min_m=float(h.min()) if len(h) else nan, h_mean_m=float(h.mean()) if len(h) else nan,
               h_max_m=float(h.max()) if len(h) else nan)
    if len(tr) >= 2:
        x0, y0, psi0 = tr[0, 1], tr[0, 2], tr[0, 3]
        dx, dy = tr[-1, 1] - x0, tr[-1, 2] - y0
        fwd = math.cos(psi0) * dx + math.sin(psi0) * dy       # in the robot's starting frame
        lat = -math.sin(psi0) * dx + math.cos(psi0) * dy
        turn = float(np.unwrap(tr[:, 3])[-1] - tr[0, 3])
        # commanded turn over the same (upright) time, from the logged commands
        tl = log["t"] - log["t"][0]
        upto = tl <= tr[-1, 0]
        dtl = np.diff(tl, prepend=tl[0])
        cmd_turn = float(np.sum(cmd_wz[upto] * dtl[upto]))
        straight = bool(np.all(np.abs(log["commands"][upto][:, 1:]) < 1e-6))
        row.update(fwd_m=float(fwd), lat_m=float(lat),
                   lat_drift_m=float(lat) if straight else nan,
                   heading_change_deg=float(np.degrees(turn)),
                   heading_drift_deg=float(np.degrees(turn - cmd_turn)),
                   upright_s=float(tr[-1, 0]))
    else:
        row.update(fwd_m=nan, lat_m=nan, lat_drift_m=nan, heading_change_deg=nan,
                   heading_drift_deg=nan, upright_s=nan)
    # Peak: best 0.5 s average while upright, so one noisy tick cannot set it.
    row["vx_peak"] = _moving_max(vx[alive], int(round(0.5 / policy_dt))) if alive.any() else nan
    if case.scenario == "dash" and cx >= 4.5:
        launch = alive & (t <= 3.5)
        row["launch_nose_down_deg"] = (
            float(np.degrees(np.arcsin(log["gx"][launch].clip(0., 1.))).max()) if launch.any() else nan
        )
        row["max_lateral_drift_m"] = float(np.abs(log["py"][alive] - log["py"][0]).max()) if alive.any() else nan
    if case.scenario == "long_slope" and case.cmd_changes:
        change_t, last_cmd = case.cmd_changes[-1]
        turning = alive & (t >= change_t + 1.)
        row["slope_yaw_target"] = last_cmd[2]
        row["slope_yaw_mean"] = float(wz[turning].mean()) if turning.any() else nan

    # Dash time from standing: first time the base is dash_m down-range.
    row["dash_time_s"] = nan
    if case.scenario == "dash":
        prog = log["px"] - log["px"][0]
        hit = np.flatnonzero((prog >= dash_m) & alive)
        if len(hit):
            row["dash_time_s"] = float(t[hit[0]])
    row["time_to_100m_s"] = nan
    if case.measure_100m:
        hit = np.flatnonzero(((log["px"] - log["px"][0]) >= 100.0) & alive)
        if len(hit):
            row["time_to_100m_s"] = float(t[hit[0]])
    row["stop_residual_speed_mps"] = nan
    if case.cmd_changes and case.cmd_changes[-1][1] == (0.0, 0.0, 0.0) and not row["fell"]:
        final_second = t >= t[-1] - 1.0
        row["stop_residual_speed_mps"] = float(np.hypot(vx[final_second], vy[final_second]).mean())

    # Push recovery: time after the push ends until the planar velocity is back
    # within 0.3 m/s (and yaw rate within 0.5 rad/s) of what the policy was
    # holding BEFORE the push, and STAYS there. Measured against the pre-push
    # state, not the command, so a tracking offset is not read as "never
    # recovered".
    row["push_recover_s"] = nan
    row["push_peak_vy"] = nan
    if case.push is not None:
        end = case.push.start_s + case.push.dur_s
        after = t >= case.push.start_s
        row["push_peak_vy"] = float(np.abs(vy[after & alive]).max()) if (after & alive).any() else nan
        if ref.fall_t is None:
            bx, by, bw = ((row["vx_mean"], row["vy_mean"], row["wz_mean"])
                          if math.isfinite(row["vx_mean"]) else (cx, cy, cw))
            bad = (np.hypot(vx - bx, vy - by) > 0.3) | (np.abs(wz - bw) > 0.5)
            bad_after = np.flatnonzero(bad & (t >= end))
            if not len(bad_after):
                row["push_recover_s"] = 0.0
            elif bad_after[-1] < len(t) - int(round(0.5 / policy_dt)):
                row["push_recover_s"] = float(t[bad_after[-1]] - end)
            # else: still disturbed at the end of the rollout -> NaN
    return row


def standing_drift(model, data, idx, rt) -> dict:
    """Settled joint pose vs default_joint_pos (legs only) after the stand case."""
    q = np.array([data.qpos[i] for i in idx.qpos_idx])
    legs = ev.LEG_COLS
    err = q[legs] - np.asarray(rt.default_joint_pos)[legs]
    worst = int(np.argmax(np.abs(err)))
    out = {
        "joint_err_max_rad": float(np.abs(err).max()),
        "joint_err_rms_rad": float(np.sqrt(np.mean(err ** 2))),
        "joint_err_worst": drv.POLICY_JOINT_NAMES[legs[worst]],
        "base_height_m": float(data.xpos[idx.base_id][2]),
    }
    nominal = (rt.pose_meta or {}).get("nominal_height")
    if nominal is not None:
        out["nominal_height_m"] = float(nominal)
        out["height_err_m"] = out["base_height_m"] - float(nominal)
    return out


# --------------------------------------------------------------------------- #
# Submission-contract preflight (README section 1). Warnings, not failures.
# --------------------------------------------------------------------------- #
def contract_notes(policy: Path, rt, deploy_cfg: dict) -> list[str]:
    notes = []
    folder = policy.parent
    if policy.name == "final.pt" or folder.name == "submission":
        for f in ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml",
                  "MODEL_CARD.md"):
            if not (folder / f).exists():
                notes.append(f"MISSING {folder.name}/{f} -- the README lists it as "
                             "part of the submission folder")
        if policy.name == "final.pt" and rt.kind != "jit":
            notes.append("final.pt did not load as TorchScript -- the README "
                         "requires TorchScript (scripts/export_final.py)")
    act = (deploy_cfg or {}).get("actuator") or {}
    vlim = act.get("velocity_limit")
    if vlim:
        names = drv.POLICY_JOINT_NAMES
        uniq = {}
        for n, v in zip(names, vlim):
            uniq.setdefault(n.split("_", 1)[1], set()).add(float(v))
        notes.append("deploy.yaml velocity limits (rad/s) -- confirm these are what "
                     "you trained against: "
                     + ", ".join(f"{k} {'/'.join(f'{x:g}' for x in sorted(v))}"
                                 for k, v in uniq.items()))
    return notes


# --------------------------------------------------------------------------- #
# Report.
# --------------------------------------------------------------------------- #
def _yn(b: bool) -> str:
    return "yes" if b else "no"


def _f(v, fmt=".2f") -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, fmt)


def build_summary(rows: list[dict], stand: dict | None) -> dict:
    fell = [r for r in rows if r["fell"]]
    selfc = [r for r in rows if r["self_collision"]]
    speed_rows = [r for r in rows if r["counts_for_speed"] and math.isfinite(r["vx_mean"])]
    clean = [r for r in speed_rows if not r["fell"] and not r["self_collision"]]

    def best(rs, key):
        return max(rs, key=lambda r: r[key]) if rs else None

    b_any, b_clean = best(speed_rows, "vx_mean"), best(clean, "vx_mean")
    dash_clean = [r for r in clean if r["scenario"] == "dash"]
    dash_times = [r["dash_time_s"] for r in dash_clean if math.isfinite(r["dash_time_s"])]
    cots = [r["cot"] for r in dash_clean if math.isfinite(r["cot"])]
    yaw = [r["wz_err_rms"] for r in rows if r["scenario"] == "yaw"
           and not r["fell"] and math.isfinite(r["wz_err_rms"])]
    pushes = [r for r in rows if r["scenario"] == "push"]
    rec = [r["push_recover_s"] for r in pushes if math.isfinite(r["push_recover_s"])]
    clear = [r["min_clearance_m"] for r in rows if math.isfinite(r["min_clearance_m"])]
    return {
        "ranked": not fell and not selfc,
        "fell": bool(fell), "self_collision": bool(selfc),
        "n_cases": len(rows), "n_fell": len(fell), "n_self_collision": len(selfc),
        "max_vx": b_any["vx_mean"] if b_any else float("nan"),
        "max_vx_case": f"{b_any['scenario']}: {b_any['case']}" if b_any else "",
        "max_vx_clean": b_clean["vx_mean"] if b_clean else float("nan"),
        "max_vx_clean_case": f"{b_clean['scenario']}: {b_clean['case']}" if b_clean else "",
        "best_dash_time_s": min(dash_times) if dash_times else float("nan"),
        "cot_at_top_clean_dash": (best(dash_clean, "vx_mean") or {}).get("cot", float("nan")),
        "cot_min": min(cots) if cots else float("nan"),
        "yaw_err_rms_at_speed": max(yaw) if yaw else float("nan"),
        "pushes_survived": sum(not r["fell"] for r in pushes),
        "pushes_total": len(pushes),
        "push_recover_worst_s": max(rec) if rec else float("nan"),
        "min_clearance_m": min(clear) if clear else float("nan"),
        "standing": stand,
    }


def write_markdown(path: Path, label: str, summ: dict, rows: list[dict],
                   notes: list[str], args, leg_brake: str) -> None:
    L = [f"# README scorecard -- {label}", ""]
    L += ["| Fell | Self-collision | Max vx (m/s) | Verdict |",
          "| :-: | :-: | --: | :-- |",
          f"| {_yn(summ['fell'])} | {_yn(summ['self_collision'])} | "
          f"{_f(summ['max_vx'])} | {'RANKED' if summ['ranked'] else 'NOT RANKED'} |", ""]
    L.append(f"- Max vx over all dash runs: **{_f(summ['max_vx'])} m/s** "
             f"({summ['max_vx_case']})")
    L.append(f"- Max vx over clean dash runs only: **{_f(summ['max_vx_clean'])} m/s** "
             f"({summ['max_vx_clean_case']})")
    for name, v in LEADERBOARD_REF:
        L.append(f"- README leaderboard, {name}: {v:.2f} m/s")
    L.append(f"- Cases: {summ['n_cases']} run, {summ['n_fell']} fell, "
             f"{summ['n_self_collision']} self-collided")
    L.append(f"- Leg braking law: `{leg_brake}`")
    L.append(f"- Smallest leg/trunk clearance while upright: "
             f"{_f(summ['min_clearance_m'] * 100, '.1f')} cm"
             + (" (0.1 m = never close)" if summ["min_clearance_m"] >= 0.0999 else ""))
    L += ["", "## Other scored criteria", ""]
    L.append(f"- Dash from standing, best time to {args.dash_m:g} m: "
             f"{_f(summ['best_dash_time_s'])} s")
    L.append(f"- Cost of transport: {_f(summ['cot_at_top_clean_dash'])} at the fastest "
             f"clean dash, {_f(summ['cot_min'])} at best")
    L.append(f"- Yaw control at speed, worst yaw-rate RMS error: "
             f"{_f(summ['yaw_err_rms_at_speed'])} rad/s")
    L.append(f"- Push recovery ({PUSH_FORCE_N:g} N x {PUSH_DUR_S:g} s): "
             f"{summ['pushes_survived']}/{summ['pushes_total']} survived, worst "
             f"recovery {_f(summ['push_recover_worst_s'])} s")
    st = summ.get("standing")
    if st:
        L.append(f"- Standing pose at zero command: worst joint off default by "
                 f"{st['joint_err_max_rad']:.3f} rad ({st['joint_err_worst']}), base at "
                 f"{st['base_height_m']:.3f} m"
                 + (f" vs nominal {st['nominal_height_m']:.3f} m" if "nominal_height_m" in st else ""))
    if notes:
        L += ["", "## Submission contract", ""] + [f"- {n}" for n in notes]

    L += ["", "## Per case", "",
          "| Scenario | Case | Fell | Self-coll. | vx mean | vx peak | CoT | "
          "max tilt | clearance cm | Notes |",
          "| :-- | :-- | :-: | :-: | --: | --: | --: | --: | --: | :-- |"]
    for r in rows:
        note = []
        if r["fell"]:
            note.append(f"fell at {r['fall_t']:.2f} s ({r['fall_reason']})")
        if r["self_collision"]:
            pairs = r["self_pairs"].replace("|", r"\|")
            note.append(f"self-contact from {r['self_first_t']:.2f} s, "
                        f"{r['self_force_max_n']:.0f} N: {pairs}")
        if math.isfinite(r["dash_time_s"]):
            note.append(f"{args.dash_m:g} m in {r['dash_time_s']:.2f} s")
        if math.isfinite(r["time_to_100m_s"]):
            note.append(f"100 m in {r['time_to_100m_s']:.2f} s")
        if math.isfinite(r["stop_residual_speed_mps"]):
            note.append(f"final stop speed {r['stop_residual_speed_mps']:.2f} m/s")
        if r["push_at_s"] is not None and not r["fell"]:
            note.append(f"recovered in {_f(r['push_recover_s'])} s, "
                        f"peak |vy| {_f(r['push_peak_vy'])}")
        if r["scenario"] in ("yaw", "box") and abs(r["cmd_wz"]) > 0:
            note.append(f"wz {_f(r['wz_mean'])} for {r['cmd_wz']:+.2f}")
        if r["scenario"] == "box" and abs(r["cmd_vy"]) > 0:
            note.append(f"vy {_f(r['vy_mean'])} for {r['cmd_vy']:+.2f}")
        if "launch_nose_down_deg" in r:
            note.append(f"launch nose-down {_f(r['launch_nose_down_deg'])} deg, "
                        f"lateral drift {_f(r['max_lateral_drift_m'])} m")
        if "slope_yaw_mean" in r:
            note.append(f"slope wz {_f(r['slope_yaw_mean'])} for {r['slope_yaw_target']:+.2f}")
        L.append(
            f"| {r['scenario']} | {r['case']} | {_yn(r['fell'])} | "
            f"{_yn(r['self_collision'])} | {_f(r['vx_mean'])} | {_f(r['vx_peak'])} | "
            f"{_f(r['cot'])} | {max(r['max_pitch_deg'], r['max_roll_deg']):.0f} | "
            f"{_f(r['min_clearance_m'] * 100, '.1f')} | {'; '.join(note)} |")
    L += ["", "_Local proxy with public command grids and additional cases based on the "
          "README's criteria and operating envelope. "
          f"Self-collision threshold {args.self_force_n:g} N; fall = "
          f"{FALL_TILT_DEG:g} deg pitch/roll or trunk-ground contact._", ""]
    path.write_text("\n".join(L))


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, nargs="?", default=Path("submission/final.pt"),
                    help="Policy .pt (default submission/final.pt).")
    ap.add_argument("--only", nargs="+", choices=(*SCENARIOS, "stress", "long_slope"),
                    default=list(SCENARIOS),
                    help="Run only these scenarios (default: 133 base cases for the current policy).")
    ap.add_argument("--stress", action="store_true",
                    help="Add the 20 local sprint, transition and compound-perturbation cases.")
    ap.add_argument("--long-slopes", action="store_true",
                    help="Add 20-second replays on sustained 15- and 25-degree ramps.")
    ap.add_argument("--dash-vx", type=float, nargs="+", default=None,
                    help="Forward commands for the dash [m/s]. Default: 1, 2, ... up "
                         "to the trained limit in deploy.yaml.")
    ap.add_argument("--cruise-vx", type=float, default=None,
                    help="Mid speed used by yaw/push/payload/friction (default half "
                         "the top dash command).")
    ap.add_argument("--duration", type=float,
                    help="Override base rollout duration (default 8 s, public terrain 6 s).")
    ap.add_argument("--transient", type=float,
                    help="Override steady-state transient (default 3 s, public flat 2.5 s, public terrain 2 s).")
    ap.add_argument("--dash-m", type=float, default=10.0,
                    help="Distance for the dash-from-standing time [m].")
    ap.add_argument("--push-at", type=float, default=4.0,
                    help="Sim time the push starts [s].")
    ap.add_argument("--friction", type=float, nargs="+", default=[0.4, 1.2],
                    help="Wheel/ground sliding friction values to test.")
    ap.add_argument("--terrain-vx", type=float, nargs="+", default=[1.0, 1.5],
                    help="Forward commands on the bump field [m/s].")
    ap.add_argument("--self-force-n", type=float, default=1.0,
                    help="Normal force [N] at which a robot-robot contact counts as "
                         "a self-collision (default 1, the training contact "
                         "threshold). 0 counts any touch.")
    ap.add_argument("--deploy-cfg", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--viewer", action="store_true",
                    help="Play every rollout live in the MuJoCo viewer.")
    ap.add_argument("--out", type=Path, default=None)
    add_actuator_args(ap)
    args = ap.parse_args()
    if args.stress and "stress" not in args.only:
        args.only.append("stress")
    if args.long_slopes and "long_slope" not in args.only:
        args.only.append("long_slope")

    policy = args.policy
    if not policy.exists():
        print(f"no such policy: {policy}", file=sys.stderr)
        return 2
    label = f"{policy.resolve().parent.name}/{policy.stem}"
    out = args.out or (_SCRIPT_DIR.parent / "analysis" / "scorecard"
                       / ev._safe(policy.resolve().parent.name) / ev._safe(policy.stem))
    out.mkdir(parents=True, exist_ok=True)

    rt = ev.build_runtime(label, str(policy), args.deploy_cfg, args.legacy,
                          actuator_args=args)
    actuator = rt.actuator
    brake_laws = ["flipq" if actuator.quad[i] else
                  "quadlin" if getattr(actuator, "quadlin", [False] * 16)[i] else
                  "flip" if actuator.flip[i] else "flat"
                  for i in ev.LEG_COLS if actuator.active[i]]
    leg_brake = "/".join(sorted(set(brake_laws))) or "ideal"
    print(f"[score] leg braking: {leg_brake}")
    deploy_cfg = drv._resolve_deploy_cfg(str(policy), args.deploy_cfg) or {}
    twist = deploy_cfg.get("twist_command") or {}
    box = {
        "lin_vel_x": list(twist.get("lin_vel_x_curriculum")
                          or twist.get("lin_vel_x") or [-1.0, 3.0]),
        "lin_vel_y": list(twist.get("lin_vel_y") or [-1.0, 1.0]),
        "ang_vel_z": list(twist.get("ang_vel_z") or [-1.0, 1.0]),
    }
    if not twist:
        print("[WARN] deploy.yaml has no twist_command block; using a default "
              f"command box {box}. Pass --dash-vx to set the speeds.")
    print(f"[score] command box: vx {box['lin_vel_x']}  vy {box['lin_vel_y']}  "
          f"wz {box['ang_vel_z']}")

    cases = build_cases(args, box, getattr(rt, "pose_meta", None))
    print(f"[score] {len(cases)} rollouts, "
          f"~{sum(c.duration for c in cases):.0f} s of sim -> {out}")

    worlds = Worlds()
    rows, stand, viewer, viewer_model = [], None, None, None
    wall0 = time.perf_counter()
    try:
        for k, case in enumerate(cases, 1):
            model, data, idx, base_fric = worlds.get(case)
            set_friction(model, base_fric, case.friction)
            if args.viewer and viewer_model is not model:
                if viewer is not None:
                    viewer.close()
                from mujoco import viewer as _mjviewer
                viewer = _mjviewer.launch_passive(model, data)
                ev._setup_viewer_cam(viewer, model, idx.base_id)
                viewer_model = model
            if viewer is not None and not viewer.is_running():
                print("[score] viewer closed -- stopping early; verdict covers "
                      "only the cases run so far.")
                break
            ref = Referee(model, idx.base_id, args.self_force_n, case.push)
            vx_c, vy_c = case.cmd[0], case.cmd[1]
            rt.spawn_yaw = (float(-np.arctan2(vy_c, vx_c))
                            if case.auto_yaw and (abs(vx_c) > 1e-9 or abs(vy_c) > 1e-9) else 0.0)
            case_rt = rt
            if case.motor_scale != 1.0:
                derated = copy(actuator)
                derated.effort = actuator.effort * case.motor_scale
                derated.sat = actuator.sat * case.motor_scale
                case_rt = replace(rt, actuator=derated)
            log = ev.rollout(model, data, case_rt, idx, case.cmd, case.duration,
                             viewer=viewer, probe=ref, cmd_pose=case.pose,
                             cmd_changes=case.cmd_changes)
            data.xfrc_applied[:] = 0.0
            if len(log["t"]) < 3:
                continue
            transient = args.transient
            if transient is None:
                transient = {"org_flat": 2.5, "org_terrain": 2.0}.get(case.scenario, 3.0)
            row = reduce_case(case, log, ref, idx.mass, rt.policy_dt, transient, args.dash_m)
            row["counts_for_speed"] = case.counts_for_speed
            rows.append(row)
            if case.scenario == "stand" and not row["fell"]:
                stand = standing_drift(model, data, idx, rt)
            flag = ("FELL " if row["fell"] else "") + ("SELF-COLLISION" if row["self_collision"] else "")
            print(f"  [{k:>3}/{len(cases)}] {case.scenario:<11} {case.name:<40} "
                  f"vx {_f(row['vx_mean']):>5} vy {_f(row['vy_mean']):>5} wz {_f(row['wz_mean']):>5} | "
                  f"base h min/mean/max {_f(row.get('h_min_m'), '.3f')}/{_f(row.get('h_mean_m'), '.3f')}/"
                  f"{_f(row.get('h_max_m'), '.3f')} m | lat drift {_f(row.get('lat_drift_m')):>5} m | "
                  f"heading drift {_f(row.get('heading_drift_deg'), '.1f'):>5} deg | tilt "
                  f"{max(row['max_pitch_deg'], row['max_roll_deg']):>3.0f} deg | "
                  f"{flag or 'ok'}", flush=True)
    finally:
        if viewer is not None:
            viewer.close()

    if not rows:
        print("[score] no rollouts completed.", file=sys.stderr)
        return 2

    summ = build_summary(rows, stand)
    notes = contract_notes(policy, rt, deploy_cfg)

    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(out / "scenarios.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "scorecard.json").write_text(json.dumps(
        {"policy": str(policy), "leg_brake_law": leg_brake, "summary": summ, "contract_notes": notes,
         "cases": rows}, indent=2, default=float))
    write_markdown(out / "scorecard.md", label, summ, rows, notes, args, leg_brake)

    print(f"\n[score] {time.perf_counter() - wall0:.0f} s wall")
    print("  Fell | Self-collision | Max vx (m/s)")
    print(f"  {_yn(summ['fell']):<4} | {_yn(summ['self_collision']):<14} | "
          f"{_f(summ['max_vx'])}   (clean runs only: {_f(summ['max_vx_clean'])})")
    print(f"  verdict: {'RANKED' if summ['ranked'] else 'NOT RANKED'} "
          f"({summ['n_fell']} fell, {summ['n_self_collision']} self-collided, "
          f"of {summ['n_cases']})")
    by = {}
    for r in rows:
        b = by.setdefault(r["scenario"], [0, 0, 0])
        b[0] += 1
        b[1] += int(bool(r["fell"]))
        b[2] += int(bool(r["self_collision"]))
    print("  per scenario (cases / fell / self-collided): " +
          ", ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in by.items()))
    for n in notes:
        print(f"  [contract] {n}")
    print(f"  report: {out / 'scorecard.md'}")
    return 0 if summ["ranked"] else 1


if __name__ == "__main__":
    sys.exit(main())
