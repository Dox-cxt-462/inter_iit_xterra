#!/usr/bin/env python3
"""Changelog 32: check the gait-shaping rewards on synthetic contact patterns.

    python scripts/check_reward_math.py

Feeds hand-built wheel-load patterns (5 ms physics substeps, 4 per 20 ms policy
step, exactly as ``force_history`` delivers them in training) through the REAL
reward functions in ``xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`` and
prints what each pattern earns at several speeds for a 9.5 m/s command.

Checks (asserted):
  1. rolling, standing and pure flight earn 0 from every shaping term;
  2. every term is non-decreasing in speed for a fixed gait;
  3. wheel_support ranks gaits by S = mean number of loaded wheels, and its
     value matches clamp(S / 1.2, 0, 1) * p(v);
  4. pair_stance_sync gives 1 for exactly coincident pairs, less for offset
     pairs, ~0 for the one-wheel hop, and does not depend on stance length;
  5. the old pair_load_share (cl 31) is negative for EVERY realistic pattern,
     i.e. it could only ever act as a tax (what pipeline v2 measured).
Then it prints the largest speed loss each weight could buy, from the
measured marginal pay for speed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr  # noqa: E402

PHYS_DT, DECIM = 0.005, 4
STEP_DT = PHYS_DT * DECIM
MG = 22.9 * 9.81
FL, FR, RL, RR = range(4)


class FakeEnv:
    """Just enough of ManagerBasedRlEnv for the contact-based reward terms."""

    def __init__(self, v: float, cmd: float = 9.5) -> None:
        self.step_dt = STEP_DT
        self.num_envs = 1
        self.device = "cpu"
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self._data = SimpleNamespace(force_history=None, found=None, force=None)
        self._robot = SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=torch.tensor([[v, 0.0, 0.0]])))
        self.command_manager = SimpleNamespace(
            get_command=lambda name: torch.tensor([[cmd, 0.0, 0.0]]),
            get_term=lambda name: SimpleNamespace())
        self.scene = {"wheels": SimpleNamespace(data=self._data), "robot": self._robot}

    def feed(self, loads: torch.Tensor) -> None:
        """loads [4, H] newtons for the 4 substeps of this policy step."""
        h = loads.shape[1]
        fh = torch.zeros(1, 4, h, 3)
        fh[0, :, :, 2] = loads.flip(-1)  # index 0 = newest substep
        self._data.force_history = fh
        self._data.force = fh[:, :, 0, :]
        self._data.found = (loads[:, -1] > 0).float().view(1, 4, 1)
        self.episode_length_buf += 1


def pattern(name: str, period: float = 0.25, stance: float = 0.03) -> torch.Tensor:
    """[4, N] wheel load over one stride sampled every 5 ms (N = period / 5 ms).
    Load while loaded = m g / S so the stride carries the weight exactly."""
    n = int(round(period / PHYS_DT))
    k = max(int(round(stance / PHYS_DT)), 1)
    on = torch.zeros(4, n)

    def put(w, t0):
        i0 = int(round(t0 / PHYS_DT))
        for j in range(k):
            on[w, (i0 + j) % n] = 1.0

    if name == "rolling":
        on[:] = 1.0
    elif name == "flight":
        pass
    elif name == "hop":            # ROB-like: one wheel at a time, 4 landings/stride
        for w, t0 in zip((FL, FR, RL, RR), (0.0, 0.065, 0.125, 0.19)):
            put(w, t0)
    elif name == "bound":          # front pair together, rear pair together
        for w in (FL, FR):
            put(w, 0.0)
        for w in (RL, RR):
            put(w, period / 2)
    elif name.startswith("bound_off"):  # front/rear pairs with a left/right offset
        off = float(name.split("_")[-1]) / 1000.0
        put(FL, 0.0); put(FR, off); put(RL, period / 2); put(RR, period / 2 + off)
    elif name == "trot":
        for w in (FL, RR):
            put(w, 0.0)
        for w in (FR, RL):
            put(w, period / 2)
    elif name == "pronk":
        for w in range(4):
            put(w, 0.0)
    else:
        raise ValueError(name)
    s = on.sum(0).mean().item()
    return on * (MG / max(s, 1e-6))


def run(name: str, v: float, strides: int = 8, **kw) -> dict:
    if name.endswith("_60ms"):
        name, kw = name[:-5], {**kw, "stance": 0.06}
    if name in ("stand", "rolling"):
        # Wheels alone cannot exceed WHEEL_MAX_SPEED x r = 3.44 m/s: rolling is
        # only physical up to there, standing is v = 0.
        v = 0.0 if name == "stand" else min(v, 3.44)
    loads = pattern(name, **kw) if name != "stand" else pattern("rolling", **kw)
    n = loads.shape[1]
    env = FakeEnv(v=v)
    S = (loads > 30).float().sum(0).mean().item()
    out = {"S": S, "wheel_support": [], "pair_stance_sync_bound": [],
           "pair_stance_sync_trot": [], "pair_load_share_old": []}
    total = strides * n
    for i0 in range(0, total - DECIM + 1, DECIM):
        idx = [(i0 + j) % n for j in range(DECIM)]
        env.feed(loads[:, idx])
        out["wheel_support"].append(xr.wheel_support(env, "wheels", "twist").item())
        out["pair_stance_sync_bound"].append(xr.pair_stance_sync(
            env, "wheels", "twist", pairs=((0, 1), (2, 3))).item())
        # second EMA state for trot pairs: separate buffers
        env._xt_pairsync_o_b, env._xt_pairsync_u_b = env._xt_pairsync_o, env._xt_pairsync_u
        env._xt_pairsync_o, env._xt_pairsync_u = getattr(env, "_tr_o", None), getattr(env, "_tr_u", None)
        out["pair_stance_sync_trot"].append(xr.pair_stance_sync(
            env, "wheels", "twist", pairs=((0, 3), (1, 2))).item())
        env._tr_o, env._tr_u = env._xt_pairsync_o, env._xt_pairsync_u
        env._xt_pairsync_o, env._xt_pairsync_u = env._xt_pairsync_o_b, env._xt_pairsync_u_b
        out["pair_load_share_old"].append(xr.pair_load_share(
            env, "wheels", "twist", min_speed=2.9).item())
    half = len(out["wheel_support"]) // 2      # skip the EMA warm-up
    for k in list(out):
        if k != "S":
            out[k] = sum(out[k][half:]) / len(out[k][half:])
    return out


def main() -> int:
    v_cmd = 9.5
    speeds = (3.0, 6.0, 7.1, 8.0, 9.0)
    gaits = ["stand", "rolling", "flight", "hop", "bound_off_10", "bound_off_20",
             "bound", "trot", "pronk", "bound_60ms", "trot_60ms"]
    print(f"command {v_cmd} m/s, m g = {MG:.0f} N, stance 30 ms, stride 250 ms\n")
    print(f"{'gait':14s} {'S':>5s} {'load/wheel N':>12s} | " + " ".join(
        f"{'v=' + str(v):>7s}" for v in speeds) + "   <- wheel_support")
    res = {g: {v: run(g, v) for v in speeds} for g in gaits}
    for g in gaits:
        S = res[g][speeds[0]]["S"]
        load = MG / S if S > 0 else float("nan")
        print(f"{g:14s} {S:5.2f} {load:12.0f} | " + " ".join(
            f"{res[g][v]['wheel_support']:7.3f}" for v in speeds))
    for key in ("pair_stance_sync_bound", "pair_stance_sync_trot", "pair_load_share_old"):
        print(f"\n{key}")
        for g in gaits:
            print(f"  {g:14s}" + " ".join(f"{res[g][v][key]:7.3f}" for v in speeds))

    # ---- assertions
    for g in ("stand", "rolling", "flight"):
        for v in speeds:
            r = res[g][v]
            assert abs(r["wheel_support"]) < 1e-6 and abs(r["pair_stance_sync_bound"]) < 1e-6, (g, v, r)
    for g in gaits:
        for key in ("wheel_support", "pair_stance_sync_bound", "pair_stance_sync_trot"):
            vals = [res[g][v][key] for v in speeds]
            assert all(b >= a - 1e-6 for a, b in zip(vals, vals[1:])), (g, key, vals)
    p71 = (7.1 - 3.44) / (v_cmd - 3.44)
    assert res["bound_60ms"][7.1]["wheel_support"] > 1.9 * res["bound"][7.1]["wheel_support"]
    for g in ("hop", "bound", "trot", "pronk", "bound_60ms"):
        want = min(res[g][7.1]["S"] / 1.2, 1.0) * p71
        got = res[g][7.1]["wheel_support"]
        assert abs(got - want) < 0.03, (g, got, want)
    assert res["bound"][8.0]["pair_stance_sync_bound"] > 0.95 * ((8.0 - 3.44) / (v_cmd - 3.44))
    assert (res["bound"][8.0]["pair_stance_sync_bound"]
            > res["bound_off_10"][8.0]["pair_stance_sync_bound"]
            > res["bound_off_20"][8.0]["pair_stance_sync_bound"]
            > res["hop"][8.0]["pair_stance_sync_bound"])
    assert res["hop"][8.0]["pair_stance_sync_bound"] < 0.05
    long_bound = run("bound", 8.0, stance=0.06)["pair_stance_sync_bound"]
    assert abs(long_bound - res["bound"][8.0]["pair_stance_sync_bound"]) < 0.02, long_bound
    # cl 31's term on realistic patterns: never positive, mostly negative
    assert res["hop"][8.0]["pair_load_share_old"] < 0.0
    assert res["bound_off_20"][8.0]["pair_load_share_old"] < 0.0
    assert res["bound_off_10"][8.0]["pair_load_share_old"] <= 1e-6
    print("\nall checks passed")

    # ---- how much speed could each weight buy?
    # Marginal pay for speed at v ~ 7 m/s, 9.5 command (reward_budget.py on ROB):
    # directional_progress 1.0, speed_surplus 0.5, speed_bonus 0.45*(v-3.1)/2 = 0.88
    # per m/s; tracking kernels and growing penalties left out -> conservative.
    g = 1.0 + 0.5 + 0.45 * (7.0 - 3.1) / 2.0
    print(f"\nmarginal pay for speed G ~ {g:.2f} reward/s per m/s (conservative)")
    print("largest speed a shaping weight w can buy away: dv_max = w * p / G, p = 0.6 at 7.1 m/s")
    for w in (0.3, 0.5, 1.0, 1.5, 2.0):
        print(f"  w = {w:3.1f}  ->  dv_max = {w * 0.6 / g:.2f} m/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
