#!/usr/bin/env python3
"""Changelog 66b: the stride with the MOST safety margin at a target speed.

    python scripts/gait_margin_plan.py 8.2 8.3

Same first-principles model as gait_physics_bound.py, but the stroke, the swing
time and the swing knee fold are free choices. For each choice the cycle is
made self-consistent (loaded wheels S -> stance wheel speed -> thigh speed ->
stance time -> S), then four margins are measured:

  torque  1 - (load moment at the stroke end) / Q(thigh speed)      thigh can still brake the load
  swing   T_swing / T_swing,min - 1                                 slack over the bang-bang minimum
  knee    1 - (knee speed needed for the fold) / 9.52               knee stays under its speed limit
  fold    (fold - (-2.45)) / 0.3                                    distance from the collision limit
plus hard limits: stance >= 3 control ticks (60 ms), stroke <= 1 rad.
The plan maximises the smallest margin.
"""
import sys
import numpy as np
import gait_physics_bound as gb

# knee speed limit: 12.17 rad/s zero-torque speed (torque curve only, cl 66m),
# or 9.52 with XTERRA_LEG_SPEED_CAP=19.0315 (cl 66e)
KNEE_ZERO = (gb.SPEED_CAP / 2) if gb.SPEED_CAP > 0 else 12.17


def knee_speed_needed(t_swing, fold):
    """Peak knee speed for a rest-to-rest fold of (stance -> fold) and back in t_swing."""
    delta = gb.KNEE_STANCE - fold
    for w in np.linspace(0.5, KNEE_ZERO - 0.1, 90):
        t_bang = 2 * gb.I_KNEE * np.interp(w, gb._WK, gb._KT)
        reach = 2 * gb.I_KNEE * np.interp(w, gb._WK, gb._KW) + w * max(0.0, t_swing / 2 - t_bang)
        if t_bang <= t_swing / 2 and reach >= delta:
            return w
    return None


LAM_K = 0.24          # m of ground speed per rad/s of knee extension in stance (r + L2 cos phi)
KNEE_TD = -1.95       # knee at touchdown when it pushes (extends) through stance
I_STANCE = 0.1679     # leg inertia with the knee at its stance angle


def cycle(v, stroke, t_swing, fold, w_knee=0.0, real_swing=True):
    """w_knee: knee extension rate in stance (push-off). real_swing: the leg starts
    the swing extended, so its mean inertia is between stance and folded."""
    i_fold = float(np.interp(fold, gb._KNEE_TAB, gb._ILEG_TAB))
    inertia = 0.5 * (I_STANCE + i_fold) if real_swing else i_fold
    S = 1.0
    for _ in range(300):
        w_st = (13.8 - gb.ROLL * gb.M * gb.G / S) / 0.345
        omega = (v - gb.R * w_st - LAM_K * w_knee) / gb.H_HIP
        if omega <= 0.5:
            return None
        Ts = stroke / omega
        S_new = 4 * Ts / (Ts + t_swing)
        if abs(S_new - S) < 1e-6:
            break
        S = 0.7 * S + 0.3 * S_new
    N = gb.M * gb.G / S
    tw_min = gb.swing_time(omega, stroke, inertia)
    dk = w_knee * Ts                                  # knee extension during stance
    # swing knee: from lift-off (KNEE_TD + dk) down to the fold and back up to KNEE_TD
    wk = knee_speed_needed(t_swing, fold - dk / 2) if dk > 0 else knee_speed_needed(t_swing, fold)
    if tw_min is None or wk is None or Ts < 0.06 or w_st <= 0 or KNEE_TD + dk > -1.0:
        return None
    sweep_x = gb.H_AXLE * stroke + 0.156 * dk         # axle travel in stance
    knee_cap = 2 * gb.quad(2 * w_knee) if w_knee > 0 else 77.42
    m = dict(torque=1 - N * sweep_x / 2 / gb.quad(omega),
             knee_load=1 - N * 0.16 / knee_cap,
             swing=t_swing / tw_min - 1, knee=1 - wk / KNEE_ZERO, fold=(fold + 2.45) / 0.3)
    return dict(v=v, stroke=stroke, Ts=Ts, Tw=t_swing, f=1 / (Ts + t_swing), duty=Ts / (Ts + t_swing),
                S=S, w_st=w_st, omega=omega, N=N, fold=fold, wk=wk, I=inertia, m=m, score=min(m.values()),
                w_knee=w_knee, dk=dk)


def plan(v, knee_rates=(0.0,), real_swing=True):
    best = None
    for wkn in knee_rates:
        for stroke in np.arange(0.4, 1.001, 0.05):
            for tw in np.arange(0.12, 0.30, 0.01):
                for fold in np.arange(-2.40, -1.79, 0.05):
                    c = cycle(v, stroke, tw, fold, wkn, real_swing)
                    if c and (best is None or c["score"] > best["score"]):
                        best = c
    return best


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("speeds", type=float, nargs="*", default=[8.2, 8.3])
    ap.add_argument("--thigh-only", action="store_true", help="no knee push in stance")
    ap.add_argument("--folded-swing", action="store_true", help="old optimistic swing inertia")
    args = ap.parse_args()
    rates = (0.0,) if args.thigh_only else (0.0, 2.0, 4.0, 6.0, 8.0)
    for v in args.speeds:
        c = plan(v, rates, not args.folded_swing)
        if c is None:
            print(f"{v} m/s: no cycle with positive margins"); continue
        m = c["m"]
        print(f"\n== {v:.1f} m/s: most robust stride ==")
        print(f"stride {c['f']:.2f} Hz, duty {c['duty']:.2f}, loaded wheels S {c['S']:.2f}, load per stance wheel {c['N']:.0f} N")
        print(f"stance {c['Ts']*1e3:.0f} ms ({c['Ts']/0.02:.1f} control ticks): thigh sweeps {c['stroke']:.2f} rad at {c['omega']:.1f} rad/s, "
              f"knee extends {c['dk']:.2f} rad at {c['w_knee']:.0f} rad/s, wheel at {c['w_st']:.1f} rad/s")
        print(f"swing  {c['Tw']*1e3:.0f} ms ({c['Tw']/0.02:.1f} ticks): knee folds to {c['fold']:.2f} at <= {c['wk']:.1f} rad/s, leg inertia {c['I']:.3f}")
        print("margins: " + ", ".join(f"{k} {100*val:.0f}%" for k, val in m.items()))
