#!/usr/bin/env python3
"""Changelog 66: first-principles speed budget of one leg cycle (no simulator).

    python scripts/gait_physics_bound.py

Every number comes from the robot files (dhav1w.xml, dhav1w_constants.py) and
the organisers' motor curve. The model is the sagittal leg of a wheeled
quadruped running a periodic gait in which each leg touches down with ground
speed matched:

1. Propulsion. The wheel is a free joint with a 14 N.m motor, so the ground can
   only push the robot forward with F = tau_wheel / r. The legs cannot push
   horizontally through it. Net wheel torque at joint speed w (target 45):
       g(w) = 14 (1 - w/45) - 0.2 - 0.0339 w = 13.8 - 0.345 w          [N.m]
   Rolling resistance is 0.01 m x N per loaded wheel, 0.01 m g in total.
   Steady speed needs   S * g(w_stance) >= 0.01 m g   (S = mean loaded wheels).
2. Stance kinematics (no slip):
       v = r w_wheel + lam_t * dth_thigh + lam_k * dth_knee,
       lam_t = r + L1 cos th + L2 cos phi ~ 0.44 m,  lam_k = r + L2 cos phi ~ 0.24 m.
   The leg must supply u = v - r w_stance for the WHOLE stance and already at
   touchdown, or the contact brakes the robot (friction impulse).
3. Stance torque. The thigh carries the load moment N x (foot behind/ahead of
   the hip). In the rear half that moment is BRAKING (joint moves back, torque
   holds forward); flipq gives it Q(|w|). So the foot may travel only
   +-Q(Omega)/N about the hip: stroke angle Delta = 2 Q(Omega) / (N h).
4. Swing. The leg (inertia I about the hip) must reverse from +Omega, travel
   Delta forward and be back at +Omega at touchdown. Bang-bang with torque
   Q(w) (both quadrants, flipq) gives the minimum swing time.
5. Consistency. Duty D = T_stance / (T_stance + T_swing), S = 4 D, N = m g / S.

Output: for each speed, the self-consistent (S, stride frequency, stroke, swing
time), or 'infeasible' when no consistent S exists.
"""

from __future__ import annotations

import numpy as np

M, G = 22.914, 9.81
R = 0.086
L1, L2 = 0.25, 0.2209
H_HIP = 0.44            # hip height above ground ~ lam_t
H_AXLE = H_HIP - R      # hip to axle (vertical)
ROLL = 0.01


def quad(w):
    return np.clip(np.minimum(38.71, 53.34 - 0.9759 * np.abs(w) - 0.04997 * w * w), 0.0, None)


def wheel_net(w):
    return 13.8 - 0.345 * w


# cl 66e: the joint speed LIMIT (hip/thigh 19.03 rad/s, knee 9.52) is below the
# curve's zero-torque speed: no driving torque past it (0.5 rad/s fade, motor side).
import os
# cl 66m: torque curve only by default (cap 0 = off); XTERRA_LEG_SPEED_CAP=19.0315 re-enables.
SPEED_CAP = float(os.environ.get("XTERRA_LEG_SPEED_CAP", "") or 0.0)
_TOP = SPEED_CAP if SPEED_CAP > 0 else 24.3353


def quad_drive(w):
    if SPEED_CAP <= 0:
        return quad(w)
    return quad(w) * np.clip((SPEED_CAP - np.abs(w)) / 0.5, 0.0, 1.0)


_W = np.linspace(0.0, min(_TOP, 24.0) - 0.05, 19001)   # joint speed grid [rad/s]
_Q = quad_drive(_W)
_CT = np.concatenate([[0.0], np.cumsum(0.5 * (1 / _Q[1:] + 1 / _Q[:-1]) * np.diff(_W))])           # int dw/Q
_CW = np.concatenate([[0.0], np.cumsum(0.5 * (_W[1:] / _Q[1:] + _W[:-1] / _Q[:-1]) * np.diff(_W))])  # int w dw/Q


def swing_time(omega, delta, inertia):
    """Minimum swing time, exact for a torque that depends on speed only.

    Bang-bang: torque -Q(|w|) from +omega down to -w_m, then +Q(|w|) back up to
    +omega. In speed space dt = I dw / Q, dtheta = I w dw / Q, so
        net angle = 2 I [W(omega) - W(w_m)] = -delta  ->  W(w_m) = W(omega) + delta / (2 I)
        time      = 2 I [T(omega) + T(w_m)]
    with W(w) = int_0^w s/Q(s) ds and T(w) = int_0^w ds/Q(s). None if w_m would
    need more than 24 rad/s (the curve is ~0 there)."""
    if omega >= _W[-1]:
        return None
    w_om = np.interp(omega, _W, _CW)
    target = w_om + delta / (2.0 * inertia)
    if target >= _CW[-1]:
        return None
    w_m = np.interp(target, _CW, _W)
    return 2.0 * inertia * (np.interp(omega, _W, _CT) + np.interp(w_m, _W, _CT))


# Knee (2:1): torque 2 Q(2 w), zero at 12.17 rad/s. Rest-to-rest fold tables.
_WK = np.linspace(0.0, min(_TOP, 24.0) / 2 - 0.025, 9501)
_QK = 2.0 * quad_drive(2.0 * _WK)
_KT = np.concatenate([[0.0], np.cumsum(0.5 * (1 / _QK[1:] + 1 / _QK[:-1]) * np.diff(_WK))])
_KW = np.concatenate([[0.0], np.cumsum(0.5 * (_WK[1:] / _QK[1:] + _WK[:-1] / _QK[:-1]) * np.diff(_WK))])
I_KNEE = 0.0577                         # calf + wheel about the knee (MuJoCo, incl. armature)
KNEE_STANCE, KNEE_SAFE = -1.44, -2.45
# Leg inertia about the hip vs knee angle (MuJoCo mj_fullM, thigh 0.65)
_KNEE_TAB = np.array([-2.45, -2.0, -1.44, -1.0])
_ILEG_TAB = np.array([0.0729, 0.1101, 0.1679, 0.2116])
STROKE_MAX = 1.0                        # rad: foot +-0.18 m about the hip (reach, wheel gap)


def knee_fold(t_swing, w_cruise=9.0 if SPEED_CAP > 0 else 11.5):
    """Deepest fold the knee can reach AND undo inside the swing: two
    rest-to-rest moves of t_swing / 2 each, bang-bang on the knee curve, with a
    cruise at w_cruise when the move is long enough (the curve is ~0 above)."""
    tau = 0.5 * t_swing
    t_bang = 2.0 * I_KNEE * np.interp(w_cruise, _WK, _KT)
    if tau <= t_bang:
        w_p = np.interp(tau / (2.0 * I_KNEE), _KT, _WK)
        delta = 2.0 * I_KNEE * np.interp(w_p, _WK, _KW)
    else:
        w_p = w_cruise
        delta = 2.0 * I_KNEE * np.interp(w_cruise, _WK, _KW) + w_cruise * (tau - t_bang)
    return max(KNEE_SAFE, KNEE_STANCE - delta), w_p


def solve(v, fold=True, w_cap=45.0):
    """Self-consistent cycle at speed v. Returns dict or None (no consistent cycle)."""
    S, inertia = 1.0, _ILEG_TAB[2]
    knee, wpk = KNEE_STANCE, 0.0
    for _ in range(200):
        w_st = min(w_cap, (13.8 - ROLL * M * G / max(S, 1e-3)) / 0.345)
        if w_st <= 0:
            return None
        u = v - R * w_st
        omega = u / H_HIP
        if omega <= 0:
            return dict(rolling=True)
        N = M * G / S
        delta = min(STROKE_MAX, 2.0 * quad(omega) / (N * H_AXLE))
        if delta <= 1e-3:
            return None
        Ts = delta / omega
        Tw = swing_time(omega, delta, inertia)
        if Tw is None:
            return None
        if fold:
            knee, wpk = knee_fold(Tw)
            inertia = float(np.interp(knee, _KNEE_TAB, _ILEG_TAB))
        S_new = 4.0 * Ts / (Ts + Tw)
        if abs(S_new - S) < 1e-5:
            break
        S = 0.7 * S + 0.3 * S_new
    if S < 0.3:
        return None
    return dict(S=S, w_st=w_st, omega=omega, f=1.0 / (Ts + Tw), delta=delta, Ts=Ts, Tw=Tw,
                N=N, knee=knee, wpk=wpk, inertia=inertia, rolling=False)


def main():
    for fold, label in ((False, "knee held at its stance angle in swing (I = 0.168)"),
                        (True, "knee folds in swing as far as its own motor allows (I from the fold)")):
        print(f"\n{label}")
        print("| v (m/s) | S | wheel w in stance | thigh speed in stance | stroke | stance | swing | stride | load/leg | swing knee fold | knee peak speed |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for v in np.arange(5.0, 10.51, 0.5):
            r = solve(v, fold=fold)
            if r is None:
                print(f"| {v:4.1f} | no consistent cycle | | | | | | | | | |")
                continue
            if r.get("rolling"):
                print(f"| {v:4.1f} | rolling | | | | | | | | | |")
                continue
            print(f"| {v:4.1f} | {r['S']:.2f} | {r['w_st']:.1f} rad/s | {r['omega']:.1f} rad/s | "
                  f"{r['delta']:.2f} rad | {1e3 * r['Ts']:.0f} ms | {1e3 * r['Tw']:.0f} ms | "
                  f"{r['f']:.2f} Hz | {r['N']:.0f} N | {r['knee']:.2f} rad | {r['wpk']:.1f} rad/s |")


if __name__ == "__main__":
    main()
