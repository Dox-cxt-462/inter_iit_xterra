#!/usr/bin/env python3
"""Stance-resolved speed budget from the evaluator's physics-rate log.

    python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
        --policy <dir>/final.pt --deploy-cfg <dir>/deploy.yaml --cmd-vel 9 0 0 --duration 8 \
        --analyze --analyze-dir <out> --analyze-settle 3 --no-analyze-rewards --plot-format none
    python scripts/stance_stats.py <out>

For each leg, over samples where its wheel carries load (cn > 30 N), t > 3 s:
  rim      = r * wheel joint speed                      [m/s]
  calfspin = r * (thigh + calf joint rate)              [m/s]  (calf link pitch rate)
  sweep    = backward speed of the axle relative to the trunk, from the model
             Jacobian (hip, thigh, calf joint rates)    [m/s]
  body ~ rim + calfspin + sweep (+ slip)
"""
import argparse
import json
import os
import numpy as np
import mujoco

R = 0.086
from pathlib import Path

XML = str(Path(__file__).resolve().parents[1]
          / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
LEGS = ("FL", "FR", "RL", "RR")
NOLOAD = {"thigh": 24.3353, "calf": 12.1677}  # zero-torque speed, organiser dyno curve (cl 36)


def load(path):
    with open(path) as f:
        head = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return {h: data[:, i] for i, h in enumerate(head)}


def main(d, min_motor_use=None, min_speed=None, param6_motor_targets=False):
    c = load(d + "/timeseries_sim.csv")
    t = c["t"]
    keep = t > 3.0
    m = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(m)
    jid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m.njnt)}
    idx = np.nonzero(keep)[0][::2]
    dt = np.median(np.diff(t))
    print(f"{'leg':3s} duty  stance ms  load mean/peak N   rim  calfspin  sweep   sum   | stance dq thigh (frac no-load)  dq calf (frac)  | thigh on-curve  calf on-curve (stance)")
    for leg in LEGS:
        cn = c[f"cn_{leg}_wheel_collision"]
        st = (cn > 30.0)
        duty = st[keep].mean()
        # stance durations
        s = st[keep].astype(int)
        edges = np.diff(np.concatenate([[0], s, [0]]))
        durs = (np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]) * dt
        durs = durs[durs > 0.01]
        names = [f"{leg}_{k}_joint" for k in ("hip", "thigh", "calf", "wheel")]
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_axle")
        sweep, rim, spin, dth, dca, oc_t, oc_c = [], [], [], [], [], [], []
        jacp = np.zeros((3, m.nv))
        for i in idx:
            if not st[i]:
                continue
            data.qpos[:] = m.qpos0
            data.qpos[3:7] = (1, 0, 0, 0)
            for n in names:
                data.qpos[m.jnt_qposadr[jid[n]]] = c[f"q_{n}"][i]
            mujoco.mj_kinematics(m, data)
            mujoco.mj_comPos(m, data)
            mujoco.mj_jacSite(m, data, jacp, None, site)
            v = np.zeros(3)
            for n in names[:3]:
                v += jacp[:, m.jnt_dofadr[jid[n]]] * c[f"dq_{n}"][i]
            sweep.append(-v[0])
            rim.append(R * c[f"dq_{names[3]}"][i])
            spin.append(R * (c[f"dq_{names[1]}"][i] + c[f"dq_{names[2]}"][i]))
            dth.append(c[f"dq_{names[1]}"][i])
            dca.append(c[f"dq_{names[2]}"][i])
            for n, acc in ((names[1], oc_t), (names[2], oc_c)):
                tau = c[f"tau_app_{n}"][i]
                acc.append(tau <= c[f"tau_min_{n}"][i] + 0.05 or tau >= c[f"tau_max_{n}"][i] - 0.05)
        sw, rm, sp = np.mean(sweep), np.mean(rim), np.mean(spin)
        print(f"{leg:3s} {duty:4.2f}  {np.mean(durs)*1e3:7.0f}   {cn[keep & st].mean():6.0f} / {np.percentile(cn[keep & st], 98):5.0f}   "
              f"{rm:5.2f}  {sp:6.2f}  {sw:6.2f}  {rm+sp+sw:5.2f}  |  {np.mean(dth):6.2f} ({np.mean(np.abs(dth))/NOLOAD['thigh']*100:3.0f} %)"
              f"   {np.mean(dca):6.2f} ({np.mean(np.abs(dca))/NOLOAD['calf']*100:3.0f} %)   |  {np.mean(oc_t)*100:4.0f} %   {np.mean(oc_c)*100:4.0f} %")
    # all-wheels-airborne fraction
    air = np.all(np.stack([c[f"cn_{leg}_wheel_collision"] < 30.0 for leg in LEGS]), axis=0)
    nst = np.sum(np.stack([c[f"cn_{leg}_wheel_collision"] > 30.0 for leg in LEGS]), axis=0)
    print(f"flight (no wheel loaded): {air[keep].mean()*100:.0f} % of the time; wheels loaded: "
          + ", ".join(f"{k}: {np.mean(nst[keep] == k)*100:.0f} %" for k in range(5)))
    # Changelog 32: S = mean number of loaded wheels; load per loaded wheel = m g / S.
    S = nst[keep].mean()
    print(f"support S = {S:.2f} wheels  ->  m g / S = {22.9 * 9.81 / max(S, 1e-6):.0f} N per loaded wheel")
    # Changelog 37: share of time each drive motor is DRIVING at >= 90 % of its
    # torque-speed curve (same test as the training term motor_ceiling_band;
    # target 70-80 %). Braking torque does not count.
    print("motor on ceiling (driving, >= 90 % of curve), t > 3 s:   all time | stance only")
    stance_use = {}
    for leg in LEGS:
        st = c[f"cn_{leg}_wheel_collision"][keep] > 30.0
        cells = []
        for j in ("hip", "thigh", "calf", "wheel"):
            n = f"{leg}_{j}_joint"
            tau, dq = c[f"tau_app_{n}"][keep], c[f"dq_{n}"][keep]
            tmax, tmin = c[f"tau_max_{n}"][keep], c[f"tau_min_{n}"][keep]
            limit = np.where(dq > 0, tmax, -tmin)
            hit = (tau * dq > 0) & (limit > 1e-3) & (np.abs(tau) >= 0.9 * limit)
            stance_use[n] = hit[st].mean() if st.any() else 0.0
            cells.append(f"{j} {hit.mean()*100:3.0f} % | {stance_use[n]*100:3.0f} %")
        print(f"  {leg}:  " + "    ".join(cells))
    # Changelog 38: foot order (touchdown phase vs FL) and the diagonal-pair
    # overlap; a pure trot has FL/RR and FR/RL at the same phase, overlap 1.0.
    tk = t[keep]
    st = {leg: c[f"cn_{leg}_wheel_collision"][keep] > 30.0 for leg in LEGS}
    td = {leg: tk[np.nonzero(np.diff(st[leg].astype(int)) == 1)[0]] for leg in LEGS}
    if len(td["FL"]) > 2:
        T = float(np.median(np.diff(td["FL"])))
        ph = {}
        for leg in LEGS:
            ds = [((td[leg][td[leg] >= x - 1e-9][0] - x) / T) % 1.0
                  for x in td["FL"] if np.any(td[leg] >= x - 1e-9)]
            ph[leg] = float(np.median(ds)) if ds else float("nan")
        jac = {f"{a}+{b}": (st[a] & st[b]).sum() / max((st[a] | st[b]).sum(), 1)
               for a, b in (("FL", "RR"), ("FR", "RL"))}
        print(f"foot order: stride {1 / T:.2f} Hz, touchdown phase vs FL: "
              + "  ".join(f"{leg} {ph[leg]:.2f}" for leg in LEGS)
              + "   | diagonal stance overlap " + "  ".join(f"{k} {v:.2f}" for k, v in jac.items())
              + "   (trot target: RR 0.00, RL = FR, overlap ~1)")
        # Changelog 39: gallop = the two wheels of each END pair land 10-60 ms
        # apart (either order). Flying trot (DYN/FREE): ~half a stride apart.
        def lag_ms(a, b):
            w = (ph[b] - ph[a] + 0.5) % 1.0 - 0.5
            return w * T * 1e3
        fl, rl = lag_ms("FL", "FR"), lag_ms("RL", "RR")
        n_g = sum(10 <= abs(x) <= 60 for x in (fl, rl))
        # cl 40: rotary = the front pair is led by the other side than the
        # rear pair (opposite signs here); transverse = same side (same sign).
        kind = ""
        if n_g == 2:
            kind = " -> ROTARY GALLOP" if np.sign(fl) != np.sign(rl) else " -> TRANSVERSE GALLOP"
        print(f"gallop check: front FL->FR {fl:+5.0f} ms, rear RL->RR {rl:+5.0f} ms "
              f"(gallop window 10-60 ms; {n_g}/2 pairs in window{kind}; "
              f"rotary = opposite signs)")
    hip = np.mean([np.abs(c[f"dq_{leg}_hip_joint"][keep]).mean() for leg in LEGS])
    pol = os.path.join(d, "timeseries_policy.csv")
    yaw = ""
    if os.path.exists(pol):
        p = load(pol)
        kp = p["t"] > 3.0
        yaw = f"   yaw-rate rms {np.std(p['w_z'][kp]):.2f} rad/s   vy rms {np.std(p['v_y'][kp]):.2f} m/s"
    print(f"wobble: hip |dq| mean {hip:.2f} rad/s{yaw}   (DYN 1.2 / 0.17, FREE 1.9 / 0.48)")
    failures = []
    if min_motor_use is not None:
        for name, fraction in stance_use.items():
            if fraction < min_motor_use:
                failures.append(f"{name} {fraction:.1%} below {min_motor_use:.0%}")
    if param6_motor_targets:
        for leg in LEGS:
            for joint, low, high in (("thigh", 0.60, 1.0), ("calf", 0.70, 0.90)):
                name = f"{leg}_{joint}_joint"
                fraction = stance_use[name]
                if not low <= fraction <= high:
                    failures.append(f"{name} {fraction:.1%} outside {low:.0%}–{high:.0%}")
    if min_speed is not None:
        metrics = json.loads((Path(d) / "metrics.json").read_text())
        speed = metrics["tracking"]["achieved_vx_mean"]
        if not np.isfinite(speed) or speed < min_speed:
            failures.append(f"steady speed {speed:.3f} m/s below {min_speed:.2f} m/s")
        if metrics["self_collision"]["steps_frac"] > 0:
            failures.append("self-contact during the measured sprint")
    for failure in failures:
        print(f"[sprint] {failure}")
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+")
    parser.add_argument("--min-motor-use", type=float)
    parser.add_argument("--min-speed", type=float)
    parser.add_argument("--param6-motor-targets", action="store_true",
                        help="Check each thigh for >=60%% and each calf for 70–90%% loaded-stance use.")
    args = parser.parse_args()
    if args.min_motor_use is not None and not 0.0 <= args.min_motor_use <= 1.0:
        parser.error("--min-motor-use must be a fraction from 0 to 1")
    passed = True
    for d in args.directories:
        print("=====", d)
        passed = main(d, args.min_motor_use, args.min_speed, args.param6_motor_targets) and passed
    raise SystemExit(0 if passed else 1)
