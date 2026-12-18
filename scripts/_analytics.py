"""Sim2sim analytics: hardware-constraint and transfer-readiness diagnostics.

Opt-in via ``--analyze``; off, it costs one untaken branch per step.

Two logs at their natural rates:

* sim-rate    -- q, dq, desired torque (pre-clip), applied torque (post-clip)
                 and the instantaneous torque-speed bounds. Torque is computed
                 per physics step, so sampling it per policy step would alias.
* policy-rate -- raw and clipped actions, targets, commands, base state.

Desired and applied torque are recorded SEPARATELY: the gap between them is the
torque the policy asked for and the motor could not deliver, which is what makes
actuator saturation measurable. Either signal alone cannot show it.

Plots are written one file per joint under a folder per quantity, plus a vector
``report.pdf`` holding every figure.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import numpy as np


# Bound the sim-rate buffers so a runaway --duration cannot OOM the box
# (2 kHz * 60 s * 16 joints * 6 arrays is fine in RAM).
_MAX_SIM_ROWS = 4_000_000
_BUF_CHUNK = 1 << 16


class _Buf:
    """Append-only row buffer backed by one preallocated array.

    The array doubles when full: at the 2 kHz sim rate, per-step ``np.copy``
    allocations dominated the rollout loop. Only what the call sites use is
    implemented: len(), truthiness, asarray().
    """

    __slots__ = ("_a", "_n")

    def __init__(self) -> None:
        self._a = None
        self._n = 0

    def append(self, row) -> None:
        if self._a is None:
            r = np.asarray(row, dtype=np.float64)
            shape = ((_BUF_CHUNK,) if r.ndim == 0
                     else (_BUF_CHUNK,) + r.shape)
            self._a = np.empty(shape, dtype=np.float64)
        elif self._n == self._a.shape[0]:
            bigger = np.empty((self._a.shape[0] * 2,) + self._a.shape[1:],
                              dtype=np.float64)
            bigger[:self._n] = self._a[:self._n]
            self._a = bigger
        self._a[self._n] = row
        self._n += 1

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def __array__(self, dtype=None, copy=None):
        v = (self._a[:self._n] if self._a is not None
             else np.empty((0,), dtype=np.float64))
        if dtype is not None:
            v = v.astype(dtype, copy=False)
        return v

# Oscillation bands [Hz]. LOW is gait / body-bounce content; HIGH is
# controller-induced oscillation up to the 25 Hz policy Nyquist, which is what
# reads as buzzing or chatter on hardware.
_BAND_LOW = (0.5, 3.0)
_BAND_HIGH = (3.0, 25.0)

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _welch_bands(sig, fs, bands=(_BAND_LOW, _BAND_HIGH)):
    """Band RMS (physical units) + high-band power fraction via Welch PSD.

    Band RMS is duration-invariant, so numbers compare across runs of different
    lengths; the fraction says where the power lives. Fields are None when the
    signal is too short or scipy is missing -- never a misleading zero.
    """
    out = {"low_rms": None, "high_rms": None, "frac_high": None,
           "dominant_hz": None}
    sig = np.asarray(sig, dtype=np.float64)
    if sig.size < 64 or not np.all(np.isfinite(sig)):
        return out
    try:
        from scipy.signal import welch
    except ImportError:
        return out
    nper = int(min(sig.size, round(4.0 * fs)))
    f, P = welch(sig, fs=fs, window="hann", nperseg=nper,
                 noverlap=nper // 2, detrend="constant")
    band_rms = []
    for b_lo, b_hi in bands:
        m = (f >= b_lo) & (f < b_hi)
        band_rms.append(float(np.sqrt(_trapz(P[m], f[m]))) if m.any() else 0.0)
    m_tot = f >= 0.1
    total = float(_trapz(P[m_tot], f[m_tot])) if m_tot.any() else 0.0
    m_hi = (f >= _BAND_HIGH[0]) & (f < _BAND_HIGH[1])
    hi_pow = float(_trapz(P[m_hi], f[m_hi])) if m_hi.any() else 0.0
    out["low_rms"] = band_rms[0]
    out["high_rms"] = band_rms[1]
    out["frac_high"] = float(hi_pow / total) if total > 0 else 0.0
    if len(P) > 1:
        out["dominant_hz"] = float(f[int(np.argmax(P[1:])) + 1])
    return out


def _contact_state(normal, dt, on_n=5.0, off_n=1.0, min_dur_s=0.04):
    """Debounced stance mask from one foot's normal-force series.

    Hysteresis (on above 5 N, off below 1 N) plus removal of any stance or swing
    run shorter than ``min_dur_s`` (0.04 s): raw 1 N crossings chatter at
    standstill and would count as foot-lift events.
    """
    n = np.asarray(normal, dtype=np.float64)
    st = np.empty(len(n), dtype=bool)
    cur = bool(n[0] > on_n)
    for k in range(len(n)):
        if cur:
            if n[k] < off_n:
                cur = False
        elif n[k] > on_n:
            cur = True
        st[k] = cur
    min_len = max(1, int(round(min_dur_s / dt)))
    edges = np.flatnonzero(np.diff(st)) + 1
    bounds = np.concatenate([[0], edges, [len(st)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_len and a > 0:
            st[a:b] = st[a - 1]
    return st


def add_analytics_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--analyze", action="store_true",
        help="Record hardware-constraint and transfer-readiness diagnostics, "
             "then write CSVs, per-joint plots, report.pdf, metrics.json and "
             "summary.md. Off by default.")
    parser.add_argument(
        "--analyze-dir", type=str, default=None,
        help="Where the analysis goes. Default: "
             "analysis/sim2sim/<robot>_<scene>_<policy>_<timestamp>/")
    parser.add_argument(
        "--analyze-decim", type=int, default=1,
        help="Keep every Nth sim step in the sim-rate log (default 1 = all). "
             "Raise it for very long runs; torque peaks may be missed.")
    parser.add_argument(
        "--analyze-settle", type=float, default=0.0,
        help="Discard the first N seconds from every metric (the spawn drop "
             "pollutes peaks, landings and tracking). CSVs and plots keep "
             "the full run. Default 0 = no trim.")
    parser.add_argument(
        "--analyze-rewards", action=argparse.BooleanOptionalAction, default=True,
        help="With --analyze, recompute the run's reward terms using the real "
             "training reward functions and the weights from its env.yaml. "
             "Needs mjlab importable in the environment you run under; when it is "
             "not, the analysis says so rather than reporting zeros.")
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Skip the timeseries_*.csv dumps. np.savetxt formats every row "
             "as text and measured ~6%% of a rollout; a caller that reads "
             "only metrics.json should pass this.")
    parser.add_argument(
        "--plot-format", choices=("png", "pdf", "both", "none"), default="both",
        help="Per-joint plot files: raster, vector, both (default), or none "
             "(skip all plots and report.pdf — the wall-time win for batch "
             "sweeps; CSVs and metrics.json are still written).")
    parser.add_argument(
        "--plot-dpi", type=int, default=140, help="DPI for PNG plots.")
    # Electrical / thermal modelling. Without kt and winding resistance the
    # electrical numbers are not computable, so they are reported as n/a.
    parser.add_argument(
        "--motor-kt", type=float, default=None,
        help="Torque constant [N.m/A], MOTOR side. Enables copper-loss and "
             "bus-current estimates. Unset -> electrical metrics reported n/a.")
    parser.add_argument(
        "--motor-resistance", type=float, default=None,
        help="Winding resistance [ohm] per motor. Needed with --motor-kt.")
    parser.add_argument(
        "--bus-voltage", type=float, default=None,
        help="DC bus voltage [V], for the battery-current estimate.")
    parser.add_argument(
        "--i2t-limit", type=float, default=None,
        help="Per-joint thermal budget [N.m^2 s] over the run. Unset -> I2t is "
             "reported but not graded.")
    parser.add_argument(
        "--dtau-limit", type=float, default=None,
        help="Actuator torque-slew capability [N.m/s]. Unset -> dtau/dt is "
             "reported but not graded.")


def default_dir(robot: str, scene_path: str, policy_path: str) -> str:
    scene = os.path.splitext(os.path.basename(scene_path))[0]
    pol = os.path.basename(os.path.dirname(policy_path.rstrip("/"))) or "policy"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join("analysis", "sim2sim", f"{robot}_{scene}_{pol}_{stamp}")


class Analytics:
    """Accumulates the run, then writes CSVs / plots / metrics."""

    def __init__(self, *, out_dir, robot, joint_names, actuator, joint_range,
                 dt_sim, dt_policy, args, meta, rewards=None,
                 default_joint_pos=None) -> None:
        self.rewards = rewards
        self.rew_t: list = []
        self.rew_v: list = []
        self.dir = out_dir
        self.robot = robot
        self.names = list(joint_names)
        self.n = len(self.names)
        self.act = actuator
        self.jrange = np.asarray(joint_range, dtype=np.float64)  # (n, 2)
        self.dt_sim = float(dt_sim)
        self.dt_policy = float(dt_policy)
        self.decim = max(1, int(args.analyze_decim))
        self.fmt = args.plot_format
        self.dpi = int(args.plot_dpi)
        self.settle = float(getattr(args, "analyze_settle", 0.0) or 0.0)
        self.meta = dict(meta)
        if self.settle:
            self.meta["settle_s"] = self.settle
        self._default_qpos = (np.asarray(default_joint_pos, dtype=np.float64)
                              if default_joint_pos is not None else None)
        self._k = 0

        self.kt = args.motor_kt
        self.res = args.motor_resistance
        self.vbus = args.bus_voltage
        self.i2t_limit = args.i2t_limit
        self.no_csv = bool(getattr(args, "no_csv", False))
        self.dtau_limit = args.dtau_limit
        self.obs_names: list[str] = []
        self.obs_lo = None
        self.obs_hi = None
        self.obs: list = []
        self.contact_names: list[str] = []
        self.c_normal, self.c_tangent, self.c_slip = _Buf(), _Buf(), _Buf()
        self.c_nz = _Buf()
        self.foot_z = _Buf()         # per-foot site z, sim rate
        self.sc_cnt = _Buf()         # robot-robot contact count, sim rate
        self.sc_fmax = _Buf()        # max self-contact normal force, sim rate
        self.sc_clear = _Buf()       # min cross-leg clearance (m), sim rate
        self.base_xy: list = []      # base world xy, policy rate
        self.body_mass = float(meta.get("body_mass") or 0.0)
        self.t, self.q, self.dq = _Buf(), _Buf(), _Buf()
        self.tau_des, self.tau_app = _Buf(), _Buf()
        self.tau_lo, self.tau_hi = _Buf(), _Buf()
        # What MuJoCo actually applied (qfrc_actuator), read AFTER mj_step.
        # tau_app is what we asked for; MuJoCo clamps ctrl to the MJCF
        # ctrlrange/actuatorfrcrange, so a gap means the MJCF and the deploy
        # actuator model disagree.
        self.tau_actual = _Buf()
        self.pt, self.act_raw, self.act_clip, self.tgt = [], [], [], []
        self.cmd, self.base_v, self.base_w, self.base_z, self.base_rpy = [], [], [], [], []

    # ---------- recording ----------

    def log_applied_actual(self, qfrc) -> None:
        """MuJoCo's realised actuator force for the step just stepped."""
        self.tau_actual.append(qfrc)

    def log_sim(self, t, q, dq, tau_des, tau_app, lo, hi, contact=None,
                foot_z=None, self_contacts=None, contact_nz=None) -> bool:
        """One physics step. `contact` is (normal, tangential, slip) per foot.

        Contact and foot z ride the same decimation as the torques, so the logs
        stay row-aligned. `self_contacts` is (count, max_normal_force_N) of
        robot-robot pairs.
        """
        self._k += 1
        if (self._k - 1) % self.decim or len(self.t) >= _MAX_SIM_ROWS:
            return False
        if contact is not None:
            n, tg, sl = contact
            self.c_normal.append(n)
            self.c_tangent.append(tg)
            self.c_slip.append(sl)
        if contact_nz is not None:
            self.c_nz.append(contact_nz)
        if foot_z is not None:
            self.foot_z.append(foot_z)
        if self_contacts is not None:
            self.sc_cnt.append(int(self_contacts[0]))
            self.sc_fmax.append(float(self_contacts[1]))
            self.sc_clear.append(float(self_contacts[2])
                                 if len(self_contacts) > 2 else np.nan)
        self.t.append(t)
        self.q.append(q)
        self.dq.append(dq)
        self.tau_des.append(tau_des)
        self.tau_app.append(tau_app)
        self.tau_lo.append(lo)
        self.tau_hi.append(hi)
        return True

    def log_policy(self, t, raw, clipped, target, cmd, v_body, w_body, z, rpy,
                   pos_xy=None) -> None:
        self.pt.append(t)
        self.act_raw.append(np.copy(raw))
        self.act_clip.append(np.copy(clipped))
        self.tgt.append(np.copy(target))
        self.cmd.append(np.copy(cmd))
        self.base_v.append(np.copy(v_body))
        self.base_w.append(np.copy(w_body))
        self.base_z.append(float(z))
        self.base_rpy.append(np.copy(rpy))
        if pos_xy is not None:
            self.base_xy.append(np.copy(np.asarray(pos_xy, dtype=np.float64)))

    def set_obs_bounds(self, names_scales, widths, term_clips) -> None:
        """Build per-element clip bounds in the same space as the obs vector.

        deploy.yaml clips the RAW value then scales it, so the effective
        post-scale bound is clip * scale (every scale here is positive).
        """
        lo, hi, names = [], [], []
        for (nm, scale), w in zip(names_scales, widths):
            c = term_clips.get(nm)
            for j in range(w):
                names.append(f"{nm}[{j}]")
                if c is None:
                    lo.append(-np.inf)
                    hi.append(np.inf)
                else:
                    lo.append(c[0] * scale)
                    hi.append(c[1] * scale)
        self.obs_names = names
        self.obs_lo = np.asarray(lo, dtype=np.float64)
        self.obs_hi = np.asarray(hi, dtype=np.float64)

    def log_obs(self, obs_vec) -> None:
        self.obs.append(np.copy(np.asarray(obs_vec, dtype=np.float64)))

    def log_reward(self, t, values: dict) -> None:
        self.rew_t.append(t)
        self.rew_v.append(dict(values))

    # ---------- analysis ----------

    def _stack(self):
        A = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
        return (A(self.t), A(self.q), A(self.dq), A(self.tau_des),
                A(self.tau_app), A(self.tau_lo), A(self.tau_hi))

    def metrics(self) -> dict:
        t, q, dq, td, ta, lo, hi = self._stack()
        dt = self.dt_sim * self.decim

        # Settle trim: every metric ignores the first --analyze-settle
        # seconds (spawn drop). CSVs and plots keep the full run.
        C_N = np.asarray(self.c_normal) if self.c_normal else None
        C_T = np.asarray(self.c_tangent) if self.c_tangent else None
        C_S = np.asarray(self.c_slip) if self.c_slip else None
        C_NZ = (np.asarray(self.c_nz)
                if self.c_nz and len(self.c_nz) == len(t) else None)
        F_Z = (np.asarray(self.foot_z)
               if self.foot_z and len(self.foot_z) == len(t) else None)
        SC = (np.asarray(self.sc_cnt, dtype=np.float64)
              if self.sc_cnt and len(self.sc_cnt) == len(t) else None)
        SF = (np.asarray(self.sc_fmax, dtype=np.float64)
              if self.sc_fmax and len(self.sc_fmax) == len(t) else None)
        SL = (np.asarray(self.sc_clear, dtype=np.float64)
              if self.sc_clear and len(self.sc_clear) == len(t) else None)
        TA_actual = (np.asarray(self.tau_actual, dtype=np.float64)
                     if self.tau_actual else None)
        if self.settle > 0.0 and len(t) > 1:
            keep = t >= t[0] + self.settle
            if keep.sum() >= 16:
                if C_N is not None and len(C_N) == len(keep):
                    C_N, C_T, C_S = C_N[keep], C_T[keep], C_S[keep]
                if C_NZ is not None and len(C_NZ) == len(keep):
                    C_NZ = C_NZ[keep]
                if F_Z is not None:
                    F_Z = F_Z[keep]
                if SC is not None:
                    SC, SF = SC[keep], SF[keep]
                    if SL is not None:
                        SL = SL[keep]
                if TA_actual is not None and len(TA_actual) == len(keep):
                    TA_actual = TA_actual[keep]
                t, q, dq, td, ta, lo, hi = (
                    a[keep] for a in (t, q, dq, td, ta, lo, hi))
        T = max(t[-1] - t[0], 1e-9) if len(t) > 1 else 1e-9

        # Policy-rate arrays, trimmed the same way.
        P_t = np.asarray(self.pt, dtype=np.float64) if self.pt else None
        P_cmd = np.asarray(self.cmd) if self.pt else None
        P_v = np.asarray(self.base_v) if self.pt else None
        P_w = np.asarray(self.base_w) if self.pt else None
        P_z = np.asarray(self.base_z, dtype=np.float64) if self.pt else None
        P_rpy = np.asarray(self.base_rpy) if self.pt else None
        P_raw = np.asarray(self.act_raw) if self.pt else None
        P_clip = np.asarray(self.act_clip) if self.pt else None
        P_xy = (np.asarray(self.base_xy, dtype=np.float64)
                if self.pt and len(self.base_xy) == len(self.pt) else None)
        P_obs = (np.asarray(self.obs)
                 if self.pt and self.obs and len(self.obs) == len(self.pt)
                 else None)
        if P_t is not None and self.settle > 0.0 and len(P_t) > 1:
            keep = P_t >= P_t[0] + self.settle
            if keep.sum() >= 8:
                P_t, P_cmd, P_v, P_w, P_z, P_rpy, P_raw, P_clip = (
                    a[keep] for a in
                    (P_t, P_cmd, P_v, P_w, P_z, P_rpy, P_raw, P_clip))
                if P_xy is not None:
                    P_xy = P_xy[keep]
                if P_obs is not None:
                    P_obs = P_obs[keep]

        # Torque-limited = applied torque on the bound AND the policy wanted
        # more, which separates it from "asked for exactly the limit".
        eps = 1e-6
        _states = []
        clipped = (td > hi + eps) | (td < lo - eps)
        unmet = np.abs(td - ta)

        per = {}
        for i, nm in enumerate(self.names):
            eff = float(self.act.effort[i])
            rng = self.jrange[i]
            limited = np.isfinite(rng).all()
            margin = (np.minimum(q[:, i] - rng[0], rng[1] - q[:, i])
                      if limited else np.full(len(q), np.inf))
            dtau = np.diff(ta[:, i]) / dt if len(ta) > 1 else np.zeros(1)
            bands_dq = _welch_bands(dq[:, i], 1.0 / dt)
            bands_tau = _welch_bands(ta[:, i], 1.0 / dt)
            dev = None
            if (self._default_qpos is not None
                    and not nm.endswith("_wheel_joint")):
                dev = float(np.mean(np.abs(q[:, i] - self._default_qpos[i])))
            per[nm] = {
                "tau_peak": float(np.max(np.abs(ta[:, i]))),
                "tau_rms": float(np.sqrt(np.mean(ta[:, i] ** 2))),
                "tau_limit": eff,
                "tau_peak_frac_of_limit": float(np.max(np.abs(ta[:, i])) / eff) if eff else None,
                "saturated_frac": float(np.mean(clipped[:, i])),
                "unmet_torque_peak": float(np.max(unmet[:, i])),
                "unmet_torque_mean": float(np.mean(unmet[:, i])),
                "dq_peak": float(np.max(np.abs(dq[:, i]))),
                "no_load_speed": (float(self.act.v_nl[i])
                                  if np.isfinite(self.act.v_nl[i]) else None),
                "dq_peak_frac_of_no_load": (
                    float(np.max(np.abs(dq[:, i])) / self.act.v_nl[i])
                    if np.isfinite(self.act.v_nl[i]) else None),
                "joint_range": ([float(rng[0]), float(rng[1])] if limited
                                else None),
                "min_margin_to_stop": (float(np.min(margin)) if limited
                                       else None),
                "i2t": float(np.sum(ta[:, i] ** 2) * dt),
                "mech_power_peak": float(np.max(np.abs(ta[:, i] * dq[:, i]))),
                "mech_power_mean_abs": float(np.mean(np.abs(ta[:, i] * dq[:, i]))),
                "dtau_dt_peak": float(np.max(np.abs(dtau))),
                "dtau_dt_p99": float(np.percentile(np.abs(dtau), 99)),
                "dq_rms": float(np.sqrt(np.mean(dq[:, i] ** 2))),
                "dq_low_rms": bands_dq["low_rms"],
                "dq_high_rms": bands_dq["high_rms"],
                "dq_frac_high": bands_dq["frac_high"],
                "tau_high_rms": bands_tau["high_rms"],
                "q_dev_from_default_mean": dev,
            }

        contact = {}
        if C_N is not None and len(C_N):
            N = C_N
            Tg = C_T
            Sl = C_S
            touching = N > 1.0  # N; below this it is numerical noise, not load
            weight = self.body_mass * 9.81 if self.body_mass else None
            for i, nm in enumerate(self.contact_names):
                on = touching[:, i]
                # Friction utilisation |Ft| / (mu*Fn); >1 means the contact
                # cannot supply the tangential force the gait asks for.
                with np.errstate(divide="ignore", invalid="ignore"):
                    util = np.where(on, Tg[:, i] / np.maximum(
                        self.mu[i] * N[:, i], 1e-9), 0.0)
                # Steady-state load: skip the first 40% of the (already
                # settle-trimmed) window, so the post-command-onset accel
                # transient does not dominate load-share metrics. Asymmetry
                # during the initial accel is acceptable; sustained is not.
                _st = slice(int(len(on) * 0.4), None)
                on_st = on[_st]
                contact[nm] = {
                    "peak_normal_N": float(np.max(N[:, i])),
                    "mean_normal_when_loaded_N": float(np.mean(N[on, i])) if on.any() else 0.0,
                    "mean_normal_steady_N": (float(np.mean(N[_st, i][on_st]))
                                             if on_st.any() else 0.0),
                    "peak_normal_body_weights": (
                        float(np.max(N[:, i]) / weight) if weight else None),
                    "duty_factor": float(np.mean(on)),
                    "impulse_Ns": float(np.sum(N[:, i]) * dt),
                    "peak_tangential_N": float(np.max(Tg[:, i])),
                    # MuJoCo enforces |Ft| <= mu*Fn, so utilisation is capped at
                    # 1 and "p95 == 1.0" cannot fail a "< 1" test. The actionable
                    # number is the loaded time spent ON the cone, i.e. sliding.
                    "friction_utilisation_p95": float(np.percentile(util[on], 95))
                    if on.any() else 0.0,
                    "slipping_frac_of_stance": float(np.mean(util[on] > 0.99))
                    if on.any() else 0.0,
                    "slip_speed_mean_when_loaded": (
                        None if np.all(np.isnan(Sl[:, i]))
                        else (float(np.nanmean(Sl[on, i])) if on.any() else 0.0)),
                    "slip_distance_m": (
                        None if np.all(np.isnan(Sl[:, i]))
                        else float(np.nansum(Sl[:, i] * on) * dt)),
                    "mu": float(self.mu[i]),
                }
            tot = np.sum(N, axis=1)
            contact["_total"] = {
                "peak_normal_N": float(np.max(tot)),
                "mean_normal_N": float(np.mean(tot)),
                "body_weight_N": weight,
                "mean_over_body_weight": (float(np.mean(tot) / weight)
                                          if weight else None),
                "flight_frac": float(np.mean(~touching.any(axis=1))),
            }

        # ---- spectra: where the commanded effort actually lives ----
        # Energy at or above the control rate cannot survive real latency and
        # filtering, so it predicts chatter on hardware. Computed on the applied
        # torque and on the policy actions.
        fs_sim = 1.0 / dt
        spectra = {}
        if len(ta) > 32:
            def _band(sig, fs):
                sig = sig - sig.mean()
                f = np.fft.rfftfreq(len(sig), d=1.0 / fs)
                P = np.abs(np.fft.rfft(sig)) ** 2
                tot = P.sum() or 1.0
                nyq_ctrl = 0.5 / self.dt_policy   # 25 Hz at a 50 Hz policy
                return {
                    "dominant_hz": float(f[int(np.argmax(P[1:])) + 1]),
                    "frac_power_above_ctrl_nyquist": float(
                        P[f >= nyq_ctrl].sum() / tot),
                    "f": f, "P": P,
                }
            spectra["torque"] = {nm: _band(ta[:, i], fs_sim)
                                 for i, nm in enumerate(self.names)}
        if P_clip is not None and len(P_clip) > 32:
            A = P_clip
            fs_p = 1.0 / self.dt_policy
            spectra["action"] = {}
            for i, nm in enumerate(self.names[:A.shape[1]]):
                sig = A[:, i] - A[:, i].mean()
                f = np.fft.rfftfreq(len(sig), d=1.0 / fs_p)
                P = np.abs(np.fft.rfft(sig)) ** 2
                tot = P.sum() or 1.0
                spectra["action"][nm] = {
                    "dominant_hz": float(f[int(np.argmax(P[1:])) + 1]),
                    "frac_power_above_half_nyquist": float(
                        P[f >= 0.5 * f[-1]].sum() / tot),
                    "f": f, "P": P,
                }
        self._spectra = spectra

        # ---- observation-range occupancy ----
        obs_stats = {}
        if P_obs is not None and self.obs_lo is not None:
            O = P_obs
            lo = np.asarray(self.obs_lo, dtype=np.float64)
            hi = np.asarray(self.obs_hi, dtype=np.float64)
            k = min(O.shape[1], lo.size)
            at = (O[:, :k] <= lo[:k] + 1e-6) | (O[:, :k] >= hi[:k] - 1e-6)
            names = (self.obs_names[:k] if len(self.obs_names) >= k
                     else [f"obs_{i}" for i in range(k)])
            worst = int(np.argmax(at.mean(axis=0))) if k else 0
            obs_stats = {
                "at_clip_frac_overall": float(at.mean()),
                "worst_index": worst,
                "worst_name": names[worst] if k else None,
                "worst_at_clip_frac": float(at[:, worst].mean()) if k else 0.0,
                "per_index_at_clip_frac": at.mean(axis=0).tolist(),
            }

        # ---- electrical / thermal ----
        elec = {"kt": self.kt, "resistance_ohm": self.res,
                "bus_voltage_V": self.vbus}
        if self.kt and self.res:
            # Copper loss only: i = tau/kt at the motor. The knee's 2:1
            # reduction makes joint torque 2x motor torque, so its current
            # follows the MOTOR torque (approximated from the joint torque and
            # the per-joint ratio implied by effort_limit).
            i_motor = np.abs(ta) / float(self.kt)
            p_cu = (i_motor ** 2) * float(self.res)
            elec["copper_loss_mean_W"] = float(np.mean(np.sum(p_cu, axis=1)))
            elec["copper_loss_peak_W"] = float(np.max(np.sum(p_cu, axis=1)))
            elec["peak_phase_current_A"] = float(np.max(i_motor))
            p_elec = np.sum(np.abs(ta * dq), axis=1) + np.sum(p_cu, axis=1)
            elec["electrical_power_mean_W"] = float(np.mean(p_elec))
            elec["electrical_power_peak_W"] = float(np.max(p_elec))
            if self.vbus:
                elec["bus_current_mean_A"] = float(np.mean(p_elec) / self.vbus)
                elec["bus_current_peak_A"] = float(np.max(p_elec) / self.vbus)
        else:
            elec["note"] = ("kt / winding resistance unknown -- electrical and "
                            "thermal-loss numbers are NOT computable and are "
                            "reported as unavailable rather than guessed")

        # ---- cost of transport ----
        cot = {}
        if P_t is not None:
            v = P_v
            dist = float(np.mean(np.abs(v[:, 0])) * T)
            e_mech = float(np.sum(np.sum(np.abs(ta * dq), axis=1)) * dt)
            w = self.body_mass * 9.81 if self.body_mass else None
            cot = {
                "distance_m": dist,
                "mech_energy_J": e_mech,
                "mech_cot": (float(e_mech / (w * dist))
                             if w and dist > 1e-3 else None),
                "specific_energy_J_per_m_per_kg": (
                    float(e_mech / (dist * self.body_mass))
                    if self.body_mass and dist > 1e-3 else None),
            }

        # ---- did MuJoCo actually apply what we asked for? ----
        # tau_app is our clipped request; qfrc_actuator is what the sim realised
        # after its own ctrlrange / actuatorfrcrange clamp. A gap means the MJCF
        # and the deploy actuator model disagree, which is otherwise invisible.
        realised = {}
        if TA_actual is not None:
            TA = TA_actual
            k = min(len(TA), len(ta))
            diff = np.abs(TA[:k] - ta[:k])
            per_joint_max = diff.max(axis=0) if k else np.zeros(self.n)
            worst_i = int(np.argmax(per_joint_max)) if k else 0
            realised = {
                "max_abs_diff": float(per_joint_max.max()) if k else 0.0,
                "worst_joint": self.names[worst_i] if k else None,
                "worst_joint_max_diff": float(per_joint_max[worst_i]) if k else 0.0,
                "per_joint_max_diff": per_joint_max.tolist(),
                "samples_compared": int(k),
            }

        # ---- STANCE ASYMMETRY ----
        # SIGNED outward hip abduction per leg, relative to the model default.
        # dhav1w hips are UNMIRRORED: outward is (+,-,+,-) for (FL,FR,RL,RR)
        # -- see dhav1w_constants.INIT_STATE.
        #
        # `q_dev_from_default_mean` is mean(|q-default|) and so cannot see
        # asymmetry: a leg tucked 40 mrad in reads like one splayed 40 mrad out.
        # A coherent narrow stance moves all four legs the same way (the support
        # polygon scales, staying centred under the CoM); a twisted stance tucks
        # one leg while its diagonal splays, skewing the polygon. `spread`
        # (max-min over the four legs) separates the two; a mean does not.
        #
        # Reported per MOTION REGIME, not just at standstill: the defect is a
        # moving posture, so a standstill-only readout would miss it.
        stance = None
        if (self._default_qpos is not None
                and all(f"{L}_hip_joint" in self.names
                        for L in ("FL", "FR", "RL", "RR"))):
            _OUT = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}
            idx = {L: self.names.index(f"{L}_hip_joint") for L in _OUT}
            # signed outward deviation from default, per leg, per sim step
            dev_s = {L: (q[:, idx[L]] - self._default_qpos[idx[L]]) * _OUT[L]
                     for L in _OUT}
            # RAW angles too (target 0), not just deviation from default.
            q_hip_by_leg = {L: q[:, idx[L]] for L in _OUT}
            q_hip = np.stack([q_hip_by_leg[L] for L in ("FL", "FR", "RL", "RR")],
                             axis=1)
            D = np.stack([dev_s[L] for L in ("FL", "FR", "RL", "RR")], axis=1)
            spread = D.max(axis=1) - D.min(axis=1)
            # left-right and diagonal skew: the two ways a polygon goes
            # lopsided while the mean width stays put.
            lr = (dev_s["FL"] + dev_s["RL"]) / 2.0 - (dev_s["FR"] + dev_s["RR"]) / 2.0
            diag = (dev_s["FL"] + dev_s["RR"]) / 2.0 - (dev_s["FR"] + dev_s["RL"]) / 2.0

            # Motion regime from MEASURED body vx, interpolated from the policy
            # grid onto the sim grid. Measured, not commanded: a
            # commanded-but-stuck robot is standing, whatever the command says.
            vx_s = None
            if P_t is not None and P_v is not None and len(P_t) > 1:
                vx_s = np.interp(t, P_t, P_v[:, 0])
            still_th = 0.10
            regimes = {"all": np.ones(len(q), dtype=bool)}
            if vx_s is not None:
                regimes["still"] = np.abs(vx_s) < still_th
                regimes["fwd"] = vx_s >= still_th
                regimes["rev"] = vx_s <= -still_th

            # RAW |hip|, target ZERO for flat runs: the ABSOLUTE angle (default
            # +-0.03), not the deviation from default. `lr_skew` structurally
            # cannot see it -- the skew is a signed contrast, so a symmetric
            # outward splay cancels. Width and twist are independent defects
            # needing independent metrics.
            def _agg(mask):
                if mask.sum() < 8:
                    return None
                return {
                    "abduction_abs_mean": float(np.mean(np.abs(q_hip[mask]))),
                    "abduction_abs_max": float(np.max(np.abs(q_hip[mask]))),
                    "abduction_signed_mean": {
                        L: float(np.mean(q_hip_by_leg[L][mask])) for L in _OUT},
                    "spread_mean": float(np.mean(spread[mask])),
                    "spread_p95": float(np.percentile(spread[mask], 95)),
                    "spread_max": float(np.max(spread[mask])),
                    "lr_skew_abs_mean": float(np.mean(np.abs(lr[mask]))),
                    "diag_skew_abs_mean": float(np.mean(np.abs(diag[mask]))),
                    "outward_mean": {L: float(np.mean(dev_s[L][mask]))
                                     for L in _OUT},
                    "frac_of_run": float(mask.mean()),
                }

            stance = {k: _agg(v) for k, v in regimes.items()}
            stance["still_threshold_mps"] = still_th
            # Headline: worst spread over the two MOVING regimes.
            movers = [stance.get(k) for k in ("fwd", "rev")
                      if stance.get(k) is not None]
            stance["moving_spread_mean_worst"] = (
                max(mv["spread_mean"] for mv in movers) if movers else None)
            stance["moving_spread_p95_worst"] = (
                max(mv["spread_p95"] for mv in movers) if movers else None)

        power = np.sum(np.abs(ta * dq), axis=1)
        out = {
            "meta": self.meta,
            "duration_s": float(T),
            "stance": stance,
            "per_joint": per,
            "totals": {
                "mech_power_peak_W": float(np.max(power)),
                "mech_power_mean_W": float(np.mean(power)),
                "energy_J": float(np.sum(power) * dt),
                "any_saturation": bool(clipped.any()),
                "saturated_frac_worst_joint": float(np.max(np.mean(clipped, axis=0))),
            },
        }
        if realised:
            out["realised_torque_check"] = realised
        # ---- self-collision (robot-robot contact pairs) ----
        # Fed by SelfContactProbe. MuJoCo already filters joint-adjacent pairs,
        # so any count here is genuine leg-vs-leg / limb-vs-trunk; healthy = 0.
        if SC is not None and len(SC):
            out["self_collision"] = {
                "steps_frac": float(np.mean(SC > 0)),
                "max_simultaneous": int(np.max(SC)),
                "max_force_N": float(np.max(SF)),
                "pairs": self.meta.get("self_contact_pairs") or {},
            }
            if SL is not None and np.isfinite(SL).any():
                # Near-miss companion: the collision primitives are slimmer
                # than the visual meshes, so "no contact" can hide legs
                # crossing within millimetres.
                out["self_collision"]["min_clearance_m"] = float(np.nanmin(SL))
                out["self_collision"]["min_clearance_pair"] = (
                    self.meta.get("self_clearance_pair"))
        if contact:
            out["contact"] = contact
            # Landing impulses: force spikes at the touchdown edge, isolated
            # from the bulk stance load a plain peak would report.
            N = C_N
            on = N > 1.0
            land = {}
            for i, nm in enumerate(self.contact_names):
                edges = np.flatnonzero(on[1:, i] & ~on[:-1, i]) + 1
                peaks, rates = [], []
                win = max(1, int(round(0.05 / dt)))  # 50 ms after touchdown
                for e in edges:
                    seg = N[e:e + win, i]
                    if seg.size:
                        peaks.append(float(seg.max()))
                        rates.append(float(np.max(np.diff(seg, prepend=seg[0])) / dt))
                land[nm] = {
                    "n_landings": int(len(edges)),
                    "peak_landing_force_N": max(peaks) if peaks else 0.0,
                    "mean_landing_force_N": float(np.mean(peaks)) if peaks else 0.0,
                    "peak_force_rate_N_per_s": max(rates) if rates else 0.0,
                }
            out["landings"] = land
        if obs_stats:
            out["obs_range"] = obs_stats
        if cot:
            out["cost_of_transport"] = cot
        out["electrical"] = elec
        if spectra:
            out["spectra"] = {
                kind: {nm: {k: v for k, v in d.items() if k not in ("f", "P")}
                       for nm, d in per.items()}
                for kind, per in spectra.items()}
        if P_t is not None:
            cmd = P_cmd
            v = P_v
            w = P_w
            raw = P_raw
            clip_lim = self.meta.get("raw_action_clip")
            ex = v[:, 0] - cmd[:, 0]
            ey = v[:, 1] - cmd[:, 1]
            ez = w[:, 2] - cmd[:, 2]
            # Cross-axis coupling: velocity showing up on an axis whose
            # command is ~zero (e.g. yaw drift while commanded straight).
            cross = {}
            if np.all(np.abs(cmd[:, 0]) < 0.05):
                cross["vx_mean_abs_when_uncommanded"] = float(np.mean(np.abs(v[:, 0])))
            if np.all(np.abs(cmd[:, 1]) < 0.05):
                cross["vy_mean_abs_when_uncommanded"] = float(np.mean(np.abs(v[:, 1])))
            if np.all(np.abs(cmd[:, 2]) < 0.05):
                cross["wz_mean_abs_when_uncommanded"] = float(np.mean(np.abs(w[:, 2])))
            out["tracking"] = {
                "cmd_vx": float(cmd[0, 0]), "achieved_vx_mean": float(np.mean(v[:, 0])),
                "cmd_vy": float(cmd[0, 1]), "achieved_vy_mean": float(np.mean(v[:, 1])),
                "cmd_wz": float(cmd[0, 2]), "achieved_wz_mean": float(np.mean(w[:, 2])),
                "vx_error_mean": float(np.mean(ex)),
                "vy_error_mean": float(np.mean(ey)),
                "wz_error_mean": float(np.mean(ez)),
                "vx_err_rms": float(np.sqrt(np.mean(ex ** 2))),
                "vy_err_rms": float(np.sqrt(np.mean(ey ** 2))),
                "wz_err_rms": float(np.sqrt(np.mean(ez ** 2))),
                "cross_axis": cross,
            }
            out["actions"] = {
                "raw_abs_max": float(np.max(np.abs(raw))),
                "raw_clip": clip_lim,
                "at_clip_frac": (float(np.mean(np.abs(raw) >= abs(clip_lim) - 1e-6))
                                 if clip_lim else None),
            }

        # ---- pose-command tracking ----
        # base_z is WORLD z while the trained command is terrain-relative, so
        # height error is only meaningful on flat ground; the flag
        # (height_is_world_z) lets the aggregator grade accordingly.
        if (P_t is not None and self.meta.get("has_pose_cmd")
                and self.meta.get("cmd_pose") is not None):
            cp = [float(x) for x in self.meta["cmd_pose"]]
            nominal = self.meta.get("pose_nominal_height")
            if nominal is not None and self.meta.get("pose_height_is_deviation"):
                target_h = float(nominal) + cp[0]
            else:
                target_h = cp[0]  # legacy descriptors command absolute height
            h_err = P_z - target_h
            pitch_err = P_rpy[:, 1] - cp[1]
            roll_err = P_rpy[:, 0] - cp[2]
            out["pose_tracking"] = {
                "cmd_pose": cp,
                "target_height_m": float(target_h),
                "height_err_mean": float(np.mean(h_err)),
                "height_err_rms": float(np.sqrt(np.mean(h_err ** 2))),
                "pitch_err_mean": float(np.mean(pitch_err)),
                "pitch_err_rms": float(np.sqrt(np.mean(pitch_err ** 2))),
                "roll_err_mean": float(np.mean(roll_err)),
                "roll_err_rms": float(np.sqrt(np.mean(roll_err ** 2))),
                "height_is_world_z": True,
            }

        # ---- base oscillation bands ----
        if P_t is not None and len(P_t) > 64:
            fs_p = 1.0 / self.dt_policy
            out["base_motion"] = {
                "lin": {ax: _welch_bands(P_v[:, k], fs_p)
                        for k, ax in enumerate(("x", "y", "z"))},
                "ang": {ax: _welch_bands(P_w[:, k], fs_p)
                        for k, ax in enumerate(("x", "y", "z"))},
            }

        # ---- gait: debounced liftoff/touchdown events ----
        if C_N is not None and len(C_N) > 8:
            gait = {}
            rates = []
            for i, nm in enumerate(self.contact_names):
                st = _contact_state(C_N[:, i], dt)
                _states.append((nm, st))
                lifts = int(np.sum(st[:-1] & ~st[1:]))
                tds = int(np.sum(~st[:-1] & st[1:]))
                edges = np.flatnonzero(np.diff(st)) + 1
                bounds = np.concatenate([[0], edges, [len(st)]])
                swings = [(b - a) * dt for a, b in zip(bounds[:-1], bounds[1:])
                          if not st[a]]
                stances = [(b - a) * dt for a, b in zip(bounds[:-1], bounds[1:])
                           if st[a]]
                rate = float(lifts / T)
                rates.append(rate)
                gait[nm] = {
                    "n_liftoffs": lifts,
                    "n_touchdowns": tds,
                    "liftoffs_per_s": rate,
                    "mean_swing_s": float(np.mean(swings)) if swings else 0.0,
                    "mean_stance_s": float(np.mean(stances)) if stances else 0.0,
                    "stance_frac": float(np.mean(st)),
                }
            gait["_total"] = {
                "liftoffs_per_s_mean": float(np.mean(rates)),
                "liftoffs_per_s_max": float(np.max(rates)),
            }
            out["gait"] = gait

        # ---- feet oscillation (site z) ----
        if F_Z is not None and len(F_Z) > 64:
            fm = {}
            for i, nm in enumerate(self.contact_names):
                z = F_Z[:, i]
                if np.all(np.isnan(z)):
                    continue
                b = _welch_bands(z, 1.0 / dt)
                fm[nm] = {
                    "z_range_m": float(np.nanmax(z) - np.nanmin(z)),
                    "z_low_rms": b["low_rms"],
                    "z_high_rms": b["high_rms"],
                    "z_frac_high": b["frac_high"],
                }
            if fm:
                out["foot_motion"] = fm

        # ---- stability: drift, extreme attitude, fall flag ----
        # Fall detection is orientation-based (base z legitimately changes on
        # slopes/stairs): |roll| or |pitch| beyond 1 rad sustained for 0.2 s.
        if P_t is not None and len(P_t) > 1:
            roll = P_rpy[:, 0]
            pitch = P_rpy[:, 1]
            # Attitude is graded RELATIVE to the terrain the row spawned on: a
            # correct stand on a 45 deg ramp is already 0.785 rad of pitch (50
            # deg -> 0.873), so a flat 1.0 rad bar would read it as a fall.
            _ref = float((self.meta.get("scenario") or {}).get(
                "attitude_ref_pitch_abs_rad", 0.0))
            tip = (np.abs(roll) > 1.0) | (np.abs(pitch) - _ref > 1.0)
            fell, fell_at = False, None
            if tip.any():
                win = max(1, int(round(0.2 / self.dt_policy)))
                conv = np.convolve(tip.astype(float), np.ones(win), "valid")
                idx = np.flatnonzero(conv >= win)
                if idx.size:
                    fell = True
                    fell_at = float(P_t[idx[0]])
            yaw = np.unwrap(P_rpy[:, 2])
            stability = {
                "base_z_min": float(np.min(P_z)),
                "base_z_end": float(P_z[-1]),
                # Net height change over the MEASURED window; measuring from
                # the spawn would bake in the settle drop (init_pos_z sits a few
                # cm above the natural stance) as a systematic small descent.
                "climb_m": float(P_z[-1] - P_z[0]),
                "roll_abs_max": float(np.max(np.abs(roll))),
                "pitch_abs_max": float(np.max(np.abs(pitch))),
                "heading_drift_rad": float(yaw[-1] - yaw[0]),
                "fell": bool(fell),
                "fell_at_s": fell_at,
                "attitude_ref_pitch_abs_rad": _ref,
                "pitch_excess_over_ref_max": float(
                    np.max(np.abs(pitch)) - _ref),
            }
            if P_xy is not None and len(P_xy) > 1:
                dxy = P_xy[-1] - P_xy[0]
                Tp = max(P_t[-1] - P_t[0], 1e-9)
                stability["xy_displacement_m"] = float(np.hypot(dxy[0], dxy[1]))
                stability["xy_drift_m_per_10s"] = float(
                    np.hypot(dxy[0], dxy[1]) * 10.0 / Tp)
            out["stability"] = stability

        en = self._energy_block(
            t, ta, dq, dt, P_t, P_xy, P_v,
            (out.get("stability") or {}).get("fell_at_s"))
        if en:
            out["energy"] = en
        return out

    def _energy_block(self, t, ta, dq, dt, P_t, P_xy, P_v, fell_at):
        """Raw sums for a POOLED cost of transport.

        Ratios are NOT formed here: a standstill row has d ~ 0, so a per-row
        E/(m g d) is meaningless. A caller pooling rows forms
        sum(E) / (g * sum(m * d)) instead.

        `ta` is the clipped actuator torque this module grades everywhere else,
        so energy, tau_rms and the torque spectra read the same signal.
        Mechanical work counts every actuated joint INCLUDING the wheels:
        |tau * qdot| per joint.

        Two windows: `full` is the whole post-settle window; `prefall` stops at
        `stability.fell_at_s`, since a robot thrashing on its back is neither
        transport nor a gait (identical to `full` on a row that did not fall).

        |tau * qdot| is ~0 for a joint holding static torque, so mechanical
        energy cannot see a hip pressing outward at standstill; the tau^2
        integrals (a Joule-heating proxy, N^2 m^2 s) can.
        """
        if t is None or len(t) < 2 or ta is None or len(ta) != len(t):
            return None
        names = list(self.names)
        legs = np.array([not n.endswith("_wheel_joint") for n in names])
        hips = np.array(["hip" in n for n in names])
        mass = float(self.meta.get("robot_mass") or self.body_mass or 0.0)

        def _win(sim_keep, pol_keep):
            ta_w, dq_w = ta[sim_keep], dq[sim_keep]
            if len(ta_w) == 0:
                return None
            p = np.abs(ta_w * dq_w)
            path = None
            if P_xy is not None and pol_keep is not None:
                xy = P_xy[pol_keep]
                path = (float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
                        if len(xy) > 1 else 0.0)
            elif P_v is not None and pol_keep is not None:
                # Fallback: body-frame horizontal speed integrated at the
                # policy rate (only used when world xy was not logged).
                v = P_v[pol_keep]
                pdt = float(self.dt_policy)
                path = float(np.sum(np.hypot(v[:, 0], v[:, 1])) * pdt)
            win_s = float(len(ta_w) * dt)
            tsq = np.sum(ta_w ** 2, axis=0) * dt
            return {
                "window_s": win_s,
                "mech_energy_J": float(np.sum(p) * dt),
                "mech_energy_legs_J": float(np.sum(p[:, legs]) * dt),
                "mech_energy_wheels_J": float(np.sum(p[:, ~legs]) * dt),
                "path_xy_m": path,
                "tau_sq_int_legs": float(np.sum(tsq[legs])),
                "tau_sq_int_hips": float(np.sum(tsq[hips])),
                "tau_rms": {nm: float(np.sqrt(tsq[i] / max(win_s, 1e-9)))
                            for i, nm in enumerate(names)},
            }

        pol_all = (np.ones(len(P_t), dtype=bool) if P_t is not None
                   else None)
        full = _win(np.ones(len(t), dtype=bool), pol_all)
        if fell_at is None:
            pre = full
        else:
            pre = _win(t < float(fell_at),
                       (P_t <= float(fell_at)) if P_t is not None else None)
        return {"robot_mass_kg": mass, "fell_at_s": fell_at,
                "joints_legs": [n for n, k in zip(names, legs) if k],
                "full": full, "prefall": pre}

    def verdicts(self, m: dict) -> list[tuple[str, str, str]]:
        """(status, check, detail) rows for summary.md."""
        rows = []

        def add(ok, warn, name, detail):
            rows.append(("FAIL" if not ok else ("WARN" if warn else "PASS"), name, detail))

        worst = max(m["per_joint"].items(), key=lambda kv: kv[1]["saturated_frac"])
        f = worst[1]["saturated_frac"]
        add(f < 0.20, f >= 0.02, "Actuator saturation",
            f"worst joint {worst[0]} spends {f*100:.1f}% of the run on the "
            f"torque-speed bound (peak unmet {worst[1]['unmet_torque_peak']:.1f} N.m)")

        wj = max(m["per_joint"].items(),
                 key=lambda kv: kv[1]["dq_peak_frac_of_no_load"] or 0.0)
        fr = wj[1]["dq_peak_frac_of_no_load"]
        if fr is not None:
            add(fr < 1.0, fr >= 0.8, "Joint speed vs no-load speed",
                f"{wj[0]} peaks at {wj[1]['dq_peak']:.1f} rad/s = "
                f"{fr*100:.0f}% of its {wj[1]['no_load_speed']:.2f} rad/s no-load speed")

        lim = {k: v for k, v in m["per_joint"].items()
               if v["min_margin_to_stop"] is not None}
        if lim:
            mj = min(lim.items(), key=lambda kv: kv[1]["min_margin_to_stop"])
            mm = mj[1]["min_margin_to_stop"]
            add(mm > 0.0, mm < 0.05, "Joint-limit margin",
                f"{mj[0]} comes within {mm*1000:.0f} mrad of a hard stop")

        pj = max(m["per_joint"].items(), key=lambda kv: kv[1]["tau_peak_frac_of_limit"] or 0)
        pf = pj[1]["tau_peak_frac_of_limit"]
        add(pf <= 1.001, pf > 0.9, "Peak torque vs continuous limit",
            f"{pj[0]} peaks at {pj[1]['tau_peak']:.1f} N.m = {pf*100:.0f}% of "
            f"its {pj[1]['tau_limit']:.0f} N.m limit")

        a = m.get("actions")
        if a and a.get("at_clip_frac") is not None:
            add(a["at_clip_frac"] < 0.05, a["at_clip_frac"] > 0.0,
                "Action clip",
                f"{a['at_clip_frac']*100:.2f}% of raw actions sit on the "
                f"+-{a['raw_clip']:g} clip (max |a| = {a['raw_abs_max']:.1f})")

        c = m.get("contact")
        if c:
            feet = {k: v for k, v in c.items() if k != "_total"}
            pk = max(feet.items(), key=lambda kv: kv[1]["peak_normal_N"])
            bw = pk[1]["peak_normal_body_weights"]
            add(bw is None or bw < 5.0, bw is not None and bw >= 3.0,
                "Peak contact force",
                f"{pk[0]} peaks at {pk[1]['peak_normal_N']:.0f} N"
                + (f" = {bw:.1f} body weights" if bw else ""))
            sl = max(feet.items(),
                     key=lambda kv: kv[1]["slipping_frac_of_stance"])
            u = sl[1]["slipping_frac_of_stance"]
            add(u < 0.15, u > 0.05, "Foot slip",
                f"{sl[0]} is on the friction cone for {u*100:.0f}% of its "
                f"stance (mu={sl[1]['mu']:g})"
                + ("" if sl[1]['slip_distance_m'] is None
                   else f", sliding {sl[1]['slip_distance_m']*100:.0f} cm"))
            tot = c["_total"]
            if tot.get("mean_over_body_weight") is not None:
                r = tot["mean_over_body_weight"]
                add(0.7 < r < 1.4, not (0.85 < r < 1.15),
                    "Support consistency",
                    f"mean total normal force is {r:.2f} x body weight "
                    f"(should average ~1.0 in steady locomotion)")

        rz = m.get("realised_torque_check")
        if rz and rz["samples_compared"]:
            d = rz["max_abs_diff"]
            add(d < 1e-6, d >= 1e-6, "Requested vs realised torque",
                f"max |tau_app - qfrc_actuator| = {d:.3g} N.m on "
                f"{rz['worst_joint']}; a non-zero gap means the MJCF "
                "ctrlrange/actuatorfrcrange disagrees with the deploy "
                "actuator model")

        sp = m.get("spectra", {}).get("torque")
        if sp:
            wj = max(sp.items(),
                     key=lambda kv: kv[1]["frac_power_above_ctrl_nyquist"])
            fr = wj[1]["frac_power_above_ctrl_nyquist"]
            add(fr < 0.20, fr > 0.05, "Torque spectral content",
                f"{wj[0]} has {fr*100:.1f}% of its torque power above the "
                f"{0.5/self.dt_policy:.0f} Hz control Nyquist "
                f"(dominant {wj[1]['dominant_hz']:.0f} Hz) -- energy there "
                "cannot survive real latency and filtering")

        dj = max(m["per_joint"].items(), key=lambda kv: kv[1]["dtau_dt_peak"])
        dv = dj[1]["dtau_dt_peak"]
        if self.dtau_limit:
            add(dv < self.dtau_limit, dv > 0.8 * self.dtau_limit,
                "Torque slew rate",
                f"{dj[0]} peaks at {dv:.0f} N.m/s against a "
                f"{self.dtau_limit:.0f} N.m/s capability")
        else:
            rows.append(("INFO", "Torque slew rate",
                         f"{dj[0]} peaks at {dv:.0f} N.m/s "
                         "(no --dtau-limit given, so not graded)"))

        ob = m.get("obs_range")
        if ob:
            f = ob["worst_at_clip_frac"]
            add(f < 0.05, f > 0.0, "Observation range",
                f"index {ob['worst_index']} ({ob['worst_name']}) sits on its "
                f"training clip {f*100:.1f}% of the run; obs at the clip means "
                "the network is being driven out of distribution")

        if self.i2t_limit:
            ij = max(m["per_joint"].items(), key=lambda kv: kv[1]["i2t"])
            iv = ij[1]["i2t"]
            add(iv < self.i2t_limit, iv > 0.8 * self.i2t_limit,
                "Thermal budget (I2t)",
                f"{ij[0]} accumulates {iv:.0f} N.m^2 s against a "
                f"{self.i2t_limit:.0f} budget")

        tr = m.get("tracking")
        if tr:
            err = abs(tr["vx_error_mean"])
            rel = err / max(abs(tr["cmd_vx"]), 1e-6)
            add(rel < 0.25, rel > 0.10, "Forward-velocity tracking",
                f"commanded {tr['cmd_vx']:.2f} m/s, achieved "
                f"{tr['achieved_vx_mean']:.2f} m/s (mean error {err:.2f} m/s)")
        return rows

    # ---------- output ----------

    def write(self) -> str:
        os.makedirs(self.dir, exist_ok=True)
        t, q, dq, td, ta, lo, hi = self._stack()
        if not self.no_csv:
            self._write_csvs(t, q, dq, td, ta, lo, hi)
        m = self.metrics()
        if self.rewards is not None:
            m["rewards"] = self.rewards.report()
            self._write_reward_csv()
        with open(os.path.join(self.dir, "metrics.json"), "w") as f:
            json.dump(m, f, indent=2)
        if self.fmt != "none":
            try:
                self._plots(t, q, dq, td, ta, lo, hi)
            except Exception as exc:  # plotting must never lose the numbers
                print(f"[WARN] analytics: plotting failed ({exc}); CSV + metrics kept.")
        self._summary(m)
        return self.dir

    def _write_csvs(self, t, q, dq, td, ta, lo, hi) -> None:
        cols = ["t"]
        tags = ["q", "dq", "tau_des", "tau_app", "tau_min", "tau_max"]
        stack = [t, q, dq, td, ta, lo, hi]
        if self.tau_actual:
            TA = np.asarray(self.tau_actual, dtype=np.float64)
            k = min(len(TA), len(t))
            if k == len(t):
                tags.append("tau_actual")
                stack.append(TA[:k])
        for tag in tags:
            cols += [f"{tag}_{n}" for n in self.names]
        if self.c_normal and len(self.c_normal) == len(t):
            cols += [f"cn_{n}" for n in self.contact_names]
            cols += [f"ct_{n}" for n in self.contact_names]
            stack += [np.asarray(self.c_normal), np.asarray(self.c_tangent)]
        if self.foot_z and len(self.foot_z) == len(t):
            cols += [f"foot_z_{n}" for n in self.contact_names]
            stack.append(np.asarray(self.foot_z))
        data = np.column_stack(stack)
        np.savetxt(os.path.join(self.dir, "timeseries_sim.csv"), data,
                   delimiter=",", header=",".join(cols), comments="")
        if not self.pt:
            return
        pcols = (["t"] + [f"act_raw_{n}" for n in self.names]
                 + [f"act_clip_{n}" for n in self.names]
                 + [f"target_{n}" for n in self.names]
                 + ["cmd_vx", "cmd_vy", "cmd_wz", "v_x", "v_y", "v_z",
                    "w_x", "w_y", "w_z", "base_z", "roll", "pitch", "yaw"])
        pdata = np.column_stack([
            np.asarray(self.pt), np.asarray(self.act_raw), np.asarray(self.act_clip),
            np.asarray(self.tgt), np.asarray(self.cmd), np.asarray(self.base_v),
            np.asarray(self.base_w), np.asarray(self.base_z)[:, None],
            np.asarray(self.base_rpy)])
        if self.base_xy and len(self.base_xy) == len(self.pt):
            pcols += ["base_x", "base_y"]
            pdata = np.column_stack([pdata, np.asarray(self.base_xy)])
        np.savetxt(os.path.join(self.dir, "timeseries_policy.csv"), pdata,
                   delimiter=",", header=",".join(pcols), comments="")

    def _write_reward_csv(self) -> None:
        if not self.rew_v:
            return
        keys = sorted({k for row in self.rew_v for k in row})
        data = np.array([[row.get(k, np.nan) for k in keys] for row in self.rew_v])
        arr = np.column_stack([np.asarray(self.rew_t), data,
                               np.nansum(data, axis=1)])
        np.savetxt(os.path.join(self.dir, "timeseries_rewards.csv"), arr,
                   delimiter=",", header=",".join(["t"] + keys + ["total"]),
                   comments="")

    def _envelope(self, i, ax, dq_span):
        """Draw the DC-motor achievable region for joint i."""
        eff = float(self.act.effort[i])
        if not self.act.active[i]:
            ax.axhline(eff, color="crimson", lw=1.2, ls="--")
            ax.axhline(-eff, color="crimson", lw=1.2, ls="--",
                       label=f"flat cap +-{eff:.0f} N.m")
            return
        sat, v_nl = float(self.act.sat[i]), float(self.act.v_nl[i])
        vc = float(self.act.v_corner[i])
        v = np.linspace(-max(vc, dq_span) * 1.05, max(vc, dq_span) * 1.05, 400)
        vcl = np.clip(v, -vc, vc)
        top = np.minimum(sat * (1 - vcl / v_nl), eff)
        bot = np.maximum(sat * (-1 - vcl / v_nl), -eff)
        ax.fill_between(v, bot, top, color="tab:green", alpha=0.10,
                        label="deliverable")
        ax.plot(v, top, color="crimson", lw=1.4)
        ax.plot(v, bot, color="crimson", lw=1.4, label="motor envelope")
        ax.axvline(v_nl, color="gray", lw=0.9, ls=":")
        ax.axvline(-v_nl, color="gray", lw=0.9, ls=":",
                   label=f"no-load {v_nl:.1f} rad/s")

    def _plots(self, t, q, dq, td, ta, lo, hi) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        root = os.path.join(self.dir, "plots")
        pdf = PdfPages(os.path.join(self.dir, "report.pdf"))

        def save(fig, folder, name):
            d = os.path.join(root, folder)
            os.makedirs(d, exist_ok=True)
            if self.fmt in ("png", "both"):
                fig.savefig(os.path.join(d, name + ".png"), dpi=self.dpi,
                            bbox_inches="tight")
            if self.fmt in ("pdf", "both"):
                fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
            pdf.savefig(fig)
            plt.close(fig)

        for i, nm in enumerate(self.names):
            eff = float(self.act.effort[i])

            # torque vs time, with the instantaneous (speed-dependent) bound
            fig, ax = plt.subplots(figsize=(9, 3.4))
            ax.plot(t, td[:, i], color="tab:orange", lw=0.7, alpha=0.8,
                    label="desired")
            ax.plot(t, ta[:, i], color="tab:blue", lw=0.9, label="applied")
            ax.plot(t, hi[:, i], color="crimson", lw=0.8, ls="--",
                    label="instantaneous limit")
            ax.plot(t, lo[:, i], color="crimson", lw=0.8, ls="--")
            ax.axhline(eff, color="gray", lw=0.7, ls=":")
            ax.axhline(-eff, color="gray", lw=0.7, ls=":",
                       label=f"continuous +-{eff:.0f}")
            ax.set_xlabel("t [s]"); ax.set_ylabel("torque [N.m]")
            ax.set_title(f"{nm} — torque")
            ax.legend(fontsize=7, ncol=4); ax.grid(alpha=0.3)
            save(fig, "torque_time", nm)

            # Torque vs speed, with the achievable region. The APPLIED torque is
            # clipped by the same law that draws the envelope, so it lies inside
            # by construction; what the policy ASKED for can lie outside, and
            # that says the gait depends on torque the motor cannot make, at what
            # speed. Those samples are overlaid with a connector to what was
            # delivered.
            span = float(np.max(np.abs(dq[:, i])) or 1.0)
            outside = (td[:, i] > hi[:, i] + 1e-6) | (td[:, i] < lo[:, i] - 1e-6)
            if outside.any():
                span = max(span, float(np.max(np.abs(dq[outside, i]))))
            fig, ax = plt.subplots(figsize=(6.6, 4.8))
            self._envelope(i, ax, span)
            sc = ax.scatter(dq[:, i], ta[:, i], c=t, s=3, cmap="viridis",
                            alpha=0.65, linewidths=0,
                            label="applied (inside by construction)")
            fig.colorbar(sc, ax=ax, label="t [s]")
            if outside.any():
                from matplotlib.collections import LineCollection
                segs = [[(dq[k, i], td[k, i]), (dq[k, i], ta[k, i])]
                        for k in np.flatnonzero(outside)]
                ax.add_collection(LineCollection(
                    segs, colors="crimson", linewidths=0.5, alpha=0.5,
                    zorder=4))
                ax.scatter(dq[outside, i], td[outside, i], s=22, marker="x",
                           c="crimson", linewidths=1.0, zorder=5,
                           label=f"DEMANDED but not deliverable "
                                 f"({int(outside.sum())} pts, "
                                 f"max {np.max(np.abs(td[outside, i] - ta[outside, i])):.1f} N.m short)")
            ax.set_xlabel("joint velocity [rad/s]"); ax.set_ylabel("torque [N.m]")
            ax.set_title(f"{nm} — torque vs speed")
            ax.legend(fontsize=6.5, loc="best"); ax.grid(alpha=0.3)
            save(fig, "torque_speed", nm)

            # joint position against its hard stops
            fig, ax = plt.subplots(figsize=(9, 3.0))
            r0, r1 = self.jrange[i]
            ax.plot(t, q[:, i], color="tab:blue", lw=0.9)
            if np.isfinite([r0, r1]).all():
                ax.axhline(r0, color="crimson", lw=1.0, ls="--")
                ax.axhline(r1, color="crimson", lw=1.0, ls="--",
                           label="hard stop")
                ax.fill_between([t[0], t[-1]], r0, r1,
                                color="tab:green", alpha=0.06)
            ax.set_xlabel("t [s]"); ax.set_ylabel("q [rad]")
            ax.set_title(f"{nm} — position vs limits")
            ax.legend(fontsize=7); ax.grid(alpha=0.3)
            save(fig, "joint_pos", nm)

            # joint speed against the no-load speed
            fig, ax = plt.subplots(figsize=(9, 3.0))
            ax.plot(t, dq[:, i], color="tab:purple", lw=0.9)
            if self.act.active[i]:
                v_nl = float(self.act.v_nl[i])
                ax.axhline(v_nl, color="crimson", lw=1.0, ls="--")
                ax.axhline(-v_nl, color="crimson", lw=1.0, ls="--",
                           label=f"no-load +-{v_nl:.1f}")
                ax.legend(fontsize=7)
            ax.set_xlabel("t [s]"); ax.set_ylabel("dq [rad/s]")
            ax.set_title(f"{nm} — velocity")
            ax.grid(alpha=0.3)
            save(fig, "joint_vel", nm)

            # mechanical power
            fig, ax = plt.subplots(figsize=(9, 3.0))
            ax.plot(t, ta[:, i] * dq[:, i], color="tab:red", lw=0.8)
            ax.set_xlabel("t [s]"); ax.set_ylabel("P [W]")
            ax.set_title(f"{nm} — mechanical power")
            ax.grid(alpha=0.3)
            save(fig, "power", nm)

        # totals + tracking
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(t, np.sum(np.abs(ta * dq), axis=1), color="k", lw=0.9)
        ax.set_xlabel("t [s]"); ax.set_ylabel("P [W]")
        ax.set_title("total |mechanical power|"); ax.grid(alpha=0.3)
        save(fig, "power", "_total")

        if self.pt:
            pt = np.asarray(self.pt)
            cmd = np.asarray(self.cmd)
            v = np.asarray(self.base_v)
            w = np.asarray(self.base_w)
            for idx, (lbl, meas, unit) in enumerate([
                    ("vx", v[:, 0], "m/s"), ("vy", v[:, 1], "m/s"),
                    ("yaw_rate", w[:, 2], "rad/s")]):
                fig, ax = plt.subplots(figsize=(9, 3.0))
                ax.plot(pt, cmd[:, idx], color="crimson", lw=1.2, ls="--",
                        label="commanded")
                ax.plot(pt, meas, color="tab:blue", lw=1.0, label="achieved")
                ax.set_xlabel("t [s]"); ax.set_ylabel(f"{lbl} [{unit}]")
                ax.set_title(f"tracking — {lbl}")
                ax.legend(fontsize=8); ax.grid(alpha=0.3)
                save(fig, "tracking", lbl)

            raw = np.asarray(self.act_raw)
            fig, ax = plt.subplots(figsize=(9, 3.4))
            ax.plot(pt, np.max(np.abs(raw), axis=1), color="tab:orange", lw=1.0,
                    label="max |raw action|")
            clip_lim = self.meta.get("raw_action_clip")
            if clip_lim:
                ax.axhline(abs(clip_lim), color="crimson", lw=1.0, ls="--",
                           label=f"clip +-{clip_lim:g}")
            ax.set_xlabel("t [s]"); ax.set_ylabel("action")
            ax.set_title("action magnitude vs clip")
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
            save(fig, "saturation", "action_clip")

        # rewards: one panel per term plus the weighted total
        if self.rew_v:
            rt = np.asarray(self.rew_t)
            keys = sorted({k for row in self.rew_v for k in row})
            for k in keys:
                y = np.array([row.get(k, np.nan) for row in self.rew_v])
                fig, ax = plt.subplots(figsize=(9, 2.8))
                ax.plot(rt, y, color="tab:green", lw=0.9)
                ax.axhline(0.0, color="gray", lw=0.7)
                ax.set_xlabel("t [s]"); ax.set_ylabel("weighted reward")
                ax.set_title(f"reward — {k}")
                ax.grid(alpha=0.3)
                save(fig, "rewards", k)
            tot = np.array([sum(v for v in row.values()) for row in self.rew_v])
            fig, ax = plt.subplots(figsize=(9, 3.2))
            ax.plot(rt, tot, color="k", lw=1.0)
            ax.axhline(0.0, color="gray", lw=0.7)
            ax.set_xlabel("t [s]"); ax.set_ylabel("weighted reward")
            ax.set_title("total step reward"); ax.grid(alpha=0.3)
            save(fig, "rewards", "_total")

            contrib = {k: float(np.nansum([row.get(k, 0.0) for row in self.rew_v]))
                       for k in keys}
            order = sorted(contrib, key=lambda k: contrib[k])
            fig, ax = plt.subplots(figsize=(8, 4.4))
            ax.barh(range(len(order)), [contrib[k] for k in order],
                    color=["tab:red" if contrib[k] < 0 else "tab:green"
                           for k in order])
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order, fontsize=8)
            ax.set_xlabel("summed weighted reward over the run")
            ax.set_title("reward contribution by term")
            ax.grid(alpha=0.3, axis="x")
            save(fig, "rewards", "_contribution")

        # contacts: per-foot force, friction utilisation, gait diagram
        if self.c_normal:
            N = np.asarray(self.c_normal)
            Tg = np.asarray(self.c_tangent)
            Sl = np.asarray(self.c_slip)
            weight = self.body_mass * 9.81 if self.body_mass else None
            for i, nm in enumerate(self.contact_names):
                fig, axes = plt.subplots(2, 1, figsize=(9, 5.0), sharex=True)
                axes[0].plot(t, N[:, i], color="tab:blue", lw=0.8, label="normal")
                axes[0].plot(t, Tg[:, i], color="tab:orange", lw=0.8,
                             label="tangential")
                if weight:
                    axes[0].axhline(weight, color="gray", lw=0.8, ls=":",
                                    label="1 body weight")
                axes[0].set_ylabel("force [N]")
                axes[0].set_title(f"{nm} — contact force")
                axes[0].legend(fontsize=7, ncol=3); axes[0].grid(alpha=0.3)

                on = N[:, i] > 1.0
                with np.errstate(divide="ignore", invalid="ignore"):
                    util = np.where(on, Tg[:, i] / np.maximum(
                        self.mu[i] * N[:, i], 1e-9), np.nan)
                axes[1].plot(t, util, color="tab:red", lw=0.8)
                axes[1].axhline(1.0, color="crimson", lw=1.0, ls="--",
                                label=f"slip threshold (mu={self.mu[i]:g})")
                axes[1].set_ylim(0, max(1.5, float(np.nanmax(util) or 1.5) * 1.1))
                axes[1].set_xlabel("t [s]")
                axes[1].set_ylabel("|Ft| / (mu Fn)")
                axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
                save(fig, "contacts", nm)

            fig, ax = plt.subplots(figsize=(9, 3.2))
            ax.plot(t, np.sum(N, axis=1), color="k", lw=0.9, label="sum of normals")
            if weight:
                ax.axhline(weight, color="crimson", lw=1.0, ls="--",
                           label="body weight")
            ax.set_xlabel("t [s]"); ax.set_ylabel("force [N]")
            ax.set_title("total normal contact force")
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
            save(fig, "contacts", "_total")

            # Gait diagram: stance bands per foot.
            fig, ax = plt.subplots(figsize=(9, 2.6))
            for i, nm in enumerate(self.contact_names):
                on = N[:, i] > 1.0
                ax.fill_between(t, i + 0.05, i + 0.95, where=on,
                                step="mid", color="tab:blue", alpha=0.75)
            ax.set_yticks(np.arange(len(self.contact_names)) + 0.5)
            ax.set_yticklabels(self.contact_names, fontsize=8)
            ax.set_xlabel("t [s]"); ax.set_title("gait diagram (stance shaded)")
            ax.grid(alpha=0.3, axis="x")
            save(fig, "contacts", "_gait")

            if np.any(np.nan_to_num(Sl) > 0):
                fig, ax = plt.subplots(figsize=(9, 3.0))
                for i, nm in enumerate(self.contact_names):
                    on = N[:, i] > 1.0
                    ax.plot(t, np.where(on, Sl[:, i], np.nan), lw=0.8, label=nm)
                ax.set_xlabel("t [s]"); ax.set_ylabel("slip speed [m/s]")
                ax.set_title("foot slip while loaded")
                ax.legend(fontsize=7, ncol=4); ax.grid(alpha=0.3)
                save(fig, "contacts", "_slip")

        # spectra: one panel per joint, control-Nyquist marked
        sp = getattr(self, "_spectra", {})
        nyq = 0.5 / self.dt_policy
        for kind, per in sp.items():
            for nm, d in per.items():
                f, P = d.get("f"), d.get("P")
                if f is None or len(f) < 4:
                    continue
                fig, ax = plt.subplots(figsize=(8, 3.0))
                ax.semilogy(f[1:], np.maximum(P[1:], 1e-20), color="tab:blue",
                            lw=0.8)
                ax.axvline(nyq, color="crimson", lw=1.0, ls="--",
                           label=f"control Nyquist {nyq:.0f} Hz")
                ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("power")
                ax.set_title(f"{nm} — {kind} spectrum")
                ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
                save(fig, f"spectra_{kind}", nm)

        # torque slew
        fig, ax = plt.subplots(figsize=(9, 3.4))
        dtau = np.diff(ta, axis=0) / (self.dt_sim * self.decim)
        ax.bar(range(self.n), np.max(np.abs(dtau), axis=0), color="tab:purple",
               alpha=0.85)
        if self.dtau_limit:
            ax.axhline(self.dtau_limit, color="crimson", lw=1.0, ls="--",
                       label="slew capability")
            ax.legend(fontsize=8)
        ax.set_xticks(range(self.n))
        ax.set_xticklabels(self.names, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("peak |dtau/dt| [N.m/s]")
        ax.set_title("torque slew rate"); ax.grid(alpha=0.3, axis="y")
        save(fig, "saturation", "torque_slew")

        # observation-range occupancy
        if self.obs and self.obs_lo is not None:
            O = np.asarray(self.obs)
            lo_o = np.asarray(self.obs_lo, dtype=np.float64)
            hi_o = np.asarray(self.obs_hi, dtype=np.float64)
            k = min(O.shape[1], lo_o.size)
            at = ((O[:, :k] <= lo_o[:k] + 1e-6) |
                  (O[:, :k] >= hi_o[:k] - 1e-6)).mean(axis=0)
            fig, ax = plt.subplots(figsize=(10, 3.4))
            ax.bar(range(k), at * 100.0, color="tab:orange", alpha=0.85)
            ax.set_xlabel("observation index")
            ax.set_ylabel("% of run on the training clip")
            ax.set_title("observation-range occupancy (high = policy driven OOD)")
            ax.grid(alpha=0.3, axis="y")
            save(fig, "obs_range", "at_clip")

            fig, ax = plt.subplots(figsize=(10, 3.4))
            ax.plot(range(k), O[:, :k].min(axis=0), color="tab:blue", lw=0.9,
                    label="min over run")
            ax.plot(range(k), O[:, :k].max(axis=0), color="tab:red", lw=0.9,
                    label="max over run")
            ax.plot(range(k), lo_o[:k], color="k", lw=0.8, ls="--",
                    label="training clip")
            ax.plot(range(k), hi_o[:k], color="k", lw=0.8, ls="--")
            ax.set_xlabel("observation index"); ax.set_ylabel("value")
            ax.set_title("observation range vs training clip")
            ax.legend(fontsize=7); ax.grid(alpha=0.3)
            save(fig, "obs_range", "envelope")

        frac = np.mean((td > hi + 1e-6) | (td < lo - 1e-6), axis=0)
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.bar(range(self.n), frac * 100.0, color="tab:red", alpha=0.8)
        ax.set_xticks(range(self.n))
        ax.set_xticklabels(self.names, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("% of run on the torque bound")
        ax.set_title("actuator saturation by joint"); ax.grid(alpha=0.3, axis="y")
        save(fig, "saturation", "torque_bound")

        pdf.close()

    def _summary(self, m: dict) -> None:
        rows = self.verdicts(m)
        graded = [r for r in rows if r[0] in ("PASS", "WARN", "FAIL")]
        worst = "FAIL" if any(r[0] == "FAIL" for r in graded) else (
            "WARN" if any(r[0] == "WARN" for r in graded) else "PASS")
        L = [f"# sim2sim analysis — {self.robot}", ""]
        L.append(f"**Overall: {worst}**")
        L.append("")
        for k, v in self.meta.items():
            L.append(f"- {k}: `{v}`")
        L.append(f"- duration: {m['duration_s']:.2f} s")
        L += ["", "## Hardware constraints", "",
              "| | check | detail |", "|---|---|---|"]
        for st, name, detail in rows:
            L.append(f"| {st} | {name} | {detail} |")
        tot = m["totals"]
        L += ["", "## Totals", "",
              f"- peak mechanical power: {tot['mech_power_peak_W']:.0f} W",
              f"- mean mechanical power: {tot['mech_power_mean_W']:.0f} W",
              f"- mechanical energy: {tot['energy_J']:.0f} J", ""]
        L += ["## Per joint", "",
              "| joint | peak tau | % of limit | saturated | peak dq | "
              "% of no-load | min margin to stop | I2t |",
              "|---|---|---|---|---|---|---|---|"]
        for nm, d in m["per_joint"].items():
            pf = d["tau_peak_frac_of_limit"]
            vf = d["dq_peak_frac_of_no_load"]
            L.append(
                f"| {nm} | {d['tau_peak']:.1f} N.m | "
                f"{'' if pf is None else f'{pf*100:.0f}%'} | "
                f"{d['saturated_frac']*100:.1f}% | {d['dq_peak']:.1f} rad/s | "
                f"{'' if vf is None else f'{vf*100:.0f}%'} | "
                + ("n/a | " if d['min_margin_to_stop'] is None
                   else f"{d['min_margin_to_stop']*1000:.0f} mrad | ")
                + f"{d['i2t']:.0f} |")
        c = m.get("contact")
        if c:
            L += ["", "## Contacts", "",
                  "| foot | peak normal | body wts | duty | impulse | "
                  "peak tangential | on friction cone | slip |",
                  "|---|---|---|---|---|---|---|---|"]
            for nm, d in c.items():
                if nm == "_total":
                    continue
                bw = d["peak_normal_body_weights"]
                L.append(
                    f"| {nm} | {d['peak_normal_N']:.0f} N | "
                    f"{'' if bw is None else f'{bw:.1f}'} | "
                    f"{d['duty_factor']*100:.0f}% | {d['impulse_Ns']:.1f} N.s | "
                    f"{d['peak_tangential_N']:.0f} N | "
                    f"{d['slipping_frac_of_stance']*100:.0f}% of stance | "
                    
                    + ("n/a |" if d['slip_distance_m'] is None
                       else f"{d['slip_distance_m']*100:.1f} cm |"))
            t_ = c["_total"]
            L += ["", f"- flight phase (no foot loaded): "
                  f"{t_['flight_frac']*100:.1f}% of the run"]
            if t_.get("mean_over_body_weight") is not None:
                L.append(f"- mean total normal force: "
                         f"{t_['mean_over_body_weight']:.2f} x body weight")

        ct_ = m.get("cost_of_transport")
        if ct_:
            L += ["", "## Efficiency", ""]
            L.append(f"- distance: {ct_['distance_m']:.1f} m, "
                     f"mechanical energy {ct_['mech_energy_J']:.0f} J")
            if ct_.get("mech_cot") is not None:
                L.append(f"- mechanical cost of transport: {ct_['mech_cot']:.3f} "
                         f"(E / (m g d))")
            if ct_.get("specific_energy_J_per_m_per_kg") is not None:
                L.append(f"- specific energy: "
                         f"{ct_['specific_energy_J_per_m_per_kg']:.2f} J/m/kg")
        el = m.get("electrical") or {}
        if el.get("note"):
            L.append(f"- electrical: {el['note']}")
        elif el.get("electrical_power_mean_W") is not None:
            L.append(f"- electrical power: {el['electrical_power_mean_W']:.0f} W "
                     f"mean, {el['electrical_power_peak_W']:.0f} W peak "
                     f"(copper loss {el['copper_loss_mean_W']:.0f} W mean)")
            if el.get("bus_current_mean_A") is not None:
                L.append(f"- bus current: {el['bus_current_mean_A']:.1f} A mean, "
                         f"{el['bus_current_peak_A']:.1f} A peak")

        ld = m.get("landings")
        if ld:
            L += ["", "## Landings", "",
                  "| foot | landings | peak landing force | mean | peak dF/dt |",
                  "|---|---|---|---|---|"]
            for nm, d in ld.items():
                L.append(f"| {nm} | {d['n_landings']} | "
                         f"{d['peak_landing_force_N']:.0f} N | "
                         f"{d['mean_landing_force_N']:.0f} N | "
                         f"{d['peak_force_rate_N_per_s']:.0f} N/s |")

        r = m.get("rewards")
        L += ["", "## Rewards", ""]
        if not r:
            L.append("Not recomputed (`--analyze-rewards` not requested).")
        elif not r["available"]:
            L.append(f"**Not recomputed:** {r['error']}")
            L.append("")
            L.append("No reward numbers are reported rather than reporting "
                     "wrong ones.")
        else:
            L.append("Recomputed with the run's own reward functions and the "
                     "weights from its `params/env.yaml`.")
            L += ["", f"**Total return: {r['total_return']:.2f}** "
                  f"(sum of weighted terms x dt over {m['duration_s']:.1f} s)", ""]
            L += ["| term | weight | mean weighted | return |",
                  "|---|---|---|---|"]
            for k in sorted(r["return_by_term"],
                            key=lambda k: r["return_by_term"][k]):
                L.append(f"| {k} | {r['weights'].get(k, float('nan')):g} | "
                         f"{r['mean_by_term'].get(k, 0.0):+.4f} | "
                         f"{r['return_by_term'][k]:+.3f} |")
            if r["unavailable"]:
                L += ["", "Terms that could NOT be recomputed (reported as "
                      "unavailable, never as zero):", ""]
                for k, why in r["unavailable"].items():
                    L.append(f"- `{k}` — {why}")
        L.append("")
        with open(os.path.join(self.dir, "summary.md"), "w") as f:
            f.write("\n".join(L))
