"""Actuator torque-speed model for the sim2sim recorders.

Reproduces mjlab's ``DcMotorActuator`` law bit-for-bit, from
``mjlab/actuator/dc_actuator.py::dc_motor_clip``::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
    tau      = clamp(tau_desired, tau_min, tau_max)

The law is asymmetric, so a symmetric magnitude cap cannot express it: at the
no-load speed the motor can still BRAKE at full torque but can no longer DRIVE
at all. The achievable region in (dq, tau) is a parallelogram clipped by
+-effort_limit, not a rectangle.

Everything here is JOINT-side -- the space mjlab clips in. A geared joint such
as the DHAV-1 knee (2:1 after the actuator) reports 2x the motor torque and
half the motor speed.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

# Fallback table, mirroring xterra_loco/mjlab/assets/*/‌*_constants.py, used only
# when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a
# substring of the joint name. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # Leg actuator, organiser's dyno curve as a chord (changelog 36,
    # dhav1w_constants.py): 38.71 N.m plateau to 9.94 rad/s, zero at 24.34.
    # sat 65.42 here; the 38.71 cap is the joint's effort_limit.
    "_hip_joint": (65.42, 24.3353),
    "_thigh_joint": (65.42, 24.3353),
    "_calf_joint": (130.84, 12.1677),  # 2:1 reduction after the motor
    # PLACEHOLDER until the DHAV-1W actuator report lands: 14 N.m stall is
    # measured, the 45 rad/s no-load speed is pinned to the wheel command clip.
    "_wheel_joint": (14.0, 45.0),
}


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("auto", "dcmotor", "ideal"), default="auto",
        help="Torque limit law. 'auto' (default) uses the DC motor torque-speed "
             "curve whenever the checkpoint or the fallback table defines one, "
             "else the flat effort cap. 'ideal' forces the flat cap, which is "
             "what runs before 2026-07-23 used -- pass it to reproduce them.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


# cl 66e: organiser joint speed limit, motor side (hip/thigh 19.03 rad/s, knee
# half). XTERRA_EVAL_LEG_SPEED_CAP=0 evaluates with the old law.
# cl 66m: default OFF (torque curve only); XTERRA_EVAL_LEG_SPEED_CAP=19.0315 re-enables.
LEG_SPEED_CAP = float(os.environ.get("XTERRA_EVAL_LEG_SPEED_CAP", "") or 0.0)


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.source = ["none"] * n

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []
        d_brk = block.get("brake_law") or []
        # 2026-12-03 (train_braking / stage 9): organisers' quadratic DRIVING curve per joint
        # ("drive_curve": "quadratic"; the older name "organiser_quadratic" is still read) + droop BRAKING (brake_knee_frac / brake_min_frac:
        # full effort to knee*v_nl, linear down to min*effort at v_nl, flat after).
        d_drive = block.get("drive_curve") or []
        d_bknee = block.get("brake_knee_frac") or []
        d_bmin = block.get("brake_min_frac") or []
        self.org_drive = np.array([i < len(d_drive) and d_drive[i] in ("quadratic", "organiser_quadratic") for i in range(n)], dtype=bool)
        self.brake_knee = np.array([float(d_bknee[i]) if i < len(d_bknee) and d_bknee[i] is not None else np.nan for i in range(n)])
        self.brake_min = np.array([float(d_bmin[i]) if i < len(d_bmin) and d_bmin[i] is not None else np.nan for i in range(n)])
        # cl 51: joints whose braking side mirrors the driving curve;
        # cl 54: "flipq" = the organisers' quadratic curve, mirrored.
        self.flip = np.array([i < len(d_brk) and d_brk[i] in ("flip", "flipq") for i in range(n)], dtype=bool)
        self.quad = np.array([i < len(d_brk) and d_brk[i] == "flipq" for i in range(n)], dtype=bool)
        # cl 67: "quadlin" = quadratic curve driving, linear curve braking.
        self.quadlin = np.array([i < len(d_brk) and d_brk[i] == "quadlin" for i in range(n)], dtype=bool)
        # XTERRA_EVAL_LEG_BRAKE=flip|flipq|quadlin|flat overrides the descriptor for
        # the leg joints (e.g. to test an older checkpoint under the organisers' rule).
        ovr = (os.environ.get("XTERRA_EVAL_LEG_BRAKE", "") or "").strip().lower()
        if ovr in ("flip", "flipq", "quadlin", "flat", "droop"):
            for i, jn in enumerate(self.names):
                if "wheel" not in jn:
                    self.flip[i] = ovr in ("flip", "flipq")
                    self.quad[i] = ovr == "flipq"
                    self.quadlin[i] = ovr == "quadlin"
                    if ovr == "droop":
                        # 2026-12-03: organisers' quadratic driving + droop braking
                        self.org_drive[i] = True
                        if not np.isfinite(self.brake_knee[i]):
                            self.brake_knee[i] = 0.25
                        if not np.isfinite(self.brake_min[i]):
                            self.brake_min[i] = 0.50
                    else:
                        # the named law ONLY: drop any droop / drive_curve from deploy.yaml
                        self.org_drive[i] = False
                        self.brake_knee[i] = np.nan
                        self.brake_min[i] = np.nan
        # 2026-12-03: change the droop shape at evaluation time (joints that have droop)
        _kn = (os.environ.get("XTERRA_EVAL_BRAKE_KNEE_FRAC", "") or "").strip()
        _mn = (os.environ.get("XTERRA_EVAL_BRAKE_MIN_FRAC", "") or "").strip()
        if _kn:
            self.brake_knee[np.isfinite(self.brake_knee)] = float(_kn)
        if _mn:
            self.brake_min[np.isfinite(self.brake_min)] = float(_mn)

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] == "dc_motor"
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        # Corner speed where the sloped curve meets the continuous cap.
        with np.errstate(invalid="ignore", divide="ignore"):
            self.v_corner = np.where(
                self.active, self.v_nl * (1.0 + self.effort / self.sat), np.inf)

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        hi = self.effort.copy()
        lo = -self.effort.copy()
        if self.any_dc:
            a = self.active
            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])
            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])
            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
            f = a & self.flip & ~self.quad
            if f.any():
                g = np.clip(self.sat[f] * (1.0 - np.abs(dq[f]) / self.v_nl[f]), 0.0, None)
                g = np.minimum(g, self.effort[f])
                hi[f], lo[f] = g, -g
            q = a & self.quad
            if q.any():
                # organisers' curve (dhav1w_constants.quad_brake_clip)
                k = 24.3353 / self.v_nl[q]
                m = self.sat[q] / (65.42 * k)
                w = k * np.abs(dq[q])
                g = np.clip(m * k * (53.34 - 0.9759 * w - 0.04997 * w * w), 0.0, None)
                g = np.minimum(g, self.effort[q])
                if LEG_SPEED_CAP > 0.0:
                    # cl 66e: no driving torque past the joint speed limit
                    # (hip/thigh 19.03, knee 9.52 rad/s); braking unchanged
                    gd = g * np.clip((LEG_SPEED_CAP - w) / 0.5, 0.0, 1.0)
                    hi[q] = np.where(dq[q] > 0.0, gd, g)
                    lo[q] = -np.where(dq[q] < 0.0, gd, g)
                else:
                    hi[q], lo[q] = g, -g
            ql = a & self.quadlin
            if ql.any():
                # cl 67 (dhav1w_constants.quadlin_clip): quadratic driving, linear braking
                k = 24.3353 / self.v_nl[ql]
                m = self.sat[ql] / (65.42 * k)
                w = k * np.abs(dq[ql])
                g_drive = np.minimum(np.clip(m * k * (53.34 - 0.9759 * w - 0.04997 * w * w), 0.0, None),
                                     self.effort[ql])
                g_brake = np.minimum(np.clip(self.sat[ql] * (1.0 - np.abs(dq[ql]) / self.v_nl[ql]), 0.0, None),
                                     self.effort[ql])
                hi[ql] = np.where(dq[ql] >= 0.0, g_drive, g_brake)
                lo[ql] = -np.where(dq[ql] > 0.0, g_brake, g_drive)
            od = a & self.org_drive
            if od.any():
                # organisers' DYNO motoring curve: s = effort/38.71, k = 24.3353/v_nl
                w = (24.3353 / self.v_nl[od]) * np.abs(dq[od])
                g = (self.effort[od] / 38.71) * np.clip(53.34 - 0.9759 * w - 0.04997 * w * w, 0.0, 38.71)
                hi[od] = np.where(dq[od] >= 0.0, g, self.effort[od])
                lo[od] = np.where(dq[od] <= 0.0, -g, -self.effort[od])
            b = a & np.isfinite(self.brake_knee) & np.isfinite(self.brake_min)
            if b.any():
                vnl_b = np.maximum(self.v_nl[b], 1e-6)
                denom = np.maximum(1.0 - self.brake_knee[b], 1e-6)
                frac_pos = np.clip((dq[b] / vnl_b - self.brake_knee[b]) / denom, 0.0, 1.0)
                frac_neg = np.clip((-dq[b] / vnl_b - self.brake_knee[b]) / denom, 0.0, 1.0)
                b_neg = 1.0 - (1.0 - self.brake_min[b]) * frac_pos
                b_pos = 1.0 - (1.0 - self.brake_min[b]) * frac_neg
                hi[b] = np.minimum(hi[b], self.effort[b] * b_pos)
                lo[b] = np.maximum(lo[b], -self.effort[b] * b_neg)
        return lo, hi

    def clip(self, tau_desired, dq):
        """Apply the torque-speed limit. Returns (tau_applied, tau_min, tau_max)."""
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        if not self.any_dc:
            return ("[INFO] Actuator model: ideal PD (flat effort cap), "
                    "no torque-speed droop.")
        srcs = sorted({s for s in self.source if s != "none"})
        lines = [f"[INFO] Actuator model: DC motor torque-speed curve "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]
        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (round(float(self.effort[i]), 3), round(float(self.sat[i]), 3),
                   round(float(self.v_nl[i]), 4), self.source[i])
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if np.isfinite(sat):
                v_corner = v_nl * (1.0 + eff / sat)
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        # 2026-12-03: say which driving and braking curve each joint actually uses
        laws: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            if not self.active[i]:
                continue
            drive = ("organisers' quadratic curve" if (self.org_drive[i] or self.quad[i] or self.quadlin[i])
                     else "straight DC line")
            if np.isfinite(self.brake_knee[i]) and np.isfinite(self.brake_min[i]):
                brake = (f"DROOP: full torque up to {100 * self.brake_knee[i]:.0f}% of no-load speed, "
                         f"down to {100 * self.brake_min[i]:.0f}% at no-load speed, flat after")
            elif self.quad[i]:
                brake = "FLIPQ: organisers' curve mirrored (0 at no-load speed)"
            elif self.flip[i]:
                brake = "FLIP: straight line mirrored (0 at no-load speed)"
            elif self.quadlin[i]:
                brake = "QUADLIN: straight line (0 at no-load speed)"
            else:
                brake = "STOCK: full torque at any speed"
            laws.setdefault((drive, brake), []).append(jn.split("_", 1)[1].replace("_joint", ""))
        for (drive, brake), kinds in laws.items():
            lines.append(f"[INFO] Motor law  {'/'.join(sorted(set(kinds)))} x{len(kinds)}: "
                         f"driving = {drive}; braking = {brake}")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)
