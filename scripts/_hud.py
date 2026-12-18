"""Live velocity HUD for the MuJoCo passive viewer.

Shows, on top of the 3-D view:

* a text panel (top-left): commanded vs actual forward / lateral speed and yaw
  rate in the BODY frame, the tracking error, ground speed, base height, mean
  wheel speed and how close the wheels are to their 40 rad/s ceiling, and the
  peak forward speed reached so far;
* two live plots (bottom-right): forward speed v_x and yaw rate w_z over the
  last ``window_s`` seconds, actual vs command.

Velocities are the base-link-origin body-frame quantities the sim2sim driver
logs (``root_link_lin_vel_b``: COM offset removed, as in mjlab), so the numbers
match the console log, the trace CSVs and the training definition of body-frame
velocity.

Usage (once per policy tick, before ``viewer.sync()``)::

    hud = VelocityHud(model, base_id)
    ...
    hud.update(data, cmd_vel)
    hud.draw(viewer)
    viewer.sync()
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

import os as _os
# speed9 (2026-12-05): XTERRA_EVAL_WHEEL = the wheel's actual max speed in the evaluated XML (organisers:
# 33-35 rad/s since 3 Dec); default 40 (the old README value).
WHEEL_MAX_RAD_S = float(_os.environ.get("XTERRA_EVAL_WHEEL", "") or 40.0)


class VelocityHud:
    def __init__(self, model: mujoco.MjModel, base_id: int, window_s: float = 6.0,
                 plots: bool = True):
        self.model = model
        self.base_id = int(base_id)
        self.window_s = float(window_s)
        self.plots = plots
        wheel_j = [j for j in range(model.njnt)
                   if "wheel" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "")]
        self.wheel_dofs = np.array([model.jnt_dofadr[j] for j in wheel_j], dtype=int)
        self.t: deque = deque()
        self.vx: deque = deque()
        self.wz: deque = deque()
        self.cvx: deque = deque()
        self.cwz: deque = deque()
        self.peak_vx = 0.0
        self.state: dict = {}
        self._figs = None
        if plots:
            self._figs = (self._make_fig("forward speed v_x [m/s]"),
                          self._make_fig("yaw rate w_z [rad/s]"))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_fig(title: str) -> mujoco.MjvFigure:
        fig = mujoco.MjvFigure()
        mujoco.mjv_defaultFigure(fig)
        fig.title = title
        fig.xlabel = "time [s]"
        fig.flg_legend = 1
        fig.flg_extend = 1
        fig.gridsize = np.array([5, 5], dtype=np.int32)
        fig.figurergba[:] = (0.0, 0.0, 0.0, 0.55)
        fig.panergba[:] = (0.0, 0.0, 0.0, 0.25)
        fig.linename[0] = "actual"
        fig.linename[1] = "command"
        fig.linergb[0] = (0.2, 1.0, 0.3)
        fig.linergb[1] = (1.0, 0.75, 0.1)
        fig.linewidth = 2.0
        return fig

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        for d in (self.t, self.vx, self.wz, self.cvx, self.cwz):
            d.clear()
        self.peak_vx = 0.0

    def update(self, data: mujoco.MjData, cmd_vel) -> dict:
        """Sample the robot state. ``cmd_vel`` = (v_x, v_y, w_z) command."""
        rot = data.xmat[self.base_id].reshape(3, 3)  # world-from-body
        cvel = data.cvel[self.base_id]  # [ang(3), lin(3)] world, COM-referenced
        ang_b = rot.T @ cvel[0:3]
        offset = data.subtree_com[self.base_id] - data.xpos[self.base_id]
        lin_b = rot.T @ (cvel[3:6] - np.cross(cvel[0:3], offset))
        cmd = np.zeros(3) if cmd_vel is None else np.asarray(cmd_vel, dtype=float)[:3]
        if self.t and data.time + 1e-9 < self.t[-1]:
            self.reset()  # sim was reset
        wheel = np.abs(data.qvel[self.wheel_dofs]) if self.wheel_dofs.size else np.zeros(1)
        if abs(lin_b[0]) > abs(self.peak_vx):
            self.peak_vx = float(lin_b[0])
        self.state = dict(
            t=float(data.time), vx=float(lin_b[0]), vy=float(lin_b[1]), wz=float(ang_b[2]),
            cvx=float(cmd[0]), cvy=float(cmd[1]), cwz=float(cmd[2]),
            ground=float(np.linalg.norm(lin_b[:2])),
            height=float(data.xpos[self.base_id][2]),
            wheel=float(wheel.mean()), wheel_max=float(wheel.max()),
        )
        self.t.append(float(data.time))
        self.vx.append(float(lin_b[0])); self.cvx.append(float(cmd[0]))
        self.wz.append(float(ang_b[2])); self.cwz.append(float(cmd[2]))
        while self.t and self.t[0] < data.time - self.window_s:
            for d in (self.t, self.vx, self.wz, self.cvx, self.cwz):
                d.popleft()
        return self.state

    # ------------------------------------------------------------------ #
    def text(self) -> tuple[str, str]:
        s = self.state
        if not s:
            return "", ""
        rows = [
            ("t", f"{s['t']:6.2f} s"),
            ("", ""),
            ("            command / actual", ""),
            ("forward v_x", f"{s['cvx']:+5.2f} / {s['vx']:+5.2f} m/s   err {s['vx'] - s['cvx']:+5.2f}"),
            ("lateral v_y", f"{s['cvy']:+5.2f} / {s['vy']:+5.2f} m/s   err {s['vy'] - s['cvy']:+5.2f}"),
            ("yaw rate w_z", f"{s['cwz']:+5.2f} / {s['wz']:+5.2f} rad/s err {s['wz'] - s['cwz']:+5.2f}"),
            ("", ""),
            ("ground speed", f"{s['ground']:5.2f} m/s  ({s['ground'] * 3.6:4.1f} km/h)"),
            ("peak v_x", f"{self.peak_vx:+5.2f} m/s"),
            ("base height", f"{s['height']:5.3f} m"),
            ("wheel speed", f"mean {s['wheel']:4.1f}  max {s['wheel_max']:4.1f} rad/s "
                            f"({100 * s['wheel_max'] / WHEEL_MAX_RAD_S:3.0f}% of ceiling)"),
        ]
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)

    def _fill(self, fig: mujoco.MjvFigure, ys_actual, ys_cmd) -> None:
        n = min(len(self.t), fig.linedata.shape[1] // 2)
        if n == 0:
            return
        t = np.fromiter(self.t, float)[-n:]
        t = t - t[-1]  # 0 = now, negative = past
        for line, ys in ((0, ys_actual), (1, ys_cmd)):
            y = np.fromiter(ys, float)[-n:]
            fig.linepnt[line] = n
            fig.linedata[line, 0:2 * n:2] = t
            fig.linedata[line, 1:2 * n:2] = y

    def draw(self, viewer) -> None:
        """Push the panel and plots to a ``mujoco.viewer`` passive handle."""
        if viewer is None or not self.state:
            return
        left, right = self.text()
        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                          mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
        if not self.plots:
            return
        vp = viewer.viewport
        if vp is None:
            return
        fx, fwz = self._figs
        self._fill(fx, self.vx, self.cvx)
        self._fill(fwz, self.wz, self.cwz)
        w = max(int(vp.width * 0.30), 200)
        h = max(int(vp.height * 0.25), 120)
        x0 = vp.width - w
        viewer.set_figures([
            (mujoco.MjrRect(x0, h, w, h), fx),
            (mujoco.MjrRect(x0, 0, w, h), fwz),
        ])


def add_hud_args(parser) -> None:
    parser.add_argument("--no-hud", action="store_true",
                        help="Hide the live velocity panel and plots in --viewer mode.")
    parser.add_argument("--hud-window", type=float, default=6.0,
                        help="Seconds of history shown in the HUD plots (default 6).")
