"""Chase camera for the sim2sim recorders.

A static cam parked ahead of the robot (azimuth 180) sits *uphill* of it on
stair terrain, so every riser occludes it. `AutoChaseCam` instead picks the
pose from the robot's own vertical motion:

  * climbing  -> behind / to the robot's right / above (the cleared stairs are
                 downhill, so nothing occludes it)
  * descending-> in front (again downhill of the robot)
  * level     -> a close, near-eye-level chase from behind (or in front, see
                 --cam-flat-view); nothing can occlude on flat ground, so the
                 camera closes in to show the gait instead of the terrain.

The level pose needs --cam-flat-settle seconds of sustained flat motion first,
so the vz lull between two stair steps cannot pull the camera in mid-climb.

Azimuth convention (MuJoCo free/tracking cam): the camera sits at
``lookat - distance * forward`` with ``forward = (cos az cos el, sin az cos el,
sin el)``. So for a robot heading +x, azimuth 0 puts the camera *behind* it and
180 *in front*. With ``--cam-yaw-follow`` the azimuths below are offsets from
the robot's current world yaw, so "behind-right" stays behind-right in a turn.
"""

from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np

# Base-vertical-velocity low-pass time constant: long enough to ride through a
# trot's per-step z oscillation, short enough to catch plateau -> descent.
_VZ_TAU = 0.35

# Ignore side flips for this long after t=0: the spawn settling drop would
# otherwise read as a descent.
_WARMUP = 0.75

# Minimum time on one side before the camera may swing to the other.
_MIN_DWELL = 1.5


def add_auto_cam_args(parser: argparse.ArgumentParser) -> None:
    """Add the climb/descend chase-cam flags to an existing sim2sim parser.

    The parser must already define --cam-distance/--cam-elevation/--cam-azimuth
    (the static chase cam); those stay the `static` defaults.
    """
    parser.add_argument("--cam-mode", choices=("static", "auto"), default="auto",
                        help="'auto' (default) switches between a behind-right-above "
                             "view while climbing, a front view while descending, and "
                             "a close near-level chase on flat ground; 'static' pins "
                             "the camera at --cam-azimuth/--cam-elevation.")
    parser.add_argument("--cam-climb-azimuth", type=float, default=35.0,
                        help="Auto-cam azimuth (deg) while climbing; 0 = directly "
                             "behind, positive = toward the robot's right.")
    parser.add_argument("--cam-climb-elevation", type=float, default=-25.0,
                        help="Auto-cam elevation (deg) while climbing (negative "
                             "looks down at the robot).")
    parser.add_argument("--cam-climb-distance", type=float, default=None,
                        help="Auto-cam distance (m) while climbing; defaults to "
                             "--cam-distance.")
    parser.add_argument("--cam-descend-azimuth", type=float, default=150.0,
                        help="Auto-cam azimuth (deg) while descending; 180 = "
                             "directly in front.")
    parser.add_argument("--cam-descend-elevation", type=float, default=-20.0,
                        help="Auto-cam elevation (deg) while descending.")
    parser.add_argument("--cam-descend-distance", type=float, default=None,
                        help="Auto-cam distance (m) while descending; defaults to "
                             "--cam-distance.")
    # Level ground: nothing to occlude, so close in and drop to near eye level
    # to show the gait.
    parser.add_argument("--cam-flat-view", choices=("back", "front"), default="back",
                        help="Which side the level-ground camera sits on: 'back' "
                             "(default, chases from behind) or 'front' (faces the "
                             "oncoming robot). Sets the default flat azimuth.")
    parser.add_argument("--cam-flat-azimuth", type=float, default=None,
                        help="Level-ground azimuth (deg); overrides --cam-flat-view. "
                             "Defaults to 20 for 'back', 160 for 'front'.")
    parser.add_argument("--cam-flat-elevation", type=float, default=-12.0,
                        help="Level-ground elevation (deg); shallower than the stair "
                             "views so the camera looks along the motion.")
    parser.add_argument("--cam-flat-distance", type=float, default=2.6,
                        help="Level-ground camera distance (m); closer than the stair "
                             "views, which need room to clear the terrain.")
    parser.add_argument("--cam-flat-settle", type=float, default=2.0,
                        help="Seconds of sustained level motion before the camera "
                             "closes in. Stops the lull between two stair steps from "
                             "pulling the camera in mid-climb.")
    parser.add_argument("--cam-yaw-follow", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Treat the auto-cam azimuths as offsets from the robot's "
                             "world yaw (keeps 'behind-right' correct when it turns).")
    parser.add_argument("--cam-vz-threshold", type=float, default=0.12,
                        help="Smoothed base |vz| (m/s) needed to declare climb/descent; "
                             "below it the current side is held.")
    parser.add_argument("--cam-blend-time", type=float, default=0.8,
                        help="Seconds for the camera to swing between the climb and "
                             "descend poses (0 = hard cut).")


class AutoChaseCam:
    """Tracking camera whose pose follows the robot's vertical motion."""

    def __init__(self, model, base_id: int, args) -> None:
        self._base_id = base_id
        self._yaw_follow = bool(args.cam_yaw_follow)
        self._vz_thr = float(args.cam_vz_threshold)
        self._blend_time = float(args.cam_blend_time)
        self._settle = float(args.cam_flat_settle)

        d = float(args.cam_distance)
        self._climb = (float(args.cam_climb_azimuth),
                       float(args.cam_climb_elevation),
                       float(args.cam_climb_distance if args.cam_climb_distance
                             is not None else d))
        self._descend = (float(args.cam_descend_azimuth),
                         float(args.cam_descend_elevation),
                         float(args.cam_descend_distance if args.cam_descend_distance
                               is not None else d))
        flat_az = args.cam_flat_azimuth
        if flat_az is None:
            flat_az = 20.0 if args.cam_flat_view == "back" else 160.0
        self._flat = (float(flat_az),
                      float(args.cam_flat_elevation),
                      float(args.cam_flat_distance))

        # Start level: every run begins on flat ground (on a stair scene the
        # approach to the first riser is flat too).
        self._state = "flat"
        self._vz_ema = 0.0
        self._t_prev: float | None = None
        self._t_flip = -_MIN_DWELL
        self._level_since: float | None = 0.0
        self._az: float | None = None   # blended (absolute, world) azimuth
        self._el = self._flat[1]
        self._dist = self._flat[2]
        self._flips = 0

        model.vis.global_.fovy = float(args.cam_fovy)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = base_id

    @property
    def flips(self) -> int:
        """How many times the camera changed pose (sanity check for a run)."""
        return self._flips

    @property
    def flat_pose(self) -> tuple[float, float, float]:
        """Resolved level-ground (azimuth, elevation, distance)."""
        return self._flat

    @property
    def state(self) -> str:
        """Current camera pose: 'climb', 'descend' or 'flat'."""
        return self._state

    def update(self, data) -> mujoco.MjvCamera:
        """Advance the state machine one render tick and return the camera."""
        t = float(data.time)
        dt = 0.0 if self._t_prev is None else max(0.0, t - self._t_prev)
        self._t_prev = t

        # cvel[3:6] is the body's linear velocity in world axes.
        vz = float(data.cvel[self._base_id][5])
        if dt > 0.0:
            a = 1.0 - math.exp(-dt / _VZ_TAU)
            self._vz_ema += a * (vz - self._vz_ema)
        else:
            self._vz_ema = vz

        # Hysteresis: only a decisive vertical speed selects a stair pose. In
        # the dead band the level pose is requested, but only after `_settle`
        # seconds level.
        if abs(self._vz_ema) >= self._vz_thr:
            self._level_since = None
        elif self._level_since is None:
            self._level_since = t

        if self._vz_ema > self._vz_thr:
            want = "climb"
        elif self._vz_ema < -self._vz_thr:
            want = "descend"
        elif (self._level_since is not None
              and (t - self._level_since) >= self._settle):
            want = "flat"
        else:
            want = self._state

        # `_WARMUP` drops the spawn-settling transient (it reads as a descent);
        # `_MIN_DWELL` keeps a fallen, thrashing robot from strobing the camera.
        can_flip = t >= _WARMUP and (t - self._t_flip) >= _MIN_DWELL
        if want != self._state and can_flip:
            self._state, self._flips, self._t_flip = want, self._flips + 1, t
            print(f"[cam] t={t:5.2f}s -> {want.upper()} view "
                  f"(vz={self._vz_ema:+.2f} m/s)")

        az_off, el_tgt, dist_tgt = {
            "climb": self._climb, "descend": self._descend, "flat": self._flat,
        }[self._state]

        yaw_deg = 0.0
        if self._yaw_follow:
            rot = np.asarray(data.xmat[self._base_id]).reshape(3, 3)
            yaw_deg = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        az_tgt = yaw_deg + az_off

        if self._az is None or self._blend_time <= 0.0 or dt <= 0.0:
            self._az, self._el, self._dist = az_tgt, el_tgt, dist_tgt
        else:
            b = 1.0 - math.exp(-dt / self._blend_time)
            # Shortest angular path, so a 35 -> 150 deg swing never spins the
            # long way round (stable across the +-180 wrap).
            self._az += b * ((az_tgt - self._az + 180.0) % 360.0 - 180.0)
            self._el += b * (el_tgt - self._el)
            self._dist += b * (dist_tgt - self._dist)

        self.cam.azimuth = self._az
        self.cam.elevation = self._el
        self.cam.distance = self._dist
        return self.cam
