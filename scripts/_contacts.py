"""Per-foot contact forces from MuJoCo, for the sim2sim analysis.

Reads ``data.contact`` rather than ``data.cfrc_ext``: cfrc_ext is a net external
wrench that lumps every source together and is only filled when MuJoCo happens
to need it, whereas iterating ``data.contact`` gives the per-contact force with
its own frame and is always valid after ``mj_step``.

Sampled at the PHYSICS rate, alongside the torques: contact force says what the
structure absorbs, and a peak lasting one control tick is invisible in any
policy-rate log.
"""

from __future__ import annotations

import numpy as np

import mujoco


class ContactProbe:
    """Resolves per-foot normal / tangential contact force each physics step."""

    def __init__(self, model, geom_names, site_names=None) -> None:
        self.names = list(geom_names)
        self.gids = []
        for gn in self.names:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid < 0:
                raise RuntimeError(f"contact geom {gn!r} not in MJCF")
            self.gids.append(gid)
        self.gid_to_slot = {g: i for i, g in enumerate(self.gids)}

        # Foot sites give the contact-point velocity used for slip. Optional:
        # the wheeled robot has no foot sites.
        self.sids = []
        for sn in (site_names or []):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sn)
            self.sids.append(sid if sid >= 0 else -1)

        self._f6 = np.zeros(6, dtype=np.float64)
        self.n = len(self.gids)
        self.nz_weighted = np.zeros(self.n)
        # Sliding friction of each foot geom, for friction utilisation (the
        # foot geoms carry MuJoCo priority, so theirs wins the pairwise max).
        self.mu = np.array([model.geom_friction[g][0] for g in self.gids],
                           dtype=np.float64)

    def read(self, model, data):
        """Force magnitudes and wheel-on-ground world force, one row per foot.

        Negate the world force to obtain the ground reaction on the wheel.
        """
        normal = np.zeros(self.n)
        tangent = np.zeros(self.n)
        world = np.zeros((self.n, 3))
        # Force-weighted |n_z| per foot; divided by `normal` it gives the mean
        # verticality of what the foot pushes against (~1 tread, ~0 riser face).
        # An attribute, not a 4th return value, so 3-tuple callers keep working.
        nz_w = np.zeros(self.n)

        for ci in range(data.ncon):
            con = data.contact[ci]
            slot = self.gid_to_slot.get(con.geom1)
            sign = 1.0
            if slot is None:
                slot = self.gid_to_slot.get(con.geom2)
                # mj_contactForce gives the force on geom2 from geom1. Report
                # what the wheel applies to its contact partner in both orders.
                sign = -1.0 if slot is not None else 1.0
            if slot is None:
                continue
            mujoco.mj_contactForce(model, data, ci, self._f6)
            f_con = self._f6[:3]
            normal[slot] += abs(f_con[0])
            tangent[slot] += float(np.hypot(f_con[1], f_con[2]))
            frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
            world[slot] += sign * (frame.T @ f_con)
            # frame row 0 is the contact normal in world coordinates.
            nz_w[slot] += abs(f_con[0]) * abs(frame[0][2])
        self.nz_weighted = nz_w
        return normal, tangent, world

    def site_vel_w(self, model, data):
        """World linear velocity of each foot site, (n, 3)."""
        out = np.full((self.n, 3), np.nan)
        if not self.sids:
            return out
        v = np.zeros(6, dtype=np.float64)
        for i, sid in enumerate(self.sids[: self.n]):
            if sid < 0:
                continue
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_SITE, sid, v, 0)
            out[i] = v[3:6]
        return out

    def site_pos_w(self, data):
        """World position of each foot site, (n, 3)."""
        out = np.full((self.n, 3), np.nan)
        if not self.sids:
            return out
        for i, sid in enumerate(self.sids[: self.n]):
            if sid < 0:
                continue
            out[i] = data.site_xpos[sid]
        return out

    def site_speed(self, model, data):
        """Horizontal speed of each foot site (slip when in contact)."""
        if not self.sids:
            # No foot sites (the wheeled robot): NaN, not 0 -- "not measured"
            # must not read as "measured zero".
            return np.full(self.n, np.nan)
        vw = self.site_vel_w(model, data)
        out = np.hypot(vw[:, 0], vw[:, 1])
        return out


class SelfContactProbe:
    """Counts robot-robot contacts: both geoms on non-world bodies.

    Terrain hangs off the worldbody (body 0), so a contact with both geoms on
    body != 0 is self-collision (leg-vs-leg, wheel-vs-trunk); MuJoCo already
    filters joint-adjacent pairs. ``pair_counts`` accumulates named pair
    frequencies over the whole run, settle included, for the report.
    """

    #: legs whose geoms form the cross-leg clearance pairs
    _LEGS = ("FL", "FR", "RL", "RR")
    #: clearance is only meaningful below this (m); also caps query cost
    _DIST_MAX = 0.10

    def __init__(self, model) -> None:
        self.robot_geom = np.asarray(model.geom_bodyid) != 0
        self._f6 = np.zeros(6, dtype=np.float64)
        self._names = {
            g: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
                or f"geom{g}")
            for g in range(model.ngeom)
        }
        self.pair_counts: dict[str, int] = {}
        # Clearance pairs: the binary contact test is blind to near-misses, and
        # the 1.5 cm collision primitives are much slimmer than the visual
        # meshes. Track the minimum distance between thigh/calf/wheel geoms of
        # DIFFERENT legs (no kinematic adjacency, so any small distance is a
        # genuine near-collision) plus trunk vs calf/wheel.
        by_leg = {leg: [] for leg in self._LEGS}
        trunk, lower = [], []
        for g in range(model.ngeom):
            nm = self._names[g]
            if not self.robot_geom[g] or "collision" not in nm:
                continue
            if nm.startswith("trunk"):
                trunk.append(g)
            for leg in self._LEGS:
                if nm.startswith(leg + "_") and any(
                        k in nm for k in ("thigh", "calf", "wheel", "foot")):
                    by_leg[leg].append(g)
                    if any(k in nm for k in ("calf", "wheel", "foot")):
                        lower.append(g)
        self.clear_pairs = []
        legs = list(self._LEGS)
        for i, la in enumerate(legs):
            for lb in legs[i + 1:]:
                self.clear_pairs += [(a, b) for a in by_leg[la]
                                     for b in by_leg[lb]]
        self.clear_pairs += [(t, g) for t in trunk for g in lower]
        self._fromto = np.zeros(6, dtype=np.float64)
        self.min_clearance = float("inf")
        self.min_clearance_pair = None
        # ~230 narrowphase queries per call, so sample every 16th physics step:
        # clearance moves at gait timescales. Contacts are checked every step.
        self._clear_every = 16
        self._calls = 0
        self._last_dmin = self._DIST_MAX

    def read(self, model, data):
        """(count, max_normal_force_N, min_clearance_m) this step.

        ``min_clearance_m`` is the smallest distance over the cross-leg /
        trunk-lower pairs, clipped at ``_DIST_MAX`` (0.1 -> "far"); the running
        minimum + pair name live on ``min_clearance`` / ``min_clearance_pair``.
        """
        n, fmax = 0, 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            if not (self.robot_geom[con.geom1] and self.robot_geom[con.geom2]):
                continue
            n += 1
            mujoco.mj_contactForce(model, data, ci, self._f6)
            fmax = max(fmax, abs(float(self._f6[0])))
            key = " | ".join(sorted((self._names[con.geom1],
                                     self._names[con.geom2])))
            self.pair_counts[key] = self.pair_counts.get(key, 0) + 1
        self._calls += 1
        if (self._calls - 1) % self._clear_every == 0:
            dmin = self._DIST_MAX
            for a, b in self.clear_pairs:
                d = mujoco.mj_geomDistance(model, data, a, b, self._DIST_MAX,
                                           self._fromto)
                if d < dmin:
                    dmin = d
                    if d < self.min_clearance:
                        self.min_clearance = d
                        self.min_clearance_pair = " | ".join(
                            sorted((self._names[a], self._names[b])))
            self._last_dmin = float(dmin)
        return n, fmax, self._last_dmin
