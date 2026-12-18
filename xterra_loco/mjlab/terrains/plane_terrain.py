"""Flat ground as ONE infinite plane under the whole terrain grid (changelog 29).

Measured with ``scripts/mjlab/speed_probe.py`` on boba/model_9999 (9.5 m/s
command, play mode, flat only):

    ground in the training sim (MuJoCo-Warp)    steady vx
    generated flat tiles (box geoms)            5.62 m/s, decaying
    one 300 m box, no seams                     5.63 m/s, decaying
    infinite plane                              6.28 m/s   <- evaluator: 6.31

The evaluator's flat and uneven scenes both run the wheels on a ``plane``.
In MuJoCo-Warp the wheel cylinder against a box floor loses about 0.65 m/s at
top speed (CPU MuJoCo on a box floor: 6.18). Every policy before changelog 29
learned its top-speed gait on that box contact.

``PlaneFlatTerrainCfg`` replaces ``BoxFlatTerrainCfg``. Its tiles have no
geometry of their own. The first tile built adds a single plane at z = 0
(friction / solref / solimp as the generated tiles, so the wheel's priority-1
contact parameters still decide). The heightfield tiles (rough, pyramid slope,
drop pedestal) all have their lowest point at z = 0 and sit on the plane.
An *inverted* pyramid digs below z = 0 and would be covered by the plane, so
the config moves that share to the regular pyramid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

GROUND_PLANE_NAME = "ground_plane"


def _has_geom(spec: mujoco.MjSpec, name: str) -> bool:
    return any(g.name == name for g in spec.geoms)


def ensure_ground_plane(spec: mujoco.MjSpec) -> None:
    """Add the shared infinite plane at z = 0 once per spec."""
    if not _has_geom(spec, GROUND_PLANE_NAME):
        spec.body("terrain").add_geom(
            name=GROUND_PLANE_NAME,
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0.0, 0.0, 0.05],
            pos=[0.0, 0.0, 0.0],
            rgba=[0.5, 0.5, 0.5, 1.0],
        )


@dataclass(kw_only=True)
class PlaneFlatTerrainCfg(SubTerrainCfg):
    """Flat tile backed by one shared infinite ground plane."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty, rng  # Unused.
        ensure_ground_plane(spec)
        origin = (self.size[0] / 2, self.size[1] / 2, 0.0)
        # No per-tile geometry: the generator must not shift the shared plane.
        return TerrainOutput(origin=np.array(origin), geometries=[])


@dataclass(kw_only=True)
class PlaneBumpsTerrainCfg(SubTerrainCfg):
    """Bumpy ground built like the evaluator's ``scene_uneven.xml``: spheres
    sunk into the shared plane so only a cap sticks out. Also stands in for a
    natural-grass pitch (humps and divots of a few cm on firm ground).

    Evaluator: 833 spheres, radius 0.22-0.39 m, caps 2-6 cm, ~3.3 per m^2 on a
    16 x 16 m patch. Plane + sphere keeps the wheel on analytic contacts in
    MuJoCo-Warp (a heightfield costs the same ~0.6 m/s as a box floor).
    """

    radius_range: tuple[float, float] = (0.22, 0.39)
    cap_range: tuple[float, float] = (0.01, 0.06)
    """Cap height above the plane [m]; the top scales with difficulty."""
    density: float = 1.0
    """Spheres per m^2 (the evaluator patch is ~3.3; lower keeps the geom count
    of a 24 m tile manageable)."""
    patch: float | None = None
    """Side of the bump patch [m], centred in the tile; None = whole tile."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        ensure_ground_plane(spec)
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        px = min(self.patch or sx, sx)
        py = min(self.patch or sy, sy)
        n = int(self.density * px * py)
        c_hi = self.cap_range[0] + float(difficulty) * (self.cap_range[1] - self.cap_range[0])
        geoms = []
        for _ in range(n):
            r = float(rng.uniform(*self.radius_range))
            c = float(rng.uniform(self.cap_range[0], max(c_hi, self.cap_range[0])))
            x = sx / 2 + float(rng.uniform(-px / 2, px / 2))
            y = sy / 2 + float(rng.uniform(-py / 2, py / 2))
            # Bit 2 only: collides with the wheels (contype 3), not with the
            # trunk / thighs / calves (contype 1) -- see dhav1w_constants.
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0.0, 0.0],
                              pos=[x, y, c - r], contype=0, conaffinity=2)
            geoms.append(TerrainGeometry(geom=g, color=(0.35, 0.55, 0.30, 1.0)))
        origin = np.array([sx / 2, sy / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geoms)
