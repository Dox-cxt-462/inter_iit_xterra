"""A drop-platform sub-terrain, for training the landing.

mjlab ships no drop primitive, so :class:`HfDropPlatformTerrainCfg` lives here:
a square pedestal in the tile centre that drops to flat ground on all four
sides. Its height ramps ``min_drop -> drop_height`` with the terrain
curriculum's difficulty, so early rows are a 20 cm step-down and only the top
rows are the full drop -- dropped straight onto a 2 m cliff, a fresh policy
learns to stop at the edge, not to land.

Box geometry rather than a heightfield: a cliff is a vertical face, and a
heightfield samples a single-valued surface on a grid, so a true vertical
edge is not representable -- it becomes a ramp one cell wide. Boxes give an
exact 90-degree face.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

_THICK = 1.0  # slab thickness; prevents tunnelling through a thin plate


@dataclass(kw_only=True)
class HfDropPlatformTerrainCfg(SubTerrainCfg):
    """A square pedestal in the tile centre, dropping to flat on all 4 sides.

        top view (8x8 tile)            side view
        +-----------------+
        |      flat       |               +-----+  z = h
        |    +-------+    |               |spawn|
        |    | spawn |    |       ________|     |________  z = 0
        |    +-------+    |
        +-----------------+

    The robot spawns at the pedestal centre, so every heading -- and the
    velocity reset randomises yaw over +-pi -- reaches a lip after
    ``platform_size / 2`` metres, minus however far the reset pose_range
    moved it. ``h`` ramps ``min_drop -> drop_height`` with difficulty.
    """

    drop_height: float = 2.0
    """Pedestal height at difficulty 1.0, in metres."""
    min_drop: float = 0.2
    """Pedestal height at difficulty 0.0, in metres."""
    platform_size: float = 3.0
    """Side of the square pedestal, in metres."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""
    apron: bool = True
    """Box landing apron at z = 0. False when the shared ground plane
    (PlaneFlatTerrainCfg, changelog 29) is the floor: the wheel-box contact is
    what made the training ground slow."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng  # deterministic: the curriculum row IS the randomisation
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        h = float(self.min_drop) + float(difficulty) * (
            float(self.drop_height) - float(self.min_drop))
        a = float(self.platform_size)
        if a > min(sx, sy):
            raise ValueError(f"platform_size {a} exceeds the {sx}x{sy} tile")

        # Landing apron over the whole tile at z = 0, continuous with the
        # neighbouring tiles (unless the shared ground plane is the floor).
        geometries = []
        if self.apron:
            apron = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
                pos=(sx / 2.0, sy / 2.0, -_THICK / 2.0),
            )
            geometries.append(TerrainGeometry(geom=apron, color=(0.50, 0.50, 0.55, 1.0)))
        # Pedestal: a x a, centred, top face at z = h.
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(a / 2.0, a / 2.0, (h + _THICK) / 2.0),
            pos=(sx / 2.0, sy / 2.0, h - (h + _THICK) / 2.0),
        )
        origin = np.array([sx / 2.0, sy / 2.0, h])
        return TerrainOutput(
            origin=origin,
            geometries=geometries + [
                TerrainGeometry(geom=platform, color=(0.62, 0.58, 0.52, 1.0)),
            ],
        )
