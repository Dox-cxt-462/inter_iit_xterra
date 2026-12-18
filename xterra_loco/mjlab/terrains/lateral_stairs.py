"""Box stairs with a flat run-up for sideways ascent."""

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class LateralStairsTerrainCfg(SubTerrainCfg):
    step_height: float = 0.08
    step_width: float = 0.20
    width: float = 2.0
    run_up: float = 1.0
    num_steps: int = 40
    landing_depth: float = 2.0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty, rng
        origin_x, origin_y = np.asarray(self.size) / 2
        if self.run_up + self.num_steps * self.step_width + self.landing_depth > origin_x:
            raise ValueError("Lateral stairs exceed the tile length.")
        if self.width > self.size[1]:
            raise ValueError("Lateral stairs exceed the tile width.")
        body = spec.body("terrain")
        geometries = []
        start = origin_x + self.run_up
        spans = [(self.step_width, (i + 1) * self.step_height) for i in range(self.num_steps)]
        spans.append((self.landing_depth, self.num_steps * self.step_height))
        for depth, height in spans:
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(depth / 2, self.width / 2, height / 2),
                pos=(start + depth / 2, origin_y, height / 2),
            )
            geometries.append(TerrainGeometry(geom=geom, color=(0.62, 0.58, 0.52, 1.0)))
            start += depth
        return TerrainOutput(origin=np.array([origin_x, origin_y, 0.0]), geometries=geometries)
