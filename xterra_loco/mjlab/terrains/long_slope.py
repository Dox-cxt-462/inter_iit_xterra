"""Outward-facing ramps in the last column of the training terrain grid."""
from dataclasses import dataclass
import math
import os

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

SLOPE_DEGREES = (10, 15, 20, 25)
RAMP_RUN_UP = 2.0
RAMP_LENGTH = 200.0
DOWNHILL_START = 105.0
# Changelog 65: the ramp was ONE box of ~103 m half-length. In MuJoCo Warp
# (float32) wheel-cylinder contacts against it blew up: param6 climbing at
# 3.4-3.8 m/s hit nan_detection + bad_root_state about once per 18 s of ramp
# time, anywhere from 2 m to 27 m up. The ramp is now built from segments of
# at most RAMP_SEGMENT_M along the slope, top faces coplanar, overlapping by
# RAMP_OVERLAP_M so there is no seam. 0 restores the single box.
RAMP_SEGMENT_M = float(os.environ.get("XTERRA_RAMP_SEGMENT", "10") or 0.0)
RAMP_OVERLAP_M = 0.01


@dataclass(kw_only=True)
class LongSlopeTerrainCfg(SubTerrainCfg):
    def function(self, difficulty, spec, rng) -> TerrainOutput:
        del rng
        grade = SLOPE_DEGREES[min(int(difficulty * len(SLOPE_DEGREES)), len(SLOPE_DEGREES) - 1)]
        angle = math.radians(grade)
        width, tile_depth = self.size
        toe_y = tile_depth
        thickness = 0.5
        # Slope frame: u along the incline, n its upward normal. The top face
        # passes through the toe (y = toe_y, z = 0); a box of half-thickness t
        # whose centre sits at slope distance s has centre toe + s u - t n.
        slope_len = RAMP_LENGTH / math.cos(angle)
        n_seg = max(1, math.ceil(slope_len / RAMP_SEGMENT_M)) if RAMP_SEGMENT_M > 0 else 1
        seg = slope_len / n_seg
        quat = (math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0)
        geoms = []
        for k in range(n_seg):
            s_c = (k + 0.5) * seg
            geom = spec.body("terrain").add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(width / 2, 0.5 * seg + RAMP_OVERLAP_M, thickness),
                pos=(width / 2,
                     toe_y + s_c * math.cos(angle) + thickness * math.sin(angle),
                     s_c * math.sin(angle) - thickness * math.cos(angle)),
                quat=quat,
            )
            geoms.append(TerrainGeometry(geom=geom))
        origin = np.array([width / 2, toe_y - RAMP_RUN_UP, 0.0])
        return TerrainOutput(origin=origin, geometries=geoms)
