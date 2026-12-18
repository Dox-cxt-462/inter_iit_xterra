"""Scene generation for DHAV-1W MuJoCo sim2sim / evaluation.

The robot model (``xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml``) is a
*robot-only* MJCF — no ground plane, skybox or scene lighting. Terrain lives in
wrapper **scene** files that ``<include>`` the robot and add the ground
(``scene_*.xml`` next to the robot, the MuJoCo Menagerie convention).

Kinds built here:

* **flat**   — a single infinite ground plane (the velocity-tracking battery).
* **drop**   — a flat deck ending in a vertical cliff of configurable height,
  landing floor at z=0: the landing probe
  (``eval_policy_dhav1w.py --terrain drop``).
* **stairs** — a flat start platform then an ascending staircase of configurable
  step **height** (the knob the eval harness sweeps), run, width and count. Each
  step is a solid box from the ground up to its tread, so the wheels get a real
  riser to climb.
* **uneven** — a flat plane studded with half-buried spheres (see below).
* **football** — a natural-grass pitch with the 100 m track (grass grip, sunk-sphere bumps).

Scenes MUST sit next to the robot XML: MuJoCo resolves ``meshdir`` /
``texturedir`` relative to the *main* model file (the scene), not the included
one. The robot declares ``meshdir="../meshes/"``, so only a scene in the same
``xmls/`` directory resolves meshes. Hence every generated scene is written
into ``xmls/``.

CLI::

    # (re)generate the two static scenes
    python scripts/_scene_builder.py flat
    python scripts/_scene_builder.py stairs --step-height 0.08

    # mint a stair scene at a specific height (height in metres)
    python scripts/_scene_builder.py stairs --step-height 0.12 --n-steps 10

    # ... or at a specific height AND pitch (tread follows from the two)
    python scripts/_scene_builder.py stairs --step-height 0.35 --stair-angle 30

    # mint a 1.5 m drop scene
    python scripts/_scene_builder.py drop --drop-height 1.5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

# Robots the scenes can wrap. Scenes are emitted alongside the robot XML so its
# ``meshdir="../meshes/"`` keeps resolving (see module docstring). ``dhav1w`` is
# the wheeled robot (default), ``dhav1`` the legged one.
_ASSETS_ROOT = Path(__file__).resolve().parent.parent / "xterra_loco" / "mjlab" / "assets"
# XTERRA_EVAL_XML_DIR (speed9, 2026-12-05): folder name under assets/dhav1w/ holding the robot XML the
# evaluators wrap, e.g. "xmls_w35" (wheel max 35 rad/s) or "xmls_w33"; default "xmls" (unchanged).
import os as _os
_DHAV1W_XMLS = (_os.environ.get("XTERRA_EVAL_XML_DIR", "") or "xmls").strip()
ROBOTS = {
    "dhav1w": (_ASSETS_ROOT / "dhav1w" / _DHAV1W_XMLS, "dhav1w.xml"),
    "dhav1": (_ASSETS_ROOT / "dhav1" / "xmls", "dhav1.xml"),
}
ROBOT_XML_DIR, ROBOT_XML_NAME = ROBOTS["dhav1w"]


def register_robot(key: str, xml_path) -> str:
    """Register an out-of-tree robot MJCF under ``key`` and return the key.

    Lets a caller wrap a robot file outside this repo's assets with the same
    generated scenes. Scenes are still emitted NEXT TO the robot file (meshdir
    resolves against the main/scene file), so that directory must be writable.
    """
    p = Path(xml_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"robot xml not found: {p}")
    ROBOTS[key] = (p.parent, p.name)
    return key


# Shared scene preamble: skybox, checker groundplane material, stair material.
_SCENE_ASSETS = """\
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="stair" rgba="0.45 0.45 0.5 1"/>
  </asset>
"""

_SCENE_VISUAL = """\
  <statistic center="0 0 0.2" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
"""

_SCENE_LIGHT = '    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>\n'

# An infinite checker ground plane. ``contype``/``conaffinity`` 1 so the wheel
# collision geoms (also 1) hit it.
_FLOOR_GEOM = (
    '    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane"'
    ' contype="1" conaffinity="1"/>\n'
)


def _scene_header(model_name: str, robot: str = "dhav1w") -> str:
    return (
        f'<mujoco model="{model_name}">\n'
        f'  <include file="{ROBOTS[robot][1]}"/>\n'
        f'{_SCENE_VISUAL}'
        f'{_SCENE_ASSETS}'
    )


def build_flat_scene(robot: str = "dhav1w") -> str:
    """MJCF string for a flat infinite-ground scene."""
    return (
        _scene_header(f"{robot}_flat", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def build_slope_scene(degrees: float, robot: str = "dhav1w") -> str:
    """Flat run-up into a sustained uphill plane starting at world x = 2 m."""
    half_angle = math.radians(degrees) / 2
    return build_flat_scene(robot).replace(
        "  </worldbody>",
        '    <geom name="long_ramp" type="plane" size="0 0 0.05" pos="2 0 0"'
        f' quat="{math.cos(half_angle)} 0 {-math.sin(half_angle)} 0"'
        ' material="groundplane" contype="1" conaffinity="1"/>\n  </worldbody>',
    )


STAIR_RUN = 0.20     # default tread depth [m]; a 35 cm rise over it is 60.3 deg


def stair_run_for_angle(step_height: float, angle_deg: float) -> float:
    """Tread depth that puts a staircase of this riser at this pitch.

    Riser, tread and pitch are over-determined: fix any two and the third
    follows. Lets a caller specify a staircase by angle rather than by tread.
    """
    if not 0.0 < angle_deg < 90.0:
        raise ValueError(f"stair pitch must be in (0, 90) deg, got {angle_deg}")
    return step_height / math.tan(math.radians(angle_deg))


def build_stairs_scene(
    step_height: float = 0.08,
    step_run: float = STAIR_RUN,
    width: float = 2.0,
    n_steps: int = 64,
    start_x: float = 1.0,
    landing_depth: float = 1.0,
    robot: str = "dhav1w",
) -> str:
    """MJCF string for a forward-ascending staircase scene.

    The robot spawns at the origin on flat ground facing a staircase rising in
    +x. Each step ``k`` (1-indexed) is a solid box spanning the full width whose
    **top surface** sits at ``k * step_height``, so a wheel meets a genuine
    vertical face of height ``step_height`` at each step edge.

    Parameters
    ----------
    step_height : per-step rise [m] — the difficulty knob the harness sweeps.
    step_run    : tread depth in the travel (+x) direction [m].
    width       : stair width in y [m] (centred on y=0).
    n_steps     : number of steps.
    start_x     : x of the first riser [m] (length of the flat run-up).
    landing_depth : depth of the flat landing on top of the staircase [m].
    """
    if step_height <= 0:
        raise ValueError(f"step_height must be > 0, got {step_height}")

    hw = width / 2.0
    boxes = []
    for k in range(1, n_steps + 1):
        top = k * step_height          # tread height of this step
        half_z = top / 2.0             # box from z=0 up to z=top
        cx = start_x + (k - 0.5) * step_run
        half_x = step_run / 2.0
        boxes.append(
            f'    <geom name="stair_{k}" type="box" material="stair" contype="1" conaffinity="1"\n'
            f'          size="{half_x:.4f} {hw:.4f} {half_z:.4f}" pos="{cx:.4f} 0 {half_z:.4f}"/>'
        )
    # Flat landing on top so the robot has somewhere to finish.
    top_z = n_steps * step_height
    landing_cx = start_x + n_steps * step_run + landing_depth / 2.0
    boxes.append(
        f'    <geom name="stair_landing" type="box" material="stair" contype="1" conaffinity="1"\n'
        f'          size="{landing_depth/2.0:.4f} {hw:.4f} {top_z/2.0:.4f}"'
        f' pos="{landing_cx:.4f} 0 {top_z/2.0:.4f}"/>'
    )
    stairs_block = "\n".join(boxes)

    return (
        _scene_header(f"{robot}_stairs_{int(round(step_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + stairs_block
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )


def stairs_scene_name(step_height: float, step_run: float = STAIR_RUN) -> str:
    """Canonical filename for a stair scene (e.g. h08 = 8 cm at the default run).

    A non-default tread appends the pitch it produces: ``h35a30`` is a 35 cm
    riser at 30 deg. Without it, two staircases sharing a riser but not a grade
    would overwrite each other's scene file.
    """
    stem = f"scene_stairs_h{int(round(step_height*100)):02d}"
    if abs(step_run - STAIR_RUN) > 1e-9:
        deg = math.degrees(math.atan2(step_height, step_run))
        stem += f"a{deg:g}".replace(".", "p")
    return f"{stem}.xml"


# --------------------------------------------------------------------------- #
# Uneven (random rough) terrain — a flat plane studded with half-buried spheres.
# --------------------------------------------------------------------------- #
def build_uneven_scene(
    noise_height: float = 0.06,
    half_extent: float = 8.0,
    spacing: float = 0.55,
    sphere_radius: float = 0.28,
    flat_radius: float = 0.8,
    seed: int = 0,
    robot: str = "dhav1w",
    **_ignored,
) -> str:
    """MJCF string for a wheel-friendly random-rough terrain (the 'uneven' terrain).

    A flat ground plane studded with **half-buried smooth spheres**. Each sphere
    of radius ``sphere_radius`` sits on a jittered grid (``spacing``) over a
    ``2*half_extent`` square, buried so only a random fraction of
    ``noise_height`` pokes above z=0 (mirroring the training ``random_rough``
    sub-terrain). A central disk (``flat_radius``) is left clear for the spawn.

    Spheres, not a heightfield: wheel(cylinder)-vs-heightfield contact jitters
    across the triangulation even on flat patches, injecting proprioceptive
    noise that destabilises the HIM estimator. Sphere-vs-cylinder contact has no
    facet edges, so the bumps test the policy instead of a contact artefact.

    Parameters
    ----------
    noise_height : peak bump height above the ground [m] (training used 0.01–0.07).
    half_extent  : half side-length of the bump field [m].
    spacing      : nominal grid spacing between bumps [m] (they are jittered).
    sphere_radius: base sphere radius [m] (jittered ±; larger = gentler caps).
    flat_radius  : radius of the clear spawn patch [m].
    seed         : RNG seed (deterministic terrain).
    """
    rng = np.random.default_rng(seed)
    n = int(half_extent / spacing)
    bumps = []
    k = 0
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x = i * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            y = j * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            if x * x + y * y < flat_radius * flat_radius:
                continue
            h = float(rng.uniform(0.35, 1.0)) * noise_height   # this bump's rise
            r = sphere_radius * float(rng.uniform(0.8, 1.4))
            bumps.append(
                f'    <geom name="bump_{k}" type="sphere" size="{r:.3f}"'
                f' pos="{x:.3f} {y:.3f} {h - r:.4f}" material="stair"'
                f' contype="1" conaffinity="1"/>'
            )
            k += 1
    return (
        _scene_header(f"{robot}_uneven_{int(round(noise_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + "\n".join(bumps) + "\n"
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def uneven_scene_name(noise_height: float) -> str:
    return f"scene_uneven_h{int(round(noise_height*100)):02d}.xml"


# --------------------------------------------------------------------------- #
# Football — a natural-grass pitch with the 100 m hardware track on it.
# --------------------------------------------------------------------------- #
FOOTBALL_GRIP = {"dry": 1.0, "normal": 0.7, "wet": 0.4}


def build_football_scene(
    grip: float = 0.7,
    rolling: float = 0.014,
    cap_range: tuple[float, float] = (0.01, 0.04),
    radius_range: tuple[float, float] = (0.22, 0.39),
    density: float = 0.6,
    bumps: str = "pitch",
    track_len: float = 100.0,
    pitch_len: float = 105.0,
    pitch_wid: float = 68.0,
    spawn_clear: float = 1.5,
    seed: int = 0,
    robot: str = "dhav1w",
    **_ignored,
) -> str:
    """MJCF string for a natural-grass football pitch (changelog 46).

    Mirrors the training ``grass_bumps`` sub-terrain (env_cfg FOOTBALL,
    terrains/plane_terrain.PlaneBumpsTerrainCfg): a plane with spheres of
    radius ``radius_range`` sunk so a cap of ``cap_range`` sticks out, placed
    uniformly at ``density`` per m^2 (training 0.6, caps up to 6 cm at the
    top difficulty; 1-4 cm here = a decent natural pitch).

    Layout: the robot spawns at the origin facing +x, on the 100 m track
    (start line x = 0, finish x = ``track_len``, orange, 10 m ticks), which
    runs down the middle of a FIFA pitch (``pitch_len`` x ``pitch_wid``,
    goal lines at x = -2.5 and 102.5). Lines, goals and track marks are
    visual only (no contact). Outside the pitch the grass continues flat.

    Grip: the wheel geoms carry ``priority="1"`` and friction 0.8 / 0.02 /
    0.01, which would override any floor. The grass (plane and bumps) gets
    ``priority="2"``, condim 6 and friction ``grip`` / 0.02 / ``rolling``,
    so the pitch decides: training randomised 0.30-1.20 sliding and
    0.008-0.016 rolling for wet -> dry grass.

    ``bumps``: "pitch" (whole pitch), "track" (a 10 m wide band along the
    track) or "none".
    """
    rng = np.random.default_rng(seed)
    x0, x1 = (track_len - pitch_len) / 2.0, (track_len + pitch_len) / 2.0   # goal lines
    hw = pitch_wid / 2.0
    grass_attr = (f'priority="2" condim="6" friction="{grip:.3f} 0.02 {rolling:.4f}" '
                  f'contype="1" conaffinity="1"')
    if bumps == "pitch":
        bx, by = (x0, x1), (-hw, hw)
    elif bumps == "track":
        bx, by = (-2.0, track_len + 2.0), (-5.0, 5.0)
    else:
        bx = by = (0.0, 0.0)
    n = int(density * (bx[1] - bx[0]) * (by[1] - by[0]))
    geoms = []
    for k in range(n):
        x = float(rng.uniform(*bx))
        y = float(rng.uniform(*by))
        if x * x + y * y < spawn_clear * spawn_clear:
            continue
        r = float(rng.uniform(*radius_range))
        c = float(rng.uniform(*cap_range))
        geoms.append(f'    <geom name="bump_{k}" type="sphere" size="{r:.3f}" '
                     f'pos="{x:.3f} {y:.3f} {c - r:.4f}" material="bump" {grass_attr}/>')

    vis = 'contype="0" conaffinity="0"'
    z, t, lw = 0.002, 0.001, 0.06          # line height, half-thickness, half-width (12 cm lines)
    lines = []

    def seg(name, xa, ya, xb, yb, mat="line", w=lw):
        cx, cy = (xa + xb) / 2, (ya + yb) / 2
        L = float(np.hypot(xb - xa, yb - ya)) / 2
        ang = float(np.arctan2(yb - ya, xb - xa))
        q = f"{np.cos(ang / 2):.6f} 0 0 {np.sin(ang / 2):.6f}"
        lines.append(f'    <geom name="{name}" type="box" size="{L + w:.3f} {w:.3f} {t}" '
                     f'pos="{cx:.3f} {cy:.3f} {z}" quat="{q}" material="{mat}" {vis}/>')

    def arc(name, cx, cy, rad, a0, a1, nseg=48):
        a = np.linspace(a0, a1, nseg + 1)
        for i in range(nseg):
            seg(f"{name}_{i}", cx + rad * np.cos(a[i]), cy + rad * np.sin(a[i]),
                cx + rad * np.cos(a[i + 1]), cy + rad * np.sin(a[i + 1]))

    xm = (x0 + x1) / 2
    seg("touch_l", x0, hw, x1, hw)
    seg("touch_r", x0, -hw, x1, -hw)
    seg("goal_line_a", x0, -hw, x0, hw)
    seg("goal_line_b", x1, -hw, x1, hw)
    seg("halfway", xm, -hw, xm, hw)
    arc("centre", xm, 0.0, 9.15, 0.0, 2 * np.pi)
    for end, sgn in (("a", 1.0), ("b", -1.0)):
        gx = x0 if end == "a" else x1
        for nm, depth, half in (("pen", 16.5, 20.16), ("six", 5.5, 9.16)):
            seg(f"{nm}_{end}_1", gx, half, gx + sgn * depth, half)
            seg(f"{nm}_{end}_2", gx, -half, gx + sgn * depth, -half)
            seg(f"{nm}_{end}_3", gx + sgn * depth, -half, gx + sgn * depth, half)
        spot = gx + sgn * 11.0
        lines.append(f'    <geom name="spot_{end}" type="cylinder" size="0.11 {t}" '
                     f'pos="{spot:.3f} 0 {z}" material="line" {vis}/>')
        a_mid = 0.0 if end == "a" else np.pi
        dA = float(np.arccos(5.5 / 9.15))   # penalty arc outside the box
        arc(f"parc_{end}", spot, 0.0, 9.15, a_mid - dA, a_mid + dA, nseg=16)
        # goal: 7.32 m wide, 2.44 m high, posts 12 cm (visual only)
        for side in (1.0, -1.0):
            lines.append(f'    <geom name="post_{end}_{int(side)}" type="cylinder" size="0.06 1.22" '
                         f'pos="{gx - sgn * 0.06:.3f} {side * 3.72:.3f} 1.22" material="goal" {vis}/>')
        lines.append(f'    <geom name="bar_{end}" type="cylinder" size="0.06 3.78" '
                     f'pos="{gx - sgn * 0.06:.3f} 0 2.44" quat="0.707107 0.707107 0 0" material="goal" {vis}/>')
    # 100 m track: start / finish lines and 10 m ticks (orange)
    seg("track_start", 0.0, -2.0, 0.0, 2.0, mat="track", w=0.08)
    seg("track_finish", track_len, -2.0, track_len, 2.0, mat="track", w=0.08)
    for d in range(10, int(track_len), 10):
        for side in (1.0, -1.0):
            seg(f"tick_{d}_{int(side)}", float(d), side * 1.7, float(d), side * 2.3, mat="track", w=0.05)

    # far clip = zfar x extent: 300 x 1.2 = 360 m, so the whole 105 m pitch is
    # drawn (the default 50 x 1.2 = 60 m cuts it off)
    visual = """\
  <statistic center="0 0 0.2" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <map zfar="300"/>
    <rgba haze="0.6 0.7 0.8 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
"""
    assets = f"""\
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.75 0.95" rgb2="0.15 0.25 0.45" width="512" height="3072"/>
    <texture type="2d" name="grass" builtin="checker" rgb1="0.24 0.50 0.20" rgb2="0.20 0.43 0.17"
             width="512" height="512"/>
    <material name="grass" texture="grass" texuniform="true" texrepeat="0.1 0.1" reflectance="0"/>
    <material name="bump" rgba="0.27 0.52 0.22 1"/>
    <material name="line" rgba="0.95 0.95 0.95 1"/>
    <material name="goal" rgba="1 1 1 1"/>
    <material name="track" rgba="1.0 0.5 0.1 1"/>
  </asset>
"""
    header = (f'<mujoco model="{robot}_football">\n'
              f'  <include file="{ROBOTS[robot][1]}"/>\n'
              f'  <!-- generated by scripts/_scene_builder.py football: grip {grip}, rolling {rolling}, '
              f'bumps {bumps} {cap_range[0]*100:.0f}-{cap_range[1]*100:.0f} cm at {density}/m^2, '
              f'{len(geoms)} spheres, seed {seed} -->\n'
              f'{visual}{assets}')
    return (
        header
        + "  <worldbody>\n"
        + '    <light pos="0 0 30" dir="0.3 0.2 -1" directional="true" diffuse="0.8 0.8 0.75"/>\n'
        + f'    <geom name="floor" type="plane" size="0 0 0.05" material="grass" {grass_attr}/>\n'
        + "\n".join(lines) + "\n"
        + "\n".join(geoms) + "\n"
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


# --------------------------------------------------------------------------- #
# Drop — a flat deck ending in a vertical cliff (the landing probe).
# --------------------------------------------------------------------------- #
DROP_HEIGHT = 2.0    # default cliff height [m] — the landing probe's drop
DROP_RUN_UP = 3.0    # default x of the lip [m] — flat run-up ahead of the spawn


def build_drop_scene(
    drop_height: float = DROP_HEIGHT,
    run_up: float = DROP_RUN_UP,
    deck_back: float = 6.0,
    width: float = 8.0,
    robot: str = "dhav1w",
    **_ignored,
) -> str:
    """MJCF string for a sudden-drop scene (the landing probe).

    The robot spawns on a flat upper deck whose TOP surface sits ``drop_height``
    above the landing floor, drives forward, and falls off a vertical lip at
    ``x = run_up`` onto the world ground plane at z = 0, so the rollout grades
    the landing, not the approach. The deck is a solid box from the floor up to
    its top surface, so the lip is a genuine vertical face of ``drop_height``.

    SPAWN NOTE: the deck top is at ``z = drop_height``, so the caller must spawn
    the robot at ``drop_height + nominal stance``; the stance height alone
    buries it in the deck. ``eval_policy_dhav1w.py`` adds that offset.

    Parameters
    ----------
    drop_height : cliff height [m] — the difficulty knob the harness sweeps.
    run_up      : x of the lip [m], i.e. how far the robot drives before it falls.
    deck_back   : how far the deck extends behind the spawn (-x) [m].
    width       : deck width in y [m] (centred on y=0).
    """
    if drop_height <= 0:
        raise ValueError(f"drop_height must be > 0, got {drop_height}")
    if run_up <= 0:
        raise ValueError(f"run_up must be > 0, got {run_up}")

    hw = width / 2.0
    x0, x1 = -abs(deck_back), run_up
    cx = (x0 + x1) / 2.0
    half_x = (x1 - x0) / 2.0
    half_z = drop_height / 2.0
    deck = (
        f'    <geom name="drop_deck" type="box" material="stair" contype="1" conaffinity="1"\n'
        f'          size="{half_x:.4f} {hw:.4f} {half_z:.4f}" pos="{cx:.4f} 0 {half_z:.4f}"/>\n'
    )
    return (
        _scene_header(f"{robot}_drop_{int(round(drop_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + deck
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def drop_scene_name(drop_height: float) -> str:
    """Canonical filename for a drop scene (h200 = a 2.00 m cliff)."""
    return f"scene_drop_h{int(round(drop_height*100)):03d}.xml"


def write_scene(content: str, name: str, out_dir: Path | None = None,
                robot: str = "dhav1w") -> Path:
    """Write a scene MJCF into the robot's ``xmls/`` (default) and return its path."""
    out_dir = Path(out_dir) if out_dir is not None else ROBOTS[robot][0]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    # cl 66v: several evaluators (two gate watchers on a shared checkout) resolve
    # the same scene at once. write_text truncates first, so a reader could
    # parse an EMPTY file ("ParseXML: empty file scene_flat.xml"). Skip the
    # write when the content is already there; otherwise write a private temp
    # file and rename it over the target (atomic on POSIX).
    try:
        if path.read_text() == content:
            return path
    except OSError:
        pass
    import os
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def resolve_scene(token: str, robot: str = "dhav1w") -> Path:
    """Resolve a ``--scenes`` token to a scene MJCF path, generating if needed.

    Accepted tokens:
      * ``flat``                  -> scene_flat.xml (generated if missing)
      * ``slope:15``              -> sustained 15-degree uphill with 2 m run-up
      * ``stairs``                -> scene_stairs.xml, default 8 cm
      * ``stairs:0.10`` / ``stairs:10`` -> scene_stairs_h10.xml at that height
        (cm if the value is >= 1, else metres)
      * ``stairs:0.35:30``        -> scene_stairs_h35a30.xml: that riser at a
        30 deg pitch, i.e. the tread the angle implies instead of the default
      * ``drop``                  -> scene_drop.xml, the default 2 m cliff
      * ``drop:1.5``              -> scene_drop_h150.xml — the value is ALWAYS
        metres here, never cm (see the branch below)
      * any path ending in ``.xml`` -> used verbatim
    """
    if token.endswith(".xml"):
        p = Path(token)
        if not p.exists():
            raise FileNotFoundError(f"scene xml not found: {token}")
        return p

    if token == "flat":
        return write_scene(build_flat_scene(robot=robot), "scene_flat.xml", robot=robot)

    if token.startswith("slope:"):
        degrees = float(token.split(":", 1)[1])
        if not 0 < degrees < 90:
            raise ValueError(f"scene token {token!r}: slope must be between 0 and 90 degrees")
        return write_scene(build_slope_scene(degrees, robot), f"scene_slope_{degrees:g}.xml", robot=robot)

    if token == "stairs" or token.startswith("stairs:"):
        step_run = STAIR_RUN
        if ":" in token:
            parts = token.split(":")[1:]
            val = float(parts[0])
            step_h = val / 100.0 if val >= 1.0 else val
            if len(parts) > 1:
                step_run = stair_run_for_angle(step_h, float(parts[1]))
            if len(parts) > 2:
                raise ValueError(
                    f"scene token {token!r}: expected stairs:<height>[:<angle>]")
        else:
            step_h = 0.08
        # The bare default keeps its plain filename; everything else is named
        # for its geometry so two grades cannot share one file.
        name = ("scene_stairs.xml"
                if abs(step_h - 0.08) < 1e-9 and abs(step_run - STAIR_RUN) < 1e-9
                else stairs_scene_name(step_h, step_run))
        return write_scene(
            build_stairs_scene(step_height=step_h, step_run=step_run,
                               robot=robot),
            name, robot=robot)

    if token == "uneven" or token.startswith("uneven:"):
        if ":" in token:
            val = float(token.split(":", 1)[1])
            h = val / 100.0 if val >= 1.0 else val
        else:
            h = 0.06
        name = "scene_uneven.xml" if abs(h - 0.06) < 1e-9 else uneven_scene_name(h)
        return write_scene(build_uneven_scene(noise_height=h, robot=robot),
                           name, robot=robot)

    if token == "drop" or token.startswith("drop:"):
        # Height is ALWAYS metres here, unlike stairs/uneven: the ">= 1 means
        # cm" heuristic those use would read 'drop:2' as a 2 cm kerb.
        h = float(token.split(":", 1)[1]) if ":" in token else DROP_HEIGHT
        name = "scene_drop.xml" if abs(h - DROP_HEIGHT) < 1e-9 else drop_scene_name(h)
        return write_scene(build_drop_scene(drop_height=h, robot=robot),
                           name, robot=robot)

    raise ValueError(
        f"unrecognised scene token {token!r}; expected 'flat', 'uneven', 'stairs', "
        "'drop', 'stairs:<height>[:<angle>]', 'uneven:<height>', "
        "'drop:<height_m>', or a "
        "path to a .xml"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate DHAV-1 / DHAV-1W MuJoCo scene files.")
    ap.add_argument("--robot", choices=sorted(ROBOTS), default="dhav1w",
                    help="Robot XML the scene wraps (scenes are written next to it).")
    sub = ap.add_subparsers(dest="kind", required=True)

    p_flat = sub.add_parser("flat", help="flat ground scene")
    p_flat.add_argument("--name", default="scene_flat.xml")

    p_stairs = sub.add_parser("stairs", help="ascending staircase scene")
    p_stairs.add_argument("--step-height", type=float, default=0.08, help="per-step rise [m]")
    # STAIR_RUN, not 0.30: must match the default resolve_scene uses, or the two
    # entry points write different geometry under one scene_stairs_h<cm>.xml.
    p_stairs.add_argument("--step-run", type=float, default=STAIR_RUN,
                          help="tread depth [m]")
    p_stairs.add_argument("--stair-angle", type=float, default=None,
                          help="pitch [deg]; sets the tread from the riser and "
                               "overrides --step-run")
    p_stairs.add_argument("--width", type=float, default=2.0, help="stair width [m]")
    p_stairs.add_argument("--n-steps", type=int, default=64)
    p_stairs.add_argument("--start-x", type=float, default=1.0, help="run-up length [m]")
    p_stairs.add_argument(
        "--name", default=None,
        help="output filename (default scene_stairs.xml for 8 cm, else scene_stairs_h<cm>.xml)",
    )

    p_uneven = sub.add_parser("uneven", help="random rough scene (half-buried spheres)")
    p_uneven.add_argument("--noise-height", type=float, default=0.06, help="peak bump height [m]")
    p_uneven.add_argument("--half-extent", type=float, default=8.0, help="half field side [m]")
    p_uneven.add_argument("--seed", type=int, default=0)
    p_uneven.add_argument("--name", default=None)

    p_fb = sub.add_parser("football", help="natural-grass football pitch with the 100 m track")
    p_fb.add_argument("--grip", default="normal",
                      help="wheel-grass sliding friction: dry (1.0), normal (0.7), wet (0.4) or a number")
    p_fb.add_argument("--rolling", type=float, default=0.014, help="rolling friction [m]")
    p_fb.add_argument("--bump-height", type=float, default=0.04, help="max bump cap [m] (min 1 cm)")
    p_fb.add_argument("--density", type=float, default=0.6, help="bumps per m^2 (training 0.6)")
    p_fb.add_argument("--bumps", choices=("pitch", "track", "none"), default="pitch")
    p_fb.add_argument("--seed", type=int, default=0)
    p_fb.add_argument("--name", default="scene_football.xml")

    p_drop = sub.add_parser("drop", help="sudden-drop scene (deck ending in a cliff)")
    p_drop.add_argument("--drop-height", type=float, default=DROP_HEIGHT, help="cliff height [m]")
    p_drop.add_argument("--run-up", type=float, default=DROP_RUN_UP, help="x of the lip [m]")
    p_drop.add_argument("--width", type=float, default=8.0, help="deck width [m]")
    p_drop.add_argument(
        "--name", default=None,
        help="output filename (default scene_drop.xml for 2 m, else scene_drop_h<cm>.xml)",
    )
    args = ap.parse_args()

    if args.kind == "flat":
        path = write_scene(build_flat_scene(robot=args.robot), args.name, robot=args.robot)
    elif args.kind == "stairs":
        step_run = (args.step_run if args.stair_angle is None
                    else stair_run_for_angle(args.step_height,
                                             args.stair_angle))
        content = build_stairs_scene(
            step_height=args.step_height, step_run=step_run,
            width=args.width, n_steps=args.n_steps, start_x=args.start_x,
            robot=args.robot,
        )
        name = args.name or (
            "scene_stairs.xml"
            if abs(args.step_height - 0.08) < 1e-9
            and abs(step_run - STAIR_RUN) < 1e-9
            else stairs_scene_name(args.step_height, step_run)
        )
        path = write_scene(content, name, robot=args.robot)
    elif args.kind == "drop":
        content = build_drop_scene(
            drop_height=args.drop_height, run_up=args.run_up, width=args.width,
            robot=args.robot,
        )
        name = args.name or (
            "scene_drop.xml" if abs(args.drop_height - DROP_HEIGHT) < 1e-9
            else drop_scene_name(args.drop_height)
        )
        path = write_scene(content, name, robot=args.robot)
    elif args.kind == "football":
        grip = FOOTBALL_GRIP.get(args.grip)
        grip = float(args.grip) if grip is None else grip
        content = build_football_scene(
            grip=grip, rolling=args.rolling, cap_range=(0.01, max(args.bump_height, 0.01)),
            density=args.density, bumps=args.bumps, seed=args.seed, robot=args.robot,
        )
        path = write_scene(content, args.name, robot=args.robot)
    else:  # uneven
        content = build_uneven_scene(
            noise_height=args.noise_height, half_extent=args.half_extent, seed=args.seed,
            robot=args.robot,
        )
        name = args.name or (
            "scene_uneven.xml" if abs(args.noise_height - 0.06) < 1e-9
            else uneven_scene_name(args.noise_height)
        )
        path = write_scene(content, name, robot=args.robot)
    print(f"[scene] wrote {path}")


if __name__ == "__main__":
    main()
