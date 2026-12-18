"""xTerra DHAV-1W (wheeled) robot constants and configuration for MJLab.

DHAV 1.3 body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the 40 N.m gear-10 actuator, plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.
"""

import dataclasses
import os
from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

DHAV1W_XML: Path = Path(__file__).parent / "xmls" / "dhav1w.xml"
assert DHAV1W_XML.exists(), f"DHAV1W XML not found at {DHAV1W_XML}"


def _diag(name: str) -> float:
    v = os.environ.get(name, "")
    return float(v) if v.strip() else 1.0


# Changelog 27 "find the wall" tests. Each one lifts ONE motor limit, in
# training and (through deploy.yaml + scripts/make_diag_xml.py) in the
# evaluator. A run trained with any of these != 1 breaks the robot spec and
# must NEVER be submitted. Unset = 1.0 = the real robot.
DIAG_KNEE_SPEED = _diag("XTERRA_DIAG_KNEE_SPEED")   # knee no-load speed
DIAG_LEG_TORQUE = _diag("XTERRA_DIAG_LEG_TORQUE")   # hip/thigh/knee torque
DIAG_WHEEL_SPEED = _diag("XTERRA_DIAG_WHEEL_SPEED")  # wheel no-load + top speed
DIAG_ACTIVE = (DIAG_KNEE_SPEED, DIAG_LEG_TORQUE, DIAG_WHEEL_SPEED) != (1.0, 1.0, 1.0)
if DIAG_ACTIVE:
    print(f"[WARN] DIAGNOSTIC motor limits: knee speed x{DIAG_KNEE_SPEED}, "
          f"leg torque x{DIAG_LEG_TORQUE}, wheel speed x{DIAG_WHEEL_SPEED}. "
          "Not the real robot -- never submit this run.")


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(DHAV1W_XML))
    if DIAG_WHEEL_SPEED != 1.0:
        # The XML wheel damping sets the free-spin top speed (see below).
        for j in spec.joints:
            if j.name.endswith("_wheel_joint"):
                j.damping[:] = [WHEEL_JOINT_DAMPING, 0.0, 0.0]
    return spec


KNEE_REDUCTION = 2.0

# Changelog 29: leg PD gains are the team's choice (organiser: "the kp, kd you
# train the policy at"; deploy.yaml carries them). XTERRA_KP / XTERRA_KD set
# hip, thigh and knee together; unset = the starter 40 / 1.
LEG_KP = float(os.environ.get("XTERRA_KP", "") or 40.0)
LEG_KD = float(os.environ.get("XTERRA_KD", "") or 1.0)

# Changelog 36: leg motor torque-speed line. The organiser posted the DYNO
# curve of the real leg actuator on 2026-11-21 (Discord #xterra_mp1, "actually
# tested on a dyno", P50 fit of all 12 units, motoring side, joint side):
#     tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s
# hip/thigh as is; knee = torque x2, speed /2. "You can ignore the physics
# model." mjlab's DcMotor is a straight line capped by effort_limit, so the
# curve is replaced by its CHORD from the corner (9.94 rad/s, 38.71 N.m) to the
# zero-torque speed (24.34 rad/s): exact on the plateau, at most 2.6 N.m BELOW
# the dyno fit in between (conservative -- the review says hardware motors are
# derated, so the policy must not lean on peak torque). Braking side: no dyno
# data yet; the cap is the flat effort limit, as before.
#   XTERRA_MOTOR=dyno (default)  -> 38.71 N.m plateau, sat 65.42, v_nl 24.34
#   XTERRA_MOTOR=legacy          -> the old 40 N.m @ 19.03 rad/s straight line
MOTOR_MODEL = (os.environ.get("XTERRA_MOTOR", "") or "dyno").strip().lower()
DYNO_PLATEAU = 38.71
DYNO_CORNER = 9.9361            # 53.34 - 0.9759 w - 0.04997 w^2 = 38.71
DYNO_ZERO = 24.3353             # 53.34 - 0.9759 w - 0.04997 w^2 = 0


def dyno_leg_torque(w: float) -> float:
    """Organiser's measured hip/thigh curve (motoring side), for reference."""
    w = abs(w)
    return max(0.0, min(DYNO_PLATEAU, 53.34 - 0.9759 * w - 0.04997 * w * w))


if MOTOR_MODEL == "legacy":
    _HIP_EFFORT, _HIP_SAT, _HIP_VNL = 40.0, 40.0, 19.0315
elif MOTOR_MODEL == "dyno":
    _HIP_EFFORT = DYNO_PLATEAU
    _HIP_SAT = DYNO_PLATEAU * DYNO_ZERO / (DYNO_ZERO - DYNO_CORNER)   # 65.42
    _HIP_VNL = DYNO_ZERO
else:
    raise ValueError(f"XTERRA_MOTOR={MOTOR_MODEL!r}: use 'dyno' or 'legacy'")

STIFFNESS_HIP = LEG_KP
DAMPING_HIP = LEG_KD
EFFORT_HIP = _HIP_EFFORT * DIAG_LEG_TORQUE
SATURATION_HIP = _HIP_SAT * DIAG_LEG_TORQUE
HIP_NO_LOAD_SPEED = _HIP_VNL

STIFFNESS_KNEE = LEG_KP
DAMPING_KNEE = LEG_KD
EFFORT_KNEE = EFFORT_HIP * KNEE_REDUCTION
SATURATION_KNEE = SATURATION_HIP * KNEE_REDUCTION
KNEE_NO_LOAD_SPEED = HIP_NO_LOAD_SPEED / KNEE_REDUCTION * DIAG_KNEE_SPEED

ARMATURE_LEG = 0.013841
ARMATURE_WHEEL = 0.01

WHEEL_DAMPING = 0.5
EFFORT_WHEEL = 14.0
WHEEL_SATURATION_EFFORT = EFFORT_WHEEL

# Both wheel speeds are operator spec, hence literals:
#   WHEEL_NO_LOAD_SPEED -- zero-torque intercept, carried by `velocity_limit` /
#     the action clip / deploy.yaml. Not reachable.
#   WHEEL_MAX_SPEED -- the speed the wheel actually reaches; sets the forward
#     ceiling (x DHAV1W_WHEEL_RADIUS 0.086 m = 3.44 m/s).
WHEEL_NO_LOAD_SPEED = 45.0 * DIAG_WHEEL_SPEED
WHEEL_MAX_SPEED = 40.0 * DIAG_WHEEL_SPEED
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 45 only 14*(1 - 40/45) = 1.5556 N.m is left at 40 rad/s, so losses
# must stay under that; the result is 0.0339.
# MUST MATCH `damping` on the `wheel` joint class in xmls/dhav1w.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    WHEEL_SATURATION_EFFORT * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

# Changelog 51: BRAKING side of the leg motors. The review meet (2026-11-28,
# "Dyno curves: leg curve shared ... For braking, flip the existing curve for
# now"): the torque a leg motor can hold while being back-driven follows the
# same torque-speed curve as when it drives, mirrored. mjlab's DcMotor allows
# the FLAT effort limit (38.71 N.m) at any braking speed, which the hardware
# cannot do (e.g. 15 rad/s: ~26 N.m on the curve). XTERRA_LEG_BRAKE=flip
# (SPEED/GATE pipelines) clips |tau| <= g(|w|) in all four quadrants with
# g = clamp(sat * (1 - |w|/v_nl), 0, effort): exactly the old law while
# driving, the mirrored curve while braking. Unset/"flat" = the old law.
# deploy.yaml carries actuator.brake_law so the evaluator applies the same.
# Changelog 54: "flipq" = the organisers' measured curve itself (Discord,
# 2026-11-21: tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), hip/thigh;
# knee x2 torque, /2 speed; "torque speed curve will be used in the
# evaluation, for the braking you can just flip the motoring curve"),
# mirrored into the braking quadrants. Our linear chord (sat 65.42, v_nl
# 24.34) is 1-2.4 N.m BELOW it between 12 and 22 rad/s, where the thigh
# works at a sprint.
# Changelog 67: "quadlin" = the organisers' quadratic curve while DRIVING
# (torque with the joint's motion) and the LINEAR curve while BRAKING (torque
# against the motion): |tau| <= min(limit, sat (1 - |w| / v_nl)), i.e. the
# straight line from the 38.71 N.m plateau corner (9.94 rad/s) to zero torque
# at the no-load speed 24.34 rad/s (knee x2 torque, /2 speed). The two curves
# meet at 0 and at the corner; in between the line is 0-2.6 N.m lower.
LEG_BRAKE_LAW = (os.environ.get("XTERRA_LEG_BRAKE", "") or "flat").strip().lower()
if LEG_BRAKE_LAW not in ("flat", "flip", "flipq", "quadlin"):
    raise ValueError(f"XTERRA_LEG_BRAKE={LEG_BRAKE_LAW!r}: use 'flat', 'flip', 'flipq' or 'quadlin'")

# cl 65e: share of the flipped braking curve, for the G curriculum only
# (scripts/train_g_curriculum.py). In the braking quadrants (torque against the
# joint's motion) the limit is (1 - mix) * flat limit + mix * curve; driving is
# always the curve. 1.0 = the organisers' law (every submitted model).
LEG_BRAKE_MIX = float(os.environ.get("XTERRA_BRAKE_MIX", "") or 1.0)
if not 0.0 <= LEG_BRAKE_MIX <= 1.0:
    raise ValueError(f"XTERRA_BRAKE_MIX={LEG_BRAKE_MIX}: use 0..1")

# Organiser quadratic (joint side, hip/thigh), and the chord's no-load speed /
# stall torque used to recover each joint's gear factor and any derate.
QUAD_C0, QUAD_C1, QUAD_C2 = 53.34, 0.9759, 0.04997
_QUAD_VNL, _QUAD_SAT = 24.3353, 65.42

# Changelog 66e: joint SPEED limit. The organisers' constants file gives hip /
# thigh 19.03 rad/s, knee 9.52 rad/s (2:1), wheel 45 rad/s; the torque curve
# above is right but its zero-torque speed (24.3 / 12.17) is NOT a reachable
# speed. Model: the motor cannot DRIVE a joint past the limit (driving torque
# fades to 0 over the last LEG_SPEED_CAP_RAMP rad/s, motor side, so it does not
# chatter); braking still follows the mirrored curve, so a joint pushed past
# the limit can always be slowed. Motor-side value (= hip/thigh joint speed);
# the knee limit is it / 2. XTERRA_LEG_SPEED_CAP=0 restores the old law.
# 2026-12-02 (cl 66m): the user reverted to the torque curve alone (zero
# torque at 24.3 / 12.17 rad/s is the only speed limit): default OFF.
# XTERRA_LEG_SPEED_CAP=19.0315 re-enables the 19.03 / 9.52 rad/s limit.
LEG_SPEED_CAP = float(os.environ.get("XTERRA_LEG_SPEED_CAP", "") or 0.0)
LEG_SPEED_CAP_RAMP = 0.5

from mjlab.actuator.dc_actuator import DcMotorActuator  # noqa: E402
from mjlab.actuator.pd_actuator import pd_torque  # noqa: E402


def flip_brake_clip(effort, saturation_effort, velocity_limit, force_limit, vel):
    """Symmetric DC-motor clip: |tau| <= clamp(sat * (1 - |w| / v_nl), 0, limit)."""
    import torch
    g = (saturation_effort * (1.0 - vel.abs() / velocity_limit)).clamp(min=0.0)
    g = torch.minimum(g, force_limit)
    return torch.maximum(torch.minimum(effort, g), -g)


def quad_brake_clip(effort, saturation_effort, velocity_limit, force_limit, vel):
    """Organiser curve, all four quadrants: |tau| <= min(limit, m k Q(k |w|)).

    Q(w) = 53.34 - 0.9759 w - 0.04997 w^2 (hip/thigh, joint side). k = gear
    factor = 24.3353 / v_nl (1 hip/thigh, 2 knee: x2 torque, /2 speed);
    m = sat / (65.42 k) = 1 nominally, < 1 when a test derates the motor."""
    import torch
    k = _QUAD_VNL / velocity_limit
    m = saturation_effort / (_QUAD_SAT * k)
    w = k * vel.abs()
    g = (m * k * (QUAD_C0 - QUAD_C1 * w - QUAD_C2 * w * w)).clamp(min=0.0)
    g = torch.minimum(g, force_limit)
    if LEG_BRAKE_MIX < 1.0:
        braking = effort * vel < 0.0
        g = torch.where(braking, (1.0 - LEG_BRAKE_MIX) * force_limit + LEG_BRAKE_MIX * g, g)
    if LEG_SPEED_CAP > 0.0:
        # cl 66e: no driving torque past the joint speed limit (braking unchanged)
        g_drive = g * ((LEG_SPEED_CAP - w) / LEG_SPEED_CAP_RAMP).clamp(0.0, 1.0)
        hi = torch.where(vel > 0.0, g_drive, g)      # positive torque drives a joint moving +
        lo = torch.where(vel < 0.0, g_drive, g)      # negative torque drives a joint moving -
        return torch.maximum(torch.minimum(effort, hi), -lo)
    return torch.maximum(torch.minimum(effort, g), -g)


# cl 67p: braking-curve curriculum. ``alpha`` 1 = the quadlin braking line; 0 = the old
# ("flat") law, whose braking bound is the full force limit. Set per training iteration by
# ``curriculums.brake_blend`` (XTERRA_BRAKE_RAMP_ITERS); never touched in deployment or eval.
BRAKE_BLEND = {"alpha": 1.0}


def quadlin_clip(effort, saturation_effort, velocity_limit, force_limit, vel):
    """cl 67: driving on the organisers' quadratic curve, braking on the line.

    Positive torque drives a joint moving + (w >= 0) and brakes one moving -;
    negative torque the other way round. Driving limit = Q curve (as
    :func:`quad_brake_clip`, cap off), braking limit = the linear chord
    ``clamp(sat (1 - |w| / v_nl), 0, limit)`` (as :func:`flip_brake_clip`)."""
    import torch
    k = _QUAD_VNL / velocity_limit
    m = saturation_effort / (_QUAD_SAT * k)
    w = k * vel.abs()
    g_drive = torch.minimum((m * k * (QUAD_C0 - QUAD_C1 * w - QUAD_C2 * w * w)).clamp(min=0.0), force_limit)
    g_brake = torch.minimum((saturation_effort * (1.0 - vel.abs() / velocity_limit)).clamp(min=0.0),
                            force_limit)
    hi = torch.where(vel >= 0.0, g_drive, g_brake)   # bound on positive torque
    lo = torch.where(vel > 0.0, g_brake, g_drive)    # bound on negative torque
    a = float(BRAKE_BLEND["alpha"])
    if a < 1.0:
        # cl 67p: blend the bounds toward mjlab's stock ``dc_motor_clip`` (the "flat" law,
        # alpha 0 == exactly it). Its bounds go NEGATIVE past the no-load speed (back-EMF
        # braking of an over-speeding joint); quadlin clamps them at 0 (the joint coasts).
        vat = velocity_limit * (1.0 + force_limit / saturation_effort)
        vc = torch.maximum(torch.minimum(vel, vat), -vat)
        top = torch.minimum(saturation_effort * (1.0 - vc / velocity_limit), force_limit)
        bottom = torch.maximum(saturation_effort * (-1.0 - vc / velocity_limit), -force_limit)
        upper = a * hi + (1.0 - a) * top
        lower = a * (-lo) + (1.0 - a) * bottom
        return torch.maximum(torch.minimum(effort, upper), lower)
    return torch.maximum(torch.minimum(effort, hi), -lo)


class FlipBrakeDcMotorActuator(DcMotorActuator):
    """DcMotor whose braking quadrants mirror the driving curve (changelog 51)."""

    @staticmethod
    def control_law(params, cmd):
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return flip_brake_clip(torque, params["saturation_effort"],
                               params["velocity_limit_motor"], params["force_limit"], cmd.vel)

    def _clip_effort(self, effort):
        return flip_brake_clip(effort, self.saturation_effort, self.velocity_limit_motor,
                               self.force_limit, self._joint_vel_clipped)


@dataclasses.dataclass(kw_only=True)
class FlipBrakeDcMotorActuatorCfg(DcMotorActuatorCfg):
    brake_law: str = "flip"

    def build(self, entity, target_ids, target_names):
        return FlipBrakeDcMotorActuator(self, entity, target_ids, target_names)


class QuadBrakeDcMotorActuator(DcMotorActuator):
    """DcMotor on the organisers' quadratic curve, braking mirrored (cl 54)."""

    @staticmethod
    def control_law(params, cmd):
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return quad_brake_clip(torque, params["saturation_effort"],
                               params["velocity_limit_motor"], params["force_limit"], cmd.vel)

    def _clip_effort(self, effort):
        return quad_brake_clip(effort, self.saturation_effort, self.velocity_limit_motor,
                               self.force_limit, self._joint_vel_clipped)


@dataclasses.dataclass(kw_only=True)
class QuadBrakeDcMotorActuatorCfg(DcMotorActuatorCfg):
    brake_law: str = "flipq"

    def build(self, entity, target_ids, target_names):
        return QuadBrakeDcMotorActuator(self, entity, target_ids, target_names)


class QuadLinDcMotorActuator(DcMotorActuator):
    """DcMotor: organisers' quadratic curve driving, linear curve braking (cl 67)."""

    @staticmethod
    def control_law(params, cmd):
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return quadlin_clip(torque, params["saturation_effort"],
                            params["velocity_limit_motor"], params["force_limit"], cmd.vel)

    def _clip_effort(self, effort):
        return quadlin_clip(effort, self.saturation_effort, self.velocity_limit_motor,
                            self.force_limit, self._joint_vel_clipped)


@dataclasses.dataclass(kw_only=True)
class QuadLinDcMotorActuatorCfg(DcMotorActuatorCfg):
    brake_law: str = "quadlin"

    def build(self, entity, target_ids, target_names):
        return QuadLinDcMotorActuator(self, entity, target_ids, target_names)


_LegMotorCfg = {"flip": FlipBrakeDcMotorActuatorCfg,
                "flipq": QuadBrakeDcMotorActuatorCfg,
                "quadlin": QuadLinDcMotorActuatorCfg}.get(LEG_BRAKE_LAW, DcMotorActuatorCfg)

DHAV1W_HIP_ACTUATOR_CFG = _LegMotorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=SATURATION_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
DHAV1W_KNEE_ACTUATOR_CFG = _LegMotorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=SATURATION_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
DHAV1W_WHEEL_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_wheel_joint",),
    stiffness=0.0,
    damping=WHEEL_DAMPING,
    effort_limit=EFFORT_WHEEL,
    saturation_effort=WHEEL_SATURATION_EFFORT,
    velocity_limit=WHEEL_NO_LOAD_SPEED,
    armature=ARMATURE_WHEEL,
)

# Training variants of the leg actuators: 1-4 physics-step action delay. The
# wheels are not delayed.
_LEG_DELAY = dict(delay_min_lag=1, delay_max_lag=4, delay_update_period=0)
DHAV1W_HIP_DELAYED_CFG = dataclasses.replace(DHAV1W_HIP_ACTUATOR_CFG, **_LEG_DELAY)
DHAV1W_KNEE_DELAYED_CFG = dataclasses.replace(DHAV1W_KNEE_ACTUATOR_CFG, **_LEG_DELAY)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.45),
    joint_pos={
        # Hip abduction 0.0: a commanded wide stance that ground friction
        # blocks shows up as static hip torque. Stance height is then
        # 0.44049 m (FK on the compiled model, all four wheels grounded).
        "FL_hip_joint": 0.0,
        "FR_hip_joint": 0.0,
        "RL_hip_joint": 0.0,
        "RR_hip_joint": 0.0,
        "FL_thigh_joint": 0.65,
        "FR_thigh_joint": 0.65,
        "RL_thigh_joint": 0.87,
        "RR_thigh_joint": 0.87,
        "FL_calf_joint": -1.44,
        "FR_calf_joint": -1.44,
        "RL_calf_joint": -1.37528,
        "RR_calf_joint": -1.37528,
        ".*_wheel_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)

_wheel_regex = "^[FR][LR]_wheel_collision$"

# Wheel-ground contact, copied from the wheel geoms of xmls/dhav1w.xml
# (``condim="6" friction="0.8 0.02 0.01"``), which is the model the evaluator
# loads. (sliding, torsional, rolling); the last two only act at condim >= 4.
# The rolling term is a resisting torque of up to 0.01 m x normal force on
# every loaded wheel: 0.56 N.m when rolling on four wheels (which is why
# rolling tops out at 38.35 rad/s, not 40) and about 3 N.m on a stance wheel
# of the fast leg gait (300 N), i.e. all the torque the wheel motor has left
# at that speed. Training used condim 3 / 0.6 until changelog 17, so it had no
# rolling resistance: the same policy ran 6.12 m/s in training and 5.47 m/s in
# the evaluator; with these values training gives 5.39 m/s.
# MUST MATCH the wheel geoms in xmls/dhav1w.xml.
WHEEL_CONDIM = 6
WHEEL_FRICTION = (0.8, 0.02, 0.01)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_wheel_regex: WHEEL_CONDIM, ".*_collision": 1},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: WHEEL_FRICTION},
    solimp={_wheel_regex: (0.9, 0.95, 0.023)},
    # Wheels carry collision bit 2 as well (contype 3): the plane-bump terrain
    # (changelog 30) puts its spheres on bit 2 only, so they collide with the
    # wheels and nothing else, which keeps the GPU broadphase affordable.
    # Everything else is unchanged (bit 1 still matches as before).
    contype={_wheel_regex: 3, ".*_collision": 1},
    # 0 -> 1: robot-robot (self) collision ON. With conaffinity 0 two robot
    # geoms never collide (MuJoCo needs contype & conaffinity to overlap), so
    # in training the legs passed straight through each other and through the
    # trunk, while the eval XML (xmls/dhav1w.xml, collision class contype=1
    # conaffinity=1) and the hardware do not allow that. Parent-child pairs
    # are still excluded by MuJoCo.
    conaffinity=1,
)

DHAV1W_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_ACTUATOR_CFG,
        DHAV1W_KNEE_ACTUATOR_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

DHAV1W_ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_DELAYED_CFG,
        DHAV1W_KNEE_DELAYED_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_dhav1w_robot_cfg(delayed: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=DHAV1W_ARTICULATION_DELAYED if delayed else DHAV1W_ARTICULATION,
    )


# Changelog 29: with XTERRA_KP != 40 the leg action scale shrinks by 40/Kp, so
# one unit of action still asks for the same torque (Kp * scale is constant)
# and a 40/1 checkpoint warm-starts cleanly; only the stiffness around the
# target changes. XTERRA_PD_RESCALE=0 keeps the scale as is.
_PD_RESCALE = (40.0 / LEG_KP) if os.environ.get("XTERRA_PD_RESCALE", "1") != "0" else 1.0
DHAV1W_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125 * _PD_RESCALE,
    ".*_thigh_joint": 0.25 * _PD_RESCALE,
    ".*_calf_joint": 0.25 * _PD_RESCALE,
}

DHAV1W_WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

DHAV1W_WHEEL_VEL_LIMIT = WHEEL_NO_LOAD_SPEED

DHAV1W_WHEEL_RADIUS = 0.086


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_dhav1w_robot_cfg())
    viewer.launch(robot.spec.compile())
