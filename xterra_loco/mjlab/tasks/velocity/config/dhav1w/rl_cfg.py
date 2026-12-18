"""RL configuration for the xTerra DHAV-1W (wheeled) velocity tasks.

The actor obs group is 20 frames (``XTERRA_HISTORY``) of a 60-dim one-step obs
(3 command + 3 ang_vel + 3 gravity + 16 joint_pos with zeroed wheels + 16
joint_vel + 16 actions + 3 pose_commands) = 1200 dims, laid out TERM-MAJOR:
mjlab flattens each term's history buffer oldest->newest and concatenates per
term. The 1200-d history is internal to the policy: the deployed ``final.pt``
takes one 60-d frame and keeps the 20 frames inside
(``scripts/export_final_fused.py``).

Research-plan changes (see docs/config_migration.md):

* Stage 3 -- running observation normalization on actor AND critic, and a
  left/right mirror loss (rsl-rl ``Symmetry``, ``mirror_dhav1w``).
* Stage 6 -- the actor is ``HistoryEstimatorModel`` (fused velocity/latent
  estimator over the history, behind the two strided 1D conv layers of
  changelog 16 -- the param6 CNN + MLP) trained by ``XTerraPPO``, which adds
  the estimator, latent-reconstruction and Lipschitz (LCP) losses. Set
  ``USE_HISTORY_ESTIMATOR = False`` to train the stock MLP actor instead;
  ``scripts/_runtime.py`` loads either kind of checkpoint.

Changing any of these is an ARCHITECTURE change (README section 1): train from
scratch and commit this file with the ``final.pt`` it produced.

MJLab instantiates runners as ``runner_cls(env, cfg, log_dir, device)``, so the
deploy-contract assertion below — interleaved per-leg action layout and 16-slot
joint ordering — is forced through a runner subclass. It matters because mjlab
resolves action-term joints in natural model order and the contract depends on
the MJCF joint nesting (see the env_cfg.py docstring).
"""

import os
from dataclasses import dataclass
from typing import Any

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.rl import XTerraOnPolicyRunner
from xterra_loco.mjlab.rl.models import ACTOR_HISTORY, ACTOR_TERM_DIMS, ACTOR_TERM_NAMES

from .rewards_cfg import LEG_ORDER


def _flag(name: str, default: bool) -> bool:
    """Feature switch, overridable from the shell for one-change-per-run
    ablations, e.g. ``XTERRA_ESTIMATOR=0 scripts/train_hs_dhav1w.sh``."""
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() not in ("0", "false", "no", "off")


def _int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v is None or not v.strip() else int(v)


def _ints(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Comma-separated widths, e.g. ``XTERRA_ACTOR_HIDDEN=512,256,128``."""
    v = os.environ.get(name)
    if v is None or not v.strip():
        return default
    return tuple(int(x) for x in v.split(",") if x.strip())


# Stage 6 switch. False = stock rsl-rl MLPModel actor (Stages 1-5, 7 only).
USE_HISTORY_ESTIMATOR = _flag("XTERRA_ESTIMATOR", True)
# Conv1d stack over the 20 frames in front of the estimator. Off = the
# estimator reads the flat 1200-d history. NOT checkpoint compatible across
# the switch: play or resume a run with the value it was trained with.
USE_HISTORY_CONV = _flag("XTERRA_HISTORY_CONV", True)
# 20 frames -> (kernel 4, stride 2) -> 9 -> (kernel 3, stride 2) -> 4 positions
# x 64 filters = 256 features into the estimator MLP. The first layer sees
# 4 frames (80 ms, one stance), the second 8 frames (160 ms) per position.
HISTORY_CONV_CHANNELS = (64, 64)
HISTORY_CONV_KERNELS = (4, 3)
HISTORY_CONV_STRIDES = (2, 2)
# Policy trunk behind [newest frames, estimate].
ACTOR_HIDDEN_DIMS = _ints("XTERRA_ACTOR_HIDDEN", (512, 512, 256, 128))
# Newest frames the trunk reads directly beside the estimate.
TRUNK_FRAMES = _int("XTERRA_TRUNK_FRAMES", 3)
# Estimator outputs with no supervised target, handed to the trunk and shaped
# by PPO alone (models.py docstring). 0 = the [v, z] estimate only.
FREE_LATENT_DIM = _int("XTERRA_FREE_LATENT", 16)
# Every switch above changes the network: play, resume or warm-start a run
# with the values it was trained with. The network of the runs before
# changelog 15 (e.g. param5/model_11100.pt, 360 -> 16) is
#   XTERRA_HISTORY=6 XTERRA_HISTORY_CONV=0 XTERRA_TRUNK_FRAMES=1
#   XTERRA_FREE_LATENT=0 XTERRA_ACTOR_HIDDEN=512,256,128
# Changelog 67: history encoder in front of the estimator. "conv" = the
# strided Conv1d stack above (param6 network); "lstm" = an LSTM over the same
# 20-frame window (``models.HistoryLSTM``: XTERRA_LSTM_HIDDEN units,
# XTERRA_LSTM_LAYERS layers, zero state at the oldest frame, output = hidden
# state after the newest frame). Architecture change: not checkpoint compatible
# with the conv network.
HISTORY_ENCODER = (os.environ.get("XTERRA_HISTORY_ENCODER", "") or "conv").strip().lower()
if HISTORY_ENCODER not in ("conv", "lstm"):
    raise ValueError(f"XTERRA_HISTORY_ENCODER={HISTORY_ENCODER!r}: use 'conv' or 'lstm'")
LSTM_HIDDEN = _int("XTERRA_LSTM_HIDDEN", 128)
LSTM_LAYERS = _int("XTERRA_LSTM_LAYERS", 1)
# Changelog 67: XTERRA_LOCK_HIPS=1 holds the four hip-abduction actions at
# exactly 0 (mean and sample), so the hips stay at their default 0 rad: no
# hip motion, no sideways drift from it, and no sideways stepping either.
LOCK_HIPS = _flag("XTERRA_LOCK_HIPS", False)
HIP_ACTION_INDICES = (0, 4, 8, 12)   # FL_h, FR_h, RL_h, RR_h in the 16-d action
# Changelog 67b: XTERRA_HIP_GATE=1 instead holds the hips at 0 only for straight
# forward / backward commands: the hip actions are scaled by a command gate that
# opens with |v_y| (XTERRA_HIP_GATE_VY "lo hi", m/s) or |w_z| (XTERRA_HIP_GATE_WZ,
# rad/s). Sideways and yaw commands can use the hips; straight runs cannot drift
# through them.
HIP_GATE = _flag("XTERRA_HIP_GATE", False)
if HIP_GATE and LOCK_HIPS:
    raise ValueError("XTERRA_HIP_GATE and XTERRA_LOCK_HIPS are exclusive")


def _pair(name: str, default: tuple[float, float]) -> tuple[float, float]:
    v = os.environ.get(name, "")
    if not v.strip():
        return default
    a, b = (float(x) for x in v.replace(",", " ").split())
    return (a, b)


HIP_GATE_VY = _pair("XTERRA_HIP_GATE_VY", (0.05, 0.20))
HIP_GATE_WZ = _pair("XTERRA_HIP_GATE_WZ", (0.15, 0.35))
# Stage 3 switches.
USE_OBS_NORMALIZATION = _flag("XTERRA_OBS_NORM", True)
USE_SYMMETRY_LOSS = _flag("XTERRA_SYMMETRY", True)
# Stage 6 Lipschitz penalty.
USE_LCP = _flag("XTERRA_LCP", True)

_MODELS = "xterra_loco.mjlab.rl.models"

# Changelog 66: XTERRA_OPTGAIT=<gait json from scripts/optimal_gait.py export>
# puts that gait inside the actor as a fixed feed-forward (gait_reference.py).
OPTGAIT_PATH = os.environ.get("XTERRA_OPTGAIT", "").strip()
# Changelog 66: starting action std (1.0 = mjlab default). The feed-forward
# already walks the robot, so the optimal-gait run explores around it with less.
INIT_STD = float(os.environ.get("XTERRA_INIT_STD", "") or 0.0)


@dataclass
class EstimatorModelCfg(RslRlModelCfg):
    """``RslRlModelCfg`` + the ``HistoryEstimatorModel`` constructor args.

    mjlab passes ``asdict(cfg)`` to the model class, so these fields arrive as
    keyword arguments."""

    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    latent_dim: int = 16
    # foot_contact (4) + payload_system_privileged (8), see the runner.
    aux_target_dim: int = 12
    history_length: int = ACTOR_HISTORY
    # Newest frames the trunk sees directly (1 = the original 79-wide trunk).
    # NOT warm-start compatible across values: the first trunk layer changes
    # width.
    trunk_frames: int = TRUNK_FRAMES
    # Unsupervised estimator outputs for the trunk (0 = none).
    free_latent_dim: int = FREE_LATENT_DIM
    # Temporal conv stack in front of the estimator, one entry per layer
    # (empty = no conv). Set from HISTORY_CONV_* above.
    conv_channels: tuple[int, ...] = ()
    conv_kernels: tuple[int, ...] = ()
    conv_strides: tuple[int, ...] = ()
    # Changelog 66: optimal-gait feed-forward (gait_reference.load_gait dict),
    # None = plain policy. Written into agent.yaml so the organisers' rebuild of
    # final_weights.pt creates the same fixed reference.
    gait_reference: dict | None = None
    # Changelog 67: "conv" or "lstm" history encoder, its size, and the action
    # dimensions held at exactly 0 (hip lock). Written into agent.yaml, so the
    # organisers' rebuild of final_weights.pt makes the same network.
    history_encoder: str = "conv"
    lstm_hidden: int = 128
    lstm_layers: int = 1
    locked_actions: tuple[int, ...] = ()
    # cl 67b: command-gated action dims (hips) and the gate's ramps.
    gated_actions: tuple[int, ...] = ()
    gate_vy: tuple[float, float] = (0.05, 0.20)
    gate_wz: tuple[float, float] = (0.15, 0.35)


@dataclass
class XTerraPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """``RslRlPpoAlgorithmCfg`` + ``XTerraPPO``'s auxiliary-loss settings and
    rsl-rl's ``symmetry_cfg``."""

    estimator_loss_coef: float = 1.0
    latent_recon_coef: float = 0.5
    # Chen et al. 2025 use ~1e-3..2e-3; higher starts to blunt fast ramps.
    lcp_coef: float = 1.0e-3
    lcp_batch: int = 1024
    symmetry_cfg: dict[str, Any] | None = None


_EXPECTED_ACTION_TERMS = [
    f"{kind}_{leg}" for leg in LEG_ORDER for kind in ("Pos", "Vel")
]
_EXPECTED_JOINT_ORDER = [
    f"{leg}_{j}_joint" for leg in LEG_ORDER for j in ("hip", "thigh", "calf", "wheel")
]


def _term_sizes(env, group: str) -> list[tuple[str, int]]:
    """``(term name, flat width)`` of every term in an obs group, in order."""
    om = getattr(env, "unwrapped", env).observation_manager
    sizes = []
    for name, d in zip(om.active_terms[group], om.group_obs_term_dim[group]):
        n = 1
        for x in (d if isinstance(d, (tuple, list)) else (d,)):
            n *= int(x)
        sizes.append((name, n))
    return sizes


def _assert_dhav1w_deploy_contract(env) -> None:
    """Fail fast if the built env's action/joint layout drifts from the
    interleaved deploy contract (identity remap in the controller)."""
    base_env = getattr(env, "unwrapped", env)
    am = base_env.action_manager

    assert list(am.active_terms) == _EXPECTED_ACTION_TERMS, (
        f"dhav1w action terms {list(am.active_terms)} != deploy order "
        f"{_EXPECTED_ACTION_TERMS}"
    )
    dims = list(am.action_term_dim)
    assert dims == [3, 1] * 4, f"dhav1w action term dims {dims} != [3,1]*4"
    flat_targets = [n for t in _EXPECTED_ACTION_TERMS for n in am.get_term(t).target_names]
    assert flat_targets == _EXPECTED_JOINT_ORDER, (
        f"dhav1w flat action joint order {flat_targets} != deploy order "
        f"{_EXPECTED_JOINT_ORDER}"
    )

    robot = base_env.scene["robot"]
    assert list(robot.joint_names) == _EXPECTED_JOINT_ORDER, (
        f"dhav1w model joint order {list(robot.joint_names)} != deploy order "
        f"{_EXPECTED_JOINT_ORDER} (obs blocks index joints in model order)"
    )


# --- Runner -----------------------------------------------------------------
class Dhav1wVelocityRunner(XTerraOnPolicyRunner):
    """``XTerraOnPolicyRunner`` that asserts the dhav1w deploy contract and
    actor obs layout at startup, then wires the estimator's training targets."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        _assert_actor_obs_layout(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if hasattr(self.alg, "set_aux_targets"):
            vel, aux = _critic_aux_slices(env)
            self.alg.set_aux_targets(vel, aux)
            print(f"[INFO] estimator targets: base_lin_vel critic[{vel.start}:{vel.stop}], "
                  f"latent decoder critic {[(s.start, s.stop) for s in aux]}")


def _assert_actor_obs_layout(env) -> None:
    """The mirror map and the estimator's newest-frame gather hard-code the
    actor term order and widths; fail fast if env_cfg drifts from them."""
    actual = _term_sizes(env, "actor")
    expected = [(n, ACTOR_HISTORY * d) for n, d in zip(ACTOR_TERM_NAMES, ACTOR_TERM_DIMS)]
    assert actual == expected, (
        f"actor obs layout {actual} != {expected}; update xterra_loco/mjlab/rl/models.py"
    )


def _critic_aux_slices(env) -> tuple[slice, list[slice]]:
    """Critic-obs slices supervising the estimator, found by term name."""
    offs, start = {}, 0
    for name, n in _term_sizes(env, "critic"):
        offs[name] = slice(start, start + n)
        start += n
    return offs["base_lin_vel"], [offs["foot_contact"], offs["payload"]]


def _symmetry_cfg() -> dict | None:
    if not USE_SYMMETRY_LOSS:
        return None
    # Mirror LOSS only: pi(mirror(o)) should equal mirror(pi(o)). No data
    # augmentation -- that would also need a mirrored critic obs (height scan,
    # terrain patches), which mirror_dhav1w does not build.
    return {
        "data_augmentation_func": f"{_MODELS}:mirror_dhav1w",
        "use_data_augmentation": False,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.5,
    }


# --- PPO config --------------------------------------------------------------
_PPO_CFG = XTerraPpoAlgorithmCfg(
    class_name=f"{_MODELS}:XTerraPPO",
    symmetry_cfg=_symmetry_cfg(),
    lcp_coef=1.0e-3 if USE_LCP else 0.0,
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    # 0.01 drove the mean action std UP from 0.51 to 0.88 over iters 200-2000
    # (wheels 0.87 -> 1.57): the entropy bonus was out-earning the task.
    # Changelog 24: XTERRA_ENTROPY (0.001 only for a final low-noise fine-tune).
    entropy_coef=float(os.environ.get("XTERRA_ENTROPY", "0.005") or 0.005),
    num_learning_epochs=5,
    num_mini_batches=8,
    # Changelog 31: XTERRA_LR sets the STARTING rate (the adaptive schedule
    # moves it from there). A warm start at 1e-3 knocked the donor down for
    # the first ~25 % of every v1 run (ROB: reward 28 vs 55-60, 41 % falls;
    # its rate had ended at 5e-5..1e-4), so pipeline v2 starts warm runs at 1e-4.
    learning_rate=float(os.environ.get("XTERRA_LR", "") or 1.0e-3),
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)

_CRITIC_CFG = RslRlModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    # Stage 3: the 422-d critic mixes 2x-scaled velocities, metre-scale height
    # rays and 100 N contact forces; running mean/var puts them on one scale.
    obs_normalization=USE_OBS_NORMALIZATION,
)


def fixed_action_std_vector() -> list[float] | None:
    """``XTERRA_FIXED_ACTION_STD`` as a 16-vector in action order, or None.

    One value: every action dimension. Four values (changelog 65): per joint
    type ``hip thigh calf wheel``, repeated for FL FR RL RR (the action order).
    The MEAN of the 16 must stay <= 0.30 and no dimension above 0.5: e.g.
    ``0.20 0.40 0.40 0.15`` puts exploration where the gait is made (thigh and
    knee) and keeps the hips near 0 and the wheels quiet, mean 0.2875.
    """
    raw = os.environ.get("XTERRA_FIXED_ACTION_STD")
    if raw is None or not raw.strip():
        return None
    vals = [float(x) for x in raw.replace(",", " ").split()]
    if len(vals) == 1:
        vec = vals * 16
    elif len(vals) == 4:
        vec = vals * 4
    else:
        raise ValueError("XTERRA_FIXED_ACTION_STD takes 1 value or 4 (hip thigh calf wheel)")
    mean = sum(vec) / len(vec)
    if not (min(vec) >= 1e-6 and max(vec) <= 0.5 and mean <= 0.30 + 1e-9):
        raise ValueError(f"XTERRA_FIXED_ACTION_STD: need every std in [1e-6, 0.5] and mean <= 0.30, "
                         f"got {vals} (mean {mean:.4f})")
    return vec


def std_anneal_schedule() -> tuple[float, int, int] | None:
    """``XTERRA_STD_ANNEAL="init start end"`` (changelog 65), or None.

    With a fixed std (``XTERRA_FIXED_ACTION_STD``), every action dimension
    starts at ``init`` and moves linearly to its fixed target between PPO
    iterations ``start`` and ``end``; from ``end`` on it is the target. A
    from-scratch run needs the large start: at a 0.15 wheel std (0.06 m/s of
    rolling noise) run C stood still for 1000 iterations, while every scratch
    run that learned (param6, 11300) started at 1.0.
    """
    raw = os.environ.get("XTERRA_STD_ANNEAL", "")
    if not raw.strip():
        return None
    v = raw.replace(",", " ").split()
    if len(v) != 3:
        raise ValueError("XTERRA_STD_ANNEAL takes 'init start end', e.g. '1.0 500 3000'")
    init, start, end = float(v[0]), int(float(v[1])), int(float(v[2]))
    if not (0.0 < init <= 4.0 and 0 <= start < end):
        raise ValueError(f"XTERRA_STD_ANNEAL: bad schedule {raw!r}")
    return init, start, end


def dhav1w_phase1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner cfg for the registered high-speed task.

    Pair with :class:`Dhav1wVelocityRunner` (60-dim one-step obs x ACTOR_HISTORY
    frames, 20 by default = 1200-d).
    ``num_steps_per_env`` 24: 8192 envs x 24 steps = 196k transitions per update.
    """
    fixed_std = os.environ.get("XTERRA_FIXED_ACTION_STD")
    fixed_vec = fixed_action_std_vector()
    action_std = float(sum(fixed_vec) / len(fixed_vec)) if fixed_vec else (INIT_STD or 1.0)
    std_lo, std_hi = (min(fixed_vec), max(fixed_vec)) if fixed_vec else (1e-6, 4.0)
    anneal = std_anneal_schedule()
    if fixed_vec and anneal:
        # The clamp must admit the higher starting std of the anneal.
        std_hi = max(std_hi, anneal[0])
    actor_cls = EstimatorModelCfg if USE_HISTORY_ESTIMATOR else RslRlModelCfg
    actor_extra = (
        {
            "class_name": f"{_MODELS}:HistoryEstimatorModel",
            **(
                {
                    "conv_channels": HISTORY_CONV_CHANNELS,
                    "conv_kernels": HISTORY_CONV_KERNELS,
                    "conv_strides": HISTORY_CONV_STRIDES,
                }
                if USE_HISTORY_CONV
                else {}
            ),
        }
        if USE_HISTORY_ESTIMATOR
        else {}
    )
    if HISTORY_ENCODER == "lstm" or LOCK_HIPS or HIP_GATE:
        if not USE_HISTORY_ESTIMATOR:
            raise ValueError("XTERRA_HISTORY_ENCODER=lstm / XTERRA_LOCK_HIPS need the history-estimator actor")
    if HISTORY_ENCODER == "lstm":
        for k in ("conv_channels", "conv_kernels", "conv_strides"):
            actor_extra.pop(k, None)
        actor_extra.update(history_encoder="lstm", lstm_hidden=LSTM_HIDDEN, lstm_layers=LSTM_LAYERS)
    if LOCK_HIPS:
        actor_extra["locked_actions"] = HIP_ACTION_INDICES
    if HIP_GATE:
        actor_extra.update(gated_actions=HIP_ACTION_INDICES, gate_vy=HIP_GATE_VY, gate_wz=HIP_GATE_WZ)
    if OPTGAIT_PATH:
        if not USE_HISTORY_ESTIMATOR:
            raise ValueError("XTERRA_OPTGAIT needs the history-estimator actor")
        from xterra_loco.mjlab.rl.gait_reference import load_gait
        actor_extra["gait_reference"] = load_gait(OPTGAIT_PATH)
    return RslRlOnPolicyRunnerCfg(
        actor=actor_cls(
            **actor_extra,
            hidden_dims=ACTOR_HIDDEN_DIMS,
            activation="elu",
            obs_normalization=USE_OBS_NORMALIZATION,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": action_std,
                # Per-dimension std in LINEAR space. "scalar" names the
                # parameterization (vs "log"), not the shape: rsl_rl builds
                # ``std_param = init_std * ones(output_dim)``, so this is a
                # 16-vector, one std per action dim. Checkpoints carry all 16.
                "std_type": "scalar",
                # Cap the std at 4.0 (rsl_rl's default max is 1e6, i.e.
                # unbounded) to close the wheel free-entropy channel: the wheel
                # action terms are scale 5.0 into a (-45, +45) rad/s velocity-
                # target clip, so |action| > 9 saturates, every reward gradient
                # w.r.t. a wheel action is identically zero out there, and
                # entropy_coef keeps paying to grow the std. Observed wheel std climbing
                # 1.18 -> 84.0 over 10.6k iters at a steady ~7e-3/iter while the
                # 12 leg dims sat at 0.68. ``Policy/mean_std`` averages all 16,
                # so this reads as a whole-policy runaway when it is not — log
                # the leg and wheel groups separately.
                #
                # 4.0 was derived for a (-60, +60) clip (3*sigma = 12 = the
                # saturation point). At the actual (-45, +45) clip saturation
                # is at 9 = 2.25*sigma, and the ``wheel_action_saturation``
                # reward prices actions past it. Legs operate at 0.42-0.85, so
                # this never binds on them (a leg dim at 4.0 would be 1.0 rad of
                # noise at the 0.25 position scale).
                #
                # The cap bites in the gradient, not just at sampling time:
                # ``update()`` builds the Normal from
                # ``std_param.clamp(*std_range)`` and ``entropy`` reads that
                # Normal, so clamping zeroes the entropy gradient per-dim above
                # the cap.
                #
                # Warm starts: a checkpoint saved with std > 4.0 loads its raw
                # parameter unchanged, so the EFFECTIVE std is capped but the
                # stored number stays misleading until it decays back under 4.0.
                # Fixed std: the clamp range spans the per-joint values
                # (changelog 65), so the runner's per-dim vector is not altered.
                "std_range": (std_lo, std_hi),
                "learn_std": fixed_std is None,
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=_PPO_CFG,
        # "him" is a legacy name, kept so existing log directories still resolve.
        experiment_name="mjlab/dhav1w_minimal_him_velocity",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=5_000,
        # Raw-action bound at the vecenv wrapper, clamped BEFORE env.step so
        # last_action obs, rate penalties and physics all see the bounded value.
        # 100 is the IsaacLab/controller contract value and a numerical-stability
        # bound only: unclamped, a raw-action/last_action feedback loop runs away
        # on the wheel slice (action_rate cascading -0.1 -> -1e6, Gaussian std ->
        # NaN, actions reaching ~1e8). The PHYSICAL wheel-speed bound is not here
        # — it is the velocity-target clip on the wheel action terms
        # (DHAV1W_WHEEL_VEL_LIMIT), enforced like a <velocity> ctrlrange.
        clip_actions=100.0,
    )

