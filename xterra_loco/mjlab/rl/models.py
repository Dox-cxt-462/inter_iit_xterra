"""Actor architecture, symmetry and PPO extensions for DHAV-1W (research plan
Stages 3 and 6).

Three pieces, all selected by name from ``config/dhav1w/rl_cfg.py``:

* :class:`HistoryEstimatorModel` -- the Stage 6 actor: CNN + MLP, the
  param6 network (changelog 21). The 20-frame history
  (20 x 60 = 1200-d, term-major) is internal to the policy: the network reads
  1200 values in training, and the submitted ``final.pt`` is
  :class:`StatefulHistoryPolicy` around it -- ONE 60-d frame in, 16 actions
  out, the 20 frames kept inside (``scripts/export_final_fused.py``).
  Internally::

      x      = normalize(obs_1200)                       (Stage 3, running stats)
      h      = conv stack over time    20 x 60 -> 9 x 64 -> 4 x 64 = 256
               (Conv1d k4 s2, Conv1d k3 s2, activation after each)
      [v, z, e] = estimator(h)     256 -> 256 -> 128 -> 3 + 16 + 16
      o_t    = newest ``trunk_frames`` frames of x      60 each (gathered per term)
      action = mlp([o_t, v, z, e])  60k + 35 -> 512 -> 512 -> 256 -> 128 -> 16

  ``trunk_frames`` is 3 in ``rl_cfg.py`` (215-wide trunk input). The conv
  stack (:class:`HistoryConv1d`) is on when ``conv_channels`` is non-empty;
  without it the estimator reads the flat history (1200 -> 256 -> 128 -> 35).

  ``v`` is an explicit base-velocity estimate supervised against the critic's
  true ``base_lin_vel``; ``z`` is an implicit latent supervised through a
  small training-only decoder that must reconstruct the privileged wheel
  contact flags and payload descriptor (Long et al. 2024, HIMLoco; Dai et al.
  2026). ``e`` (``free_latent_dim``, changelog 17) has no target at all: it is
  shaped by the PPO loss alone and is the one path by which the 0.4 s window
  reaches the trunk without first being turned into a velocity / contact /
  payload estimate -- stride phase and timing, which the trunk otherwise has
  to rebuild from its 3 newest frames (a stance lasts 3-4 control steps, a
  stride 14). Same idea as the unsupervised latent of an RMA adaptation
  module. The estimate ``[v, z, e]`` is INTERNAL to the policy: the robot only
  ever supplies the obs history. A raw checkpoint keeps the 215-wide trunk
  under ``mlp.*`` with the estimator and normalizer beside it, which stock
  tools misread as "a policy that takes 215 inputs";
  ``scripts/export_final_fused.py`` fuses all of it into one 1200 -> 16 MLP
  and wraps it in :class:`StatefulHistoryPolicy` for submission.

  Changelog 67: ``history_encoder="lstm"`` swaps the conv stack for
  :class:`HistoryLSTM` (an LSTM over the same 20 frames, restarted from zero
  on every call, so the policy is still a function of the window), and
  ``locked_actions`` holds chosen action slots (the hips) at exactly 0. An LSTM
  cannot be fused into one MLP; ``export_final_fused.py`` scripts the real
  network into final.pt instead.

* :func:`mirror_dhav1w` -- left/right sagittal mirror of the actor obs and
  the 16-d action (Su et al. 2024; Mittal et al. 2024), used by rsl-rl's
  ``Symmetry`` extension as a mirror LOSS (Stage 3).

* :class:`XTerraPPO` -- stock rsl-rl 5.4 PPO plus three auxiliary losses in
  the same backward pass: estimator velocity MSE, latent reconstruction MSE,
  and the Lipschitz gradient penalty ``||d mu / d obs||^2`` (Chen et al. 2025,
  LCP) that suppresses high-frequency action chatter.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories

from xterra_loco.mjlab.rl.gait_reference import GaitReference

# --------------------------------------------------------------------------- #
# Actor obs layout (term-major, 20 frames). Must match env_cfg._observations;   #
# Dhav1wVelocityRunner asserts it against the built env at startup.            #
# --------------------------------------------------------------------------- #
ACTOR_TERM_NAMES = (
    "command",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "pose_commands",
)
ACTOR_TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)

# Changelog 26: gait clock. ``XTERRA_GAIT_CLOCK=1`` appends a 2-d term
# ``gait_clock`` = (sin, cos) of 2*pi*f*t (t = time since the episode reset,
# f = ``XTERRA_GAIT_FREQ`` Hz) to every actor frame (62-d frames). It is NOT
# a robot input: the submitted final.pt computes it from its own step counter
# (StatefulHistoryPolicy ``clock_period_steps``), so deploy.yaml still lists
# 60 inputs. Appended LAST so a 60-d checkpoint expands by zero-padding
# (scripts/expand_checkpoint_clock.py).
GAIT_CLOCK = os.environ.get("XTERRA_GAIT_CLOCK", "0").strip() not in ("", "0")
GAIT_FREQ = float(os.environ.get("XTERRA_GAIT_FREQ", "3.5") or 3.5)
# trot | pace | bound | pronk | gallop -- per-wheel phase offsets (FL, FR, RL, RR).
# Changelog 33: "gallop" takes XTERRA_GAIT_OFFSETS (default = the gallop found
# offline by scripts/gait_opt.py under the real motor limits, 8.2 m/s with free
# balance: front pair 0.15 apart, rear pair half a stride later).
GAIT_KIND = os.environ.get("XTERRA_GAIT_KIND", "trot").strip() or "trot"
_GALLOP = tuple(float(v) for v in (os.environ.get("XTERRA_GAIT_OFFSETS", "")
                                   or "0,0.15,0.57,0.65").split(","))
GAIT_OFFSETS = {
    "trot": (0.0, 0.5, 0.5, 0.0),
    "pace": (0.0, 0.5, 0.0, 0.5),
    "bound": (0.0, 0.0, 0.5, 0.5),
    "pronk": (0.0, 0.0, 0.0, 0.0),
    "gallop": _GALLOP,
}[GAIT_KIND]
POLICY_DT = 0.02
if GAIT_CLOCK:
    ACTOR_TERM_NAMES = ACTOR_TERM_NAMES + ("gait_clock",)
    ACTOR_TERM_DIMS = ACTOR_TERM_DIMS + (2,)
# Frames of history. ONE constant for the env (env_cfg.ACTOR_HISTORY_LEN
# imports it) and the network. 20 frames (0.4 s at 50 Hz, 1200-d), read by
# the strided conv: the param6/model_11099.pt network. ``XTERRA_HISTORY=6``
# rebuilds the 360-d layout of the runs before changelog 16.
ACTOR_HISTORY = int(os.environ.get("XTERRA_HISTORY", "20"))
NUM_ACTIONS = 16

# Joint / action order: FL(h,t,c,w) FR(...) RL(...) RR(...).
_LEG_SWAP = (1, 0, 3, 2)  # FL<->FR, RL<->RR


def _joint_perm_sign() -> tuple[list[int], list[float]]:
    """Mirror of a 16-d joint-ordered vector: swap left/right legs, negate the
    hip abduction (its axis is body x on every leg, so a mirrored abduction
    has the opposite sign). Thigh, calf and wheel axes are body y on every leg:
    a mirrored leg keeps their sign."""
    perm, sign = [], []
    for leg in range(4):
        src = _LEG_SWAP[leg]
        for j in range(4):
            perm.append(src * 4 + j)
            sign.append(-1.0 if j == 0 else 1.0)
    return perm, sign


def _term_perm_sign(name: str) -> tuple[list[int], list[float]]:
    if name == "command":  # (v_x, v_y, w_z)
        return [0, 1, 2], [1.0, -1.0, -1.0]
    if name == "base_ang_vel":  # (w_x, w_y, w_z)
        return [0, 1, 2], [-1.0, 1.0, -1.0]
    if name == "projected_gravity":  # (g_x, g_y, g_z)
        return [0, 1, 2], [1.0, -1.0, 1.0]
    if name == "pose_commands":  # (height, pitch, roll)
        return [0, 1, 2], [1.0, 1.0, -1.0]
    if name in ("joint_pos", "joint_vel", "actions"):
        return _joint_perm_sign()
    if name == "gait_clock":  # (sin, cos) of the gait phase
        # Swapping left and right legs shifts a trot / pace schedule by half a
        # cycle (FL takes FR's slot): sin, cos -> -sin, -cos. A bound or pronk
        # is left/right symmetric, so its clock is unchanged.
        s = -1.0 if GAIT_OFFSETS[0] != GAIT_OFFSETS[1] else 1.0
        return [0, 1], [s, s]
    raise KeyError(name)


def _actor_mirror_index() -> tuple[torch.Tensor, torch.Tensor]:
    """Gather index and sign over the full term-major actor obs."""
    perm, sign = [], []
    offset = 0
    for name, d in zip(ACTOR_TERM_NAMES, ACTOR_TERM_DIMS):
        p, s = _term_perm_sign(name)
        for f in range(ACTOR_HISTORY):
            base = offset + f * d
            perm += [base + i for i in p]
            sign += s
        offset += d * ACTOR_HISTORY
    return torch.tensor(perm, dtype=torch.long), torch.tensor(sign)


_OBS_PERM, _OBS_SIGN = _actor_mirror_index()
_ACT_PERM, _ACT_SIGN = (torch.tensor(v) for v in _joint_perm_sign())


def _mirror(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return x[..., perm.to(x.device)] * sign.to(x.device, x.dtype)


def mirror_dhav1w(env=None, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """rsl-rl ``data_augmentation_func``: returns ``[original; mirrored]``.

    Only the ``actor`` group is mirrored; other groups are duplicated as-is.
    That is exact for the mirror LOSS (``use_mirror_loss``), which evaluates
    only the actor, and is why the config leaves ``use_data_augmentation`` off:
    augmentation would also feed un-mirrored critic obs to the value loss.
    """
    del env
    obs_out = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = _mirror(obs["actor"], _OBS_PERM, _OBS_SIGN)
        obs_out = torch.cat([obs, mirrored], dim=0)
    act_out = None
    if actions is not None:
        act_out = torch.cat([actions, _mirror(actions, _ACT_PERM, _ACT_SIGN)], dim=0)
    return obs_out, act_out


def newest_frame_index(
    term_dims=ACTOR_TERM_DIMS, history: int = ACTOR_HISTORY, frames: int = 1
) -> torch.Tensor:
    """Indices of the newest ``frames`` frames (60-d each) inside the
    term-major history, term by term, oldest of them first."""
    if not 1 <= frames <= history:
        raise ValueError(f"frames must be in 1..{history}, got {frames}")
    idx, offset = [], 0
    for d in term_dims:
        start = offset + (history - frames) * d
        idx += list(range(start, start + frames * d))
        offset += d * history
    return torch.tensor(idx, dtype=torch.long)


def frame_major_index(
    term_dims=ACTOR_TERM_DIMS, history: int = ACTOR_HISTORY
) -> torch.Tensor:
    """Gather index that reorders the term-major history frame by frame:
    oldest frame first, each frame a full one-step obs in term order."""
    idx = []
    for f in range(history):
        offset = 0
        for d in term_dims:
            idx += list(range(offset + f * d, offset + (f + 1) * d))
            offset += d * history
    return torch.tensor(idx, dtype=torch.long)


class HistoryConv1d(nn.Module):
    """1D convolutions over the time axis of the obs history.

    The 60 one-step values are the channels and the frames the sequence, so
    every filter sees ``kernel`` consecutive frames of all terms and the same
    filter is applied at every position in time. One layer per entry of
    ``channels``; a stride > 1 shortens the sequence. Output is flattened
    channel-major: ``channels[-1] * remaining frames`` features.

    A convolution is a linear map with shared weights, so
    ``scripts/export_final_fused.py`` can still write the actor as one flat
    MLP. It reads the strides from the ``strides`` buffer (kernel sizes are in
    the weight shapes).
    """

    def __init__(
        self,
        term_dims: tuple[int, ...] | list[int],
        history: int,
        channels: tuple[int, ...] | list[int],
        kernels: tuple[int, ...] | list[int],
        strides: tuple[int, ...] | list[int],
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if not (len(channels) == len(kernels) == len(strides)):
            raise ValueError("conv channels, kernels and strides must have one entry per layer")
        self.one_step = int(sum(term_dims))
        self.history = int(history)
        self.convs = nn.ModuleList()
        c_in, frames = self.one_step, self.history
        for c, k, st in zip(channels, kernels, strides):
            if not 1 <= k <= frames:
                raise ValueError(f"conv kernel {k} does not fit {frames} frames")
            self.convs.append(nn.Conv1d(c_in, int(c), int(k), int(st)))
            c_in, frames = int(c), (frames - int(k)) // int(st) + 1
        self.output_dim = c_in * frames
        self.act = resolve_nn_activation(activation)
        self.register_buffer("frame_idx", frame_major_index(term_dims, history))
        self.register_buffer("strides", torch.tensor([int(v) for v in strides], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.index_select(-1, self.frame_idx).reshape(-1, self.history, self.one_step)
        h = h.transpose(1, 2)                                   # (B, channels, frames)
        for conv in self.convs:
            # The convolution written as windows x weight: same parameters and
            # the same result as ``conv(h)``, but a plain matmul, which is
            # 25 % faster forward+backward and twice as fast in the double
            # backward of the Lipschitz penalty than cuDNN on a 20-long sequence.
            k, st = conv.kernel_size[0], conv.stride[0]
            win = h.unfold(2, k, st).permute(0, 2, 1, 3).flatten(2)   # (B, positions, channels*k)
            h = self.act(nn.functional.linear(win, conv.weight.flatten(1), conv.bias))
            h = h.transpose(1, 2)                               # (B, out channels, positions)
        return h.flatten(1)


class LSTMLayer(nn.Module):
    """One LSTM layer, written out step by step (changelog 67).

    Same equations, gate order (i, f, g, o) and parameter names as one layer
    of ``nn.LSTM``. It is written out because cuDNN's LSTM has no double
    backward, and the Lipschitz penalty (``XTerraPPO``, ``create_graph=True``)
    needs one. The loop is also plain TorchScript, so the same module goes
    into final.pt unchanged.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        h, k = self.hidden_size, 1.0 / float(hidden_size) ** 0.5
        self.weight_ih = nn.Parameter(torch.empty(4 * h, int(input_size)).uniform_(-k, k))
        self.weight_hh = nn.Parameter(torch.empty(4 * h, h).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.empty(4 * h).uniform_(-k, k))
        self.bias_hh = nn.Parameter(torch.empty(4 * h).uniform_(-k, k))
        with torch.no_grad():
            # Forget-gate bias +1 (Jozefowicz et al. 2015): the cell keeps
            # its memory over the window from the first update on.
            self.bias_ih[h:2 * h] += 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (B, T, input) -> hidden states (B, T, hidden), zero start state."""
        h_n = self.hidden_size
        xs = nn.functional.linear(x, self.weight_ih, self.bias_ih + self.bias_hh)
        h = x.new_zeros(x.shape[0], h_n)
        c = x.new_zeros(x.shape[0], h_n)
        outs: list[torch.Tensor] = []
        for t in range(x.shape[1]):
            g = xs[:, t] + nn.functional.linear(h, self.weight_hh)
            i = torch.sigmoid(g[:, 0:h_n])
            f = torch.sigmoid(g[:, h_n:2 * h_n])
            u = torch.tanh(g[:, 2 * h_n:3 * h_n])
            o = torch.sigmoid(g[:, 3 * h_n:4 * h_n])
            c = f * c + i * u
            h = o * torch.tanh(c)
            outs.append(h)
        return torch.stack(outs, dim=1)


class HistoryLSTM(nn.Module):
    """LSTM over the time axis of the obs history (changelog 67).

    The term-major history (e.g. 20 x 60 = 1200 values) is reordered frame by
    frame, oldest first, and run through ``layers`` stacked LSTM layers from a
    zero state. The output is the top layer's hidden state after the NEWEST
    frame (``hidden`` features). The window is the policy's whole memory: the
    LSTM restarts from zero on every call, so the policy stays a function of
    the 20-frame window, exactly like the conv encoder. final.pt keeps that
    window inside (``StatefulHistoryPolicy``), and no recurrent state has to be
    carried between PPO steps or saved in rollouts.
    """

    def __init__(
        self,
        term_dims: tuple[int, ...] | list[int],
        history: int,
        hidden: int = 128,
        layers: int = 1,
    ) -> None:
        super().__init__()
        if int(layers) < 1:
            raise ValueError("HistoryLSTM needs at least one layer")
        self.one_step = int(sum(term_dims))
        self.history = int(history)
        self.layers = nn.ModuleList(
            [LSTMLayer(self.one_step if k == 0 else int(hidden), int(hidden)) for k in range(int(layers))]
        )
        self.output_dim = int(hidden)
        self.register_buffer("frame_idx", frame_major_index(term_dims, history))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.index_select(-1, self.frame_idx).reshape(-1, self.history, self.one_step)
        for layer in self.layers:
            h = layer(h)
        return h[:, -1]


# --------------------------------------------------------------------------- #
# Stage 6 actor                                                                #
# --------------------------------------------------------------------------- #
class HistoryEstimatorModel(MLPModel):
    """MLP actor with a fused proprioceptive history estimator.

    Drop-in for ``MLPModel`` (same constructor, same distribution head, same
    rsl-rl interfaces). The obs normalizer, when enabled, runs on the full
    history before both the estimator and the newest-frame gather.
    """

    VEL_DIM = 3

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        estimator_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        latent_dim: int = 16,
        aux_target_dim: int = 12,
        term_dims: tuple[int, ...] | list[int] = ACTOR_TERM_DIMS,
        history_length: int = ACTOR_HISTORY,
        trunk_frames: int = 1,
        conv_channels: tuple[int, ...] | list[int] = (),
        conv_kernels: tuple[int, ...] | list[int] = (),
        conv_strides: tuple[int, ...] | list[int] = (),
        free_latent_dim: int = 0,
        gait_reference: dict | None = None,
        history_encoder: str = "conv",
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        locked_actions: tuple[int, ...] | list[int] = (),
        gated_actions: tuple[int, ...] | list[int] = (),
        gate_vy: tuple[float, float] | list[float] = (0.05, 0.20),
        gate_wz: tuple[float, float] | list[float] = (0.15, 0.35),
    ) -> None:
        # Plain attributes are safe before nn.Module.__init__ and are needed by
        # _get_latent_dim(), which MLPModel.__init__ calls.
        self._one_step_dim = int(sum(term_dims))
        # Extra estimator outputs with no supervised target (PPO shapes them).
        self._free_dim = int(free_latent_dim)
        # Newest frames handed to the trunk beside the estimate. A fast leg
        # stance lasts 2-4 control steps, so one frame carries touchdown /
        # lift-off timing only through joint velocity.
        self._trunk_frames = int(trunk_frames)
        self._latent_dim = int(latent_dim)
        self._num_outputs = int(output_dim)
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        if self.obs_dim != self._one_step_dim * history_length:
            raise ValueError(
                f"HistoryEstimatorModel: actor obs is {self.obs_dim}-d, expected "
                f"{self._one_step_dim} x {history_length}."
            )
        # Optional strided conv stack over time in front of the estimator
        # (changelog 16). Identity adds no state_dict keys, so checkpoints
        # trained without it still load.
        # Changelog 67: ``history_encoder="lstm"`` puts an LSTM over the
        # 20 frames there instead (``history_lstm.*`` keys).
        self.history_lstm: HistoryLSTM | None = None
        if str(history_encoder).lower() == "lstm":
            if len(conv_channels) > 0:
                raise ValueError("history_encoder='lstm' replaces the conv stack: give no conv_channels")
            self.history_conv = nn.Identity()
            self.history_lstm = HistoryLSTM(term_dims, history_length, lstm_hidden, lstm_layers)
            est_in = self.history_lstm.output_dim
        elif str(history_encoder).lower() != "conv":
            raise ValueError(f"history_encoder={history_encoder!r}: use 'conv' or 'lstm'")
        elif len(conv_channels) > 0:
            self.history_conv: nn.Module = HistoryConv1d(
                term_dims, history_length, conv_channels, conv_kernels, conv_strides, activation
            )
            est_in = self.history_conv.output_dim
        else:
            self.history_conv = nn.Identity()
            est_in = self.obs_dim
        self.estimator = MLP(
            est_in,
            self.VEL_DIM + self._latent_dim + self._free_dim,
            estimator_hidden_dims,
            activation,
        )
        # Training-only head: z -> privileged targets. Not used at inference.
        self.aux_decoder = MLP(self._latent_dim, aux_target_dim, (64,), activation)
        # Persistent buffer: the runtime reads the gather index from final.pt.
        self.register_buffer(
            "newest_idx", newest_frame_index(term_dims, history_length, self._trunk_frames)
        )
        self.last_estimate: torch.Tensor | None = None
        # Changelog 66: optimal-gait feed-forward. action mean = reference(raw
        # obs) + mlp(...): the network learns only the correction. The
        # reference's buffers are in the state_dict and its description in
        # agent.yaml (``gait_reference``), so final_weights.pt rebuilds exactly.
        self.gait_ref: GaitReference | None = None
        if gait_reference:
            self.gait_ref = GaitReference(gait_reference, term_dims, ACTOR_TERM_NAMES, history_length)
        # Changelog 67: locked action dimensions (the four hip abductions).
        # Their mean AND their sampled value are exactly 0, so the joint's
        # target is its default (0 rad) in training, in the rollout storage,
        # in the last-action observation and in final.pt alike. The buffer is
        # only registered when something is locked, so older checkpoints load.
        keep = None
        if len(locked_actions) > 0:
            keep = torch.ones(output_dim)
            for i in locked_actions:
                if not 0 <= int(i) < output_dim:
                    raise ValueError(f"locked action {i} outside 0..{output_dim - 1}")
                keep[int(i)] = 0.0
        # A None buffer is not part of the state_dict.
        self.register_buffer("action_keep", keep)
        # Changelog 67b: COMMAND-GATED action dimensions (the hips). Their
        # mean and their exploration noise are scaled per env by
        #     g = clamp(max(ramp(|v_y cmd|, gate_vy), ramp(|w_z cmd|, gate_wz)), 0, 1)
        # read from the NEWEST frame's velocity command (a fixed function, not
        # learned). A straight forward / backward command (v_y = w_z = 0) gives
        # g = 0: the hips are held at their default 0 rad, so they cannot make
        # the robot drift. A sideways or yaw command opens them.
        gate_mask = gate_cmd = gate_lo = gate_hi = None
        if len(gated_actions) > 0:
            gate_mask = torch.zeros(output_dim)
            for i in gated_actions:
                if not 0 <= int(i) < output_dim:
                    raise ValueError(f"gated action {i} outside 0..{output_dim - 1}")
                gate_mask[int(i)] = 1.0
            k = list(ACTOR_TERM_NAMES).index("command")
            start = int(sum(term_dims[:k])) * int(history_length) + (int(history_length) - 1) * int(term_dims[k])
            gate_cmd = torch.tensor([start + 1, start + 2], dtype=torch.long)     # (v_y, w_z) newest
            gate_lo = torch.tensor([float(gate_vy[0]), float(gate_wz[0])])
            gate_hi = torch.tensor([float(gate_vy[1]), float(gate_wz[1])])
            if bool((gate_hi <= gate_lo).any()):
                raise ValueError("gate_vy / gate_wz need lo < hi")
        self.register_buffer("gate_mask", gate_mask)
        self.register_buffer("gate_cmd", gate_cmd)
        self.register_buffer("gate_lo", gate_lo)
        self.register_buffer("gate_hi", gate_hi)

    def action_scale_per_env(self, raw: torch.Tensor) -> torch.Tensor | None:
        """(B, 16) or (16,) multiplier of the action mean and noise, or None.
        Locked dims are 0; gated dims follow the command gate (no gradient:
        the gate is a fixed function of the command)."""
        keep = self.action_keep
        if self.gate_mask is None:
            return keep
        with torch.no_grad():
            c = raw.index_select(-1, self.gate_cmd).abs()
            g = ((c - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0).amax(dim=-1, keepdim=True)
            k = 1.0 - self.gate_mask * (1.0 - g)
            if keep is not None:
                k = k * keep
        return k

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
        if self.gait_ref is None and self.action_keep is None and self.gate_mask is None:
            return super().forward(obs, masks, hidden_state, stochastic_output)
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        out = self.mlp(self._features(self.obs_normalizer(raw)))
        if self.gait_ref is not None:
            out = out + self.gait_ref(raw)
        k = self.action_scale_per_env(raw)
        if k is not None:
            out = out * k
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                if k is not None:
                    # Scale the noise with the mean: N(k mu, (k std)^2). The
                    # log-prob and the KL of the PPO update then describe the
                    # actions actually taken. A fully locked dim gets std
                    # 1e-6 and its sample is set to exactly 0.
                    from torch.distributions import Normal
                    d = self.distribution._distribution
                    self.distribution._distribution = Normal(d.mean, (d.stddev * k).clamp(min=1e-6))
                a = self.distribution.sample()
                return a * (k > 0.0).to(a.dtype) if k is not None else a
            return self.distribution.deterministic_output(out)
        return out

    def _get_latent_dim(self) -> int:
        return (self._one_step_dim * self._trunk_frames + self.VEL_DIM
                + self._latent_dim + self._free_dim)

    @property
    def supervised_latent(self) -> slice:
        """Columns of the estimate that the aux decoder reads (``z``)."""
        return slice(self.VEL_DIM, self.VEL_DIM + self._latent_dim)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized history -> policy-trunk input. Caches the estimate."""
        enc = self.history_lstm(x) if self.history_lstm is not None else self.history_conv(x)
        est = self.estimator(enc)
        self.last_estimate = est
        o_t = x.index_select(-1, self.newest_idx)
        return torch.cat([o_t, est], dim=-1)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        x = super().get_latent(obs, masks, hidden_state)  # concat + normalize
        return self._features(x)

    def mean_from_tensor(self, raw_obs: torch.Tensor, with_ref: bool = True) -> torch.Tensor:
        """Deterministic action from a raw (unnormalized) actor obs tensor.
        ``with_ref=False`` leaves out the fixed gait feed-forward (the Lipschitz
        penalty must only see the trainable part, or it would pay the network
        to cancel the reference's phase dependence)."""
        out = self.mlp(self._features(self.obs_normalizer(raw_obs)))
        if with_ref and self.gait_ref is not None:
            out = out + self.gait_ref(raw_obs)
        k = self.action_scale_per_env(raw_obs)
        if k is not None:
            out = out * k
        if self.distribution is not None:
            return self.distribution.deterministic_output(out)
        return out

    def as_jit(self) -> nn.Module:
        return _ExportEstimatorModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        m = _ExportEstimatorModel(self)
        m.input_size = self.obs_dim
        return m


class _ExportEstimatorModel(nn.Module):
    """TorchScript/ONNX-friendly inference copy (no aux decoder)."""

    is_recurrent = False

    def __init__(self, model: HistoryEstimatorModel) -> None:
        super().__init__()
        import copy

        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        # cl 67: the LSTM encoder takes the conv stack's place when present.
        self.history_conv = copy.deepcopy(
            model.history_lstm if model.history_lstm is not None else model.history_conv)
        self.estimator = copy.deepcopy(model.estimator)
        keep = model.action_keep if model.action_keep is not None else torch.ones(model._num_outputs)
        self.register_buffer("action_keep", keep.detach().clone().float())
        # cl 67b: command gate (all-zero mask = no gate)
        gated = model.gate_mask is not None
        self.register_buffer("gate_mask", model.gate_mask.detach().clone().float() if gated
                             else torch.zeros(model._num_outputs))
        self.register_buffer("gate_cmd", model.gate_cmd.detach().clone() if gated
                             else torch.zeros(2, dtype=torch.long))
        self.register_buffer("gate_lo", model.gate_lo.detach().clone().float() if gated else torch.zeros(2))
        self.register_buffer("gate_hi", model.gate_hi.detach().clone().float() if gated else torch.ones(2))
        self.mlp = copy.deepcopy(model.mlp)
        self.register_buffer("newest_idx", model.newest_idx.clone())
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim
        self.has_ref = model.gait_ref is not None
        self.gait_ref = copy.deepcopy(model.gait_ref) if self.has_ref else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x
        x = self.obs_normalizer(x)
        est = self.estimator(self.history_conv(x))
        o_t = x.index_select(-1, self.newest_idx)
        out = self.mlp(torch.cat([o_t, est], dim=-1))
        if self.has_ref:
            out = out + self.gait_ref(raw)
        c = raw.index_select(-1, self.gate_cmd).abs()
        g = ((c - self.gate_lo.to(c.dtype)) / (self.gate_hi - self.gate_lo).to(c.dtype)).clamp(0.0, 1.0)
        g = g.amax(dim=-1, keepdim=True)
        k = (1.0 - self.gate_mask.to(out.dtype) * (1.0 - g)) * self.action_keep.to(out.dtype)
        out = out * k
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class StatefulHistoryPolicy(nn.Module):
    """Deployment wrapper: ONE frame in, 16 actions out, history kept inside.

    The network reads a 20-frame history (20 x 60 = 1200 values). The
    submitted ``final.pt`` takes only the CURRENT 60-d one-step obs, in
    deploy.yaml term order, and keeps the 20-frame window in a buffer:

        forward(frame: (B, 60)) -> actions: (B, 16)

    Each call shifts the buffer by one frame and appends ``frame``; the
    window is then laid out term-major, oldest first, exactly as mjlab built
    it in training, and passed to the stateless ``inner`` policy (the fused
    normalizer + conv + estimator + trunk MLP). Start of an episode = mjlab's reset: every slot
    of the window is filled with the first frame (``history_backfill``).

    An episode starts when any of these holds:

    * ``reset()`` was called (exported; the repo's evaluators call it at the
      start of every rollout);
    * the batch size changed, or this is the first call;
    * per env: the frame's ``last_action`` slice is exactly zero. Both mjlab
      and the evaluator zero the last action on reset, and a running policy
      never outputs sixteen exact zeros, so this catches a reset by an
      evaluator that does not know about ``reset()``.

    deploy.yaml says so in its ``policy_state`` block, as the submission
    contract requires for any policy that keeps state between calls.
    """

    is_recurrent = False

    def __init__(
        self,
        inner: nn.Module,
        term_dims: tuple[int, ...] | list[int] = ACTOR_TERM_DIMS,
        history: int = ACTOR_HISTORY,
        term_names: tuple[str, ...] | list[str] = ACTOR_TERM_NAMES,
        action_term: str = "actions",
        clock_period_steps: float = 0.0,
        cmd_rate: tuple[float, float, float] | list[float] | None = None,
        step_dt: float = 0.02,
        command_term: str = "command",
    ) -> None:
        super().__init__()
        self.inner = inner
        self.history = int(history)
        self.one_step = int(sum(term_dims))
        names = list(term_names)
        k = names.index(action_term)
        self.act_lo = int(sum(term_dims[:k]))
        self.act_hi = self.act_lo + int(term_dims[k])
        # frame-major flat index -> term-major flat index
        fm = frame_major_index(term_dims, history)
        self.register_buffer("to_term_major", torch.argsort(fm))
        self.register_buffer("buf", torch.zeros(0, self.history, self.one_step))
        # Gait clock (changelog 26): with a period > 0 the LAST term of the
        # frame must be ``gait_clock`` (2-d). The robot supplies the frame
        # without it; the clock is (sin, cos)(2 pi k / period), k = policy
        # steps since this row's episode start -- exactly mjlab's
        # 2 pi f * episode_length_buf * step_dt.
        self.clock_period = float(clock_period_steps)
        if self.clock_period > 0.0:
            if names[-1] != "gait_clock" or int(term_dims[-1]) != 2:
                raise ValueError("clock_period_steps > 0 needs gait_clock as the last 2-d term")
        self.register_buffer("steps", torch.zeros(0))
        # Changelog 65: command-rate limiter, identical to the training
        # command term (XTerraVelocityCommand._apply_rate_limit): the observed
        # (v_x, v_y, w_z) moves toward the commanded value by at most
        # cmd_rate * step_dt per call and restarts from 0 on every reset.
        self.cmd_on = cmd_rate is not None
        c = names.index(command_term)
        self.cmd_lo = int(sum(term_dims[:c]))
        if self.cmd_on and int(term_dims[c]) != 3:
            raise ValueError("cmd_rate needs a 3-d velocity command term")
        rate = [0.0, 0.0, 0.0] if cmd_rate is None else [float(r) for r in cmd_rate]
        self.register_buffer("cmd_step", torch.tensor(rate) * float(step_dt))
        self.register_buffer("cmd_state", torch.zeros(0, 3))
        self.need_reset = True
        self.input_size = self.one_step - (2 if self.clock_period > 0.0 else 0)

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        b = frame.shape[0]
        if self.cmd_on:
            lo = self.cmd_lo
            target = frame[:, lo:lo + 3]
            if self.need_reset or self.cmd_state.shape[0] != b:
                state = torch.zeros_like(target)
            else:
                fresh = (frame[:, self.act_lo:self.act_hi] == 0.0).all(dim=1)
                state = torch.where(fresh.unsqueeze(1), torch.zeros_like(target), self.cmd_state)
            step = self.cmd_step.to(frame.dtype)
            state = state + torch.maximum(torch.minimum(target - state, step), -step)
            self.cmd_state = state.detach()
            frame = torch.cat([frame[:, :lo], state, frame[:, lo + 3:]], dim=1)
        if self.clock_period > 0.0:
            if self.need_reset or self.steps.shape[0] != b:
                k = torch.zeros(b, dtype=frame.dtype, device=frame.device)
            else:
                k = self.steps + 1.0
                fresh = (frame[:, self.act_lo:self.act_hi] == 0.0).all(dim=1)
                k = torch.where(fresh, torch.zeros_like(k), k)
            self.steps = k.detach()
            ph = (2.0 * 3.141592653589793 / self.clock_period) * k
            frame = torch.cat([frame, torch.sin(ph).unsqueeze(1),
                               torch.cos(ph).unsqueeze(1)], dim=1)
        fill = frame.unsqueeze(1).expand(b, self.history, self.one_step)
        if self.need_reset or self.buf.shape[0] != b:
            window = fill.clone()
        else:
            window = torch.cat([self.buf[:, 1:], frame.unsqueeze(1)], dim=1)
            start = (frame[:, self.act_lo:self.act_hi] == 0.0).all(dim=1)
            window = torch.where(start.view(b, 1, 1), fill, window)
        self.buf = window.detach()
        self.need_reset = False
        x = window.reshape(b, self.history * self.one_step).index_select(1, self.to_term_major)
        return self.inner(x)

    @torch.jit.export
    def reset(self) -> None:
        self.need_reset = True


# --------------------------------------------------------------------------- #
# PPO with auxiliary losses                                                    #
# --------------------------------------------------------------------------- #
class XTerraPPO(PPO):
    """rsl-rl 5.4 PPO + estimator / latent-reconstruction / Lipschitz losses.

    ``update()`` is upstream's (rsl-rl-lib==5.4.0, pinned) with the three extra
    terms added to the same loss, so one optimizer step trains everything.
    The critic-obs slices that supervise the estimator are set by the runner
    after construction (``set_aux_targets``), derived from the env's own
    observation layout rather than hard-coded offsets.
    """

    def __init__(
        self,
        actor,
        critic,
        storage,
        estimator_loss_coef: float = 1.0,
        latent_recon_coef: float = 0.5,
        lcp_coef: float = 1.0e-3,
        lcp_batch: int = 1024,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.estimator_loss_coef = estimator_loss_coef
        self.latent_recon_coef = latent_recon_coef
        self.lcp_coef = lcp_coef
        self.lcp_batch = lcp_batch
        self.vel_slice: slice | None = None
        self.aux_slices: list[slice] = []

    def set_aux_targets(self, vel_slice: slice, aux_slices: list[slice]) -> None:
        self.vel_slice = vel_slice
        self.aux_slices = list(aux_slices)

    @property
    def _has_estimator(self) -> bool:
        return isinstance(getattr(self.actor, "_orig_mod", self.actor), HistoryEstimatorModel)

    def _aux_losses(self, batch, n: int) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {}
        actor = getattr(self.actor, "_orig_mod", self.actor)
        if self._has_estimator and self.vel_slice is not None:
            est = actor.last_estimate[:n]
            critic_obs = batch.observations["critic"][:n]
            v_true = critic_obs[:, self.vel_slice]
            losses["estimator"] = nn.functional.mse_loss(est[:, : actor.VEL_DIM], v_true)
            if self.aux_slices:
                target = torch.cat([critic_obs[:, s] for s in self.aux_slices], dim=-1)
                pred = actor.aux_decoder(est[:, actor.supervised_latent])
                losses["latent_recon"] = nn.functional.mse_loss(pred, target)
        if self.lcp_coef > 0.0:
            m = min(self.lcp_batch, n)
            x = batch.observations["actor"][:m].detach().clone().requires_grad_(True)
            if self._has_estimator:
                mu = actor.mean_from_tensor(x, with_ref=False)
            else:
                mu = actor.distribution.deterministic_output(
                    actor.mlp(actor.obs_normalizer(x))
                ) if actor.distribution is not None else actor.mlp(actor.obs_normalizer(x))
            (grad,) = torch.autograd.grad(mu.sum(), x, create_graph=True)
            losses["lipschitz"] = grad.pow(2).sum(dim=-1).mean()
        return losses

    def update(self) -> dict[str, float]:  # noqa: C901 -- mirrors upstream
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        mean_aux: dict[str, float] = {}

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
                        batch.advantages.std() + 1e-8
                    )

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(
                batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
            )
            distribution_params = tuple(
                p[:original_batch_size] for p in self.actor.output_distribution_params
            )
            entropy = self.actor.output_entropy[:original_batch_size]

            # Auxiliary losses read the estimate cached by the forward above,
            # so compute them before any other actor forward pass.
            aux = self._aux_losses(batch, original_batch_size)

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(
                        batch.old_distribution_params, distribution_params
                    )
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
            )
            coefs = {
                "estimator": self.estimator_loss_coef,
                "latent_recon": self.latent_recon_coef,
                "lipschitz": self.lcp_coef,
            }
            for k, v in aux.items():
                loss = loss + coefs[k] * v

            rnd_loss = (
                self.rnd.compute_loss(batch.observations[:original_batch_size])
                if self.rnd
                else None
            )

            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(
                    self.actor, batch, original_batch_size
                )
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()
            for k, v in aux.items():
                mean_aux[k] = mean_aux.get(k, 0.0) + v.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss / num_updates
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss / num_updates
        for k, v in mean_aux.items():
            loss_dict[k] = v / num_updates

        self.storage.clear()
        # Hand the update's freed activations back to the driver. PyTorch's
        # caching allocator would otherwise keep them, and MuJoCo-Warp (its
        # own allocator) runs out of memory on the next rollout (measured at
        # 1536 envs on an 8 GB GPU, changelog 19).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return loss_dict
