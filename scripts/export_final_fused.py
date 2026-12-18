#!/usr/bin/env python3
"""Turn a training checkpoint into the TorchScript ``submission/final.pt``.

    python scripts/export_final.py logs/.../model_5000.pt

Writes ``submission/final.pt`` (TorchScript) and ``submission/final_weights.pt``
(the raw checkpoint), and copies the run's ``deploy.yaml`` and ``agent.yaml``
next to them.

It knows the stock rsl-rl MLP actor and this repo's HistoryEstimatorModel
(HIM-style). For the latter the obs normalizer and the estimator are FUSED into
the actor MLP (see ``fuse_actor``), so every artifact is one plain
obs_dim -> 16 network: the robot supplies the observation history and the
19 estimator outputs never leave the policy. ``final_weights.pt`` is that same
fused network in stock checkpoint form; the unfused training checkpoint is
kept beside it as ``him_checkpoint.pt``.

IF YOU CHANGED THE ARCHITECTURE beyond that, this script cannot rebuild it for
you. Script your own actor instead; it is three lines, and the contract is all
that matters:

    actor.eval()
    ts = torch.jit.script(actor)        # or torch.jit.trace(actor, example_obs)
    ts.save("submission/final.pt")

THE CONTRACT the scripted module must satisfy:
  * input   a float tensor of shape (B, obs_dim) -- the actor observation,
            exactly as your deploy.yaml describes it
  * output  a float tensor of shape (B, 16) -- the action, deterministic
            (the distribution mean, NOT a sample)
  * no side effects, no hidden state between calls unless your deploy.yaml
    says so

Verify before you push:

    python scripts/export_final.py --check submission/final.pt

STATEFUL EXPORT (the default). The fused network still reads the whole
history (e.g. 20 frames x 60 = 1200 values), but the robot should only supply
the CURRENT 60-d one-step obs. So ``final.pt`` is the fused MLP wrapped in
``models.StatefulHistoryPolicy``::

    final.pt:  forward(obs: (B, 60)) -> actions: (B, 16);  reset() -> None

The 20-frame window (term-major, oldest first, backfilled with the first frame
of an episode, exactly as mjlab built it in training) lives INSIDE the policy.
deploy.yaml is rewritten with ``history_size: 1``, ``policy_input_dim: 60``
and a ``policy_state`` block describing the internal history and its reset.
agent.yaml is copied unchanged (it describes the real network), and
``final_weights.pt`` is the RAW training checkpoint (optimizer dropped), which
the repo's HistoryEstimatorModel built from that agent.yaml loads strictly.

Pass ``--flat`` for the old behaviour: a stateless obs_dim (1200) -> 16 MLP,
plus ``final_weights.pt`` and the rewritten agent.yaml.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))



def _detect_gait_clock(argv: list[str]) -> None:
    """Changelog 26: a run trained with XTERRA_GAIT_CLOCK=1 lists a
    ``gait_clock`` term in its deploy.yaml. Set the same env vars before
    models.py is imported, so the actor layout (62-d frames) matches."""
    import os
    import re
    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        p = Path(arg)
        for cand in (p.parent / "params" / "deploy.yaml", p.parent / "deploy.yaml"):
            if not cand.exists():
                continue
            m = re.search(r"- name: gait_clock\n(?:.*\n)*?\s+freq: ([0-9.eE+-]+)", cand.read_text())
            if m:
                os.environ["XTERRA_GAIT_CLOCK"] = "1"
                os.environ["XTERRA_GAIT_FREQ"] = m.group(1)
                print(f"[INFO] {cand} has a gait clock ({m.group(1)} Hz): exporting "
                      "with the clock inside final.pt")
            return


_detect_gait_clock(sys.argv)

from xterra_loco.mjlab.rl.models import (  # noqa: E402
    ACTOR_TERM_DIMS,
    ACTOR_TERM_NAMES,
    GAIT_CLOCK,
    GAIT_FREQ,
    POLICY_DT,
    StatefulHistoryPolicy,
    newest_frame_index,
)

from xterra_loco.mjlab.rl.gait_reference import AddGaitReference, GaitReference  # noqa: E402

# Policy ticks per gait cycle (0 = no clock).
CLOCK_PERIOD = 1.0 / (GAIT_FREQ * POLICY_DT) if GAIT_CLOCK else 0.0
CLOCK_DIM = 2 if GAIT_CLOCK else 0

NUM_ACTIONS = 16

_ACT = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh,
        "selu": nn.SELU, "crelu": nn.ReLU, "lrelu": nn.LeakyReLU}


def _activation(run_dir: Path) -> str:
    """The actor activation, read from the run's agent.yaml (weights omit it)."""
    for cand in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml"):
        if not cand.exists():
            continue
        in_actor = False
        for line in cand.read_text().splitlines():
            if line and not line[0].isspace():
                in_actor = line.rstrip() == "actor:"
                continue
            s = line.strip()
            if in_actor and s.startswith("activation:"):
                return s.split(":", 1)[1].strip().strip("'\"") or "elu"
    print("[WARN] no agent.yaml found; assuming activation 'elu'")
    return "elu"


def build_stock_actor(ckpt: dict, activation: str) -> tuple[nn.Module, list[int]]:
    """Rebuild the stock rsl-rl MLP actor from its state_dict."""
    sd = ckpt["actor_state_dict"]
    idx = sorted({int(k.split(".")[1]) for k in sd
                  if k.startswith("mlp.") and k.endswith(".weight")})
    if not idx:
        raise SystemExit(
            "[ERROR] 'actor_state_dict' has no 'mlp.N.weight' keys, so this is "
            "not the stock MLP actor. Script your own actor -- see the module "
            "docstring in this file."
        )
    dims = ([int(sd[f"mlp.{idx[0]}.weight"].shape[1])]
            + [int(sd[f"mlp.{i}.weight"].shape[0]) for i in idx])
    act = _ACT.get(activation.lower(), nn.ELU)
    layers: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), act()]
    net = nn.Sequential(*layers[:-1])            # no activation on the output
    net.load_state_dict({k[len("mlp."):]: v for k, v in sd.items()
                         if k.startswith("mlp.")})
    net.eval()
    return net, dims


# One-step widths of the actor observation terms, for the per-input bounds the
# fusion needs. Names are deploy.yaml's.
_TERM_DIMS = {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3,
              "joint_pos_rel": 16, "joint_vel_rel": 16, "last_action": 16,
              "pose_commands": 3, "gait_clock": 2}
_DEFAULT_BOUND = 100.0      # deploy.yaml's per-term clip


_GAIT_REF_INFO: dict | None = None


def _gait_reference(sd: dict, run_dir: Path, hist: int) -> GaitReference | None:
    """Changelog 66: the optimal-gait feed-forward of an XTERRA_OPTGAIT run,
    rebuilt from agent.yaml and checked against the checkpoint's buffers."""
    global _GAIT_REF_INFO
    keys = {k[len("gait_ref."):]: v for k, v in sd.items() if k.startswith("gait_ref.")}
    if not keys:
        return None
    agent = next((c for c in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml") if c.exists()), None)
    if agent is None:
        raise SystemExit("[ERROR] checkpoint has a gait reference but no agent.yaml describes it")
    gait = (yaml.load(agent.read_text(), Loader=_TupleLoader)["actor"] or {}).get("gait_reference")
    if not gait:
        raise SystemExit(f"[ERROR] {agent} has no actor.gait_reference")
    if not GAIT_CLOCK or abs(GAIT_FREQ - float(gait["freq"])) > 1e-6:
        raise SystemExit(f"[ERROR] gait reference at {gait['freq']} Hz needs the gait clock at the same "
                         f"frequency (clock={GAIT_CLOCK}, {GAIT_FREQ} Hz)")
    g = GaitReference(gait, ACTOR_TERM_DIMS, ACTOR_TERM_NAMES, hist)
    g.load_state_dict(keys, strict=True)
    g.eval()
    _GAIT_REF_INFO = {"freq_hz": float(gait["freq"]), "leg_offsets": [float(o) for o in gait["offsets"]],
                      "blend_speed_band": [float(gait["v_lo"]), float(gait["v_hi"])],
                      "source": str(gait.get("source", ""))}
    print(f"[INFO] optimal-gait feed-forward inside final.pt: {gait['freq']:.3f} Hz, offsets "
          f"{[round(float(o), 3) for o in gait['offsets']]}, blend {gait['v_lo']}-{gait['v_hi']} m/s")
    return g


_ARCH_INFO: dict | None = None


def _build_from_agent(agent_path: Path, sd: dict, hist: int):
    """HistoryEstimatorModel built from agent.yaml (as the organisers rebuild
    final_weights.pt) with the checkpoint loaded strictly, in eval mode."""
    import inspect
    from tensordict import TensorDict
    from xterra_loco.mjlab.rl.models import HistoryEstimatorModel

    actor_cfg = dict(yaml.load(agent_path.read_text(), Loader=_TupleLoader)["actor"])
    if not str(actor_cfg.get("class_name", "")).endswith("HistoryEstimatorModel"):
        raise SystemExit(f"[ERROR] {agent_path}: actor is {actor_cfg.get('class_name')}, "
                         "expected HistoryEstimatorModel")
    accepted = set(inspect.signature(HistoryEstimatorModel.__init__).parameters)
    kwargs = {k: (tuple(v) if isinstance(v, list) else v)
              for k, v in actor_cfg.items() if k in accepted}
    for k in ("obs", "obs_groups", "obs_set", "output_dim"):
        kwargs.pop(k, None)
    one_step = int(sum(ACTOR_TERM_DIMS))
    obs = TensorDict({"actor": torch.zeros(1, one_step * hist)}, batch_size=[1])
    model = HistoryEstimatorModel(obs, {"actor": ["actor"]}, "actor", NUM_ACTIONS, **kwargs)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def _export_lstm(a, ckpt: dict, sd: dict, run_dir: Path, deploy: dict) -> int:
    """Changelog 67: an LSTM history encoder cannot be folded into one MLP.
    final.pt carries the real network (normalizer, LSTM over the 20 frames,
    estimator, trunk, hip lock) inside the same StatefulHistoryPolicy: one
    60-d frame in, 16 actions out, the 20 frames kept inside. Checked against
    a float64 copy of the checkpoint's own forward."""
    global _ARCH_INFO
    import copy

    if any(k.startswith("gait_ref.") for k in sd):
        raise SystemExit("[ERROR] LSTM export with an optimal-gait feed-forward is not supported")
    agent = next((c for c in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml") if c.exists()), None)
    if agent is None:
        raise SystemExit("[ERROR] the LSTM network is rebuilt from the run's agent.yaml; none found "
                         f"next to {a.checkpoint}")
    one_step = int(sum(ACTOR_TERM_DIMS))
    if "history_lstm.frame_idx" in sd:
        hist = int(sd["history_lstm.frame_idx"].numel()) // one_step
    elif "history_conv.frame_idx" in sd:
        hist = int(sd["history_conv.frame_idx"].numel()) // one_step
    else:
        hist = int(sd["obs_normalizer._mean"].numel()) // one_step
    model = _build_from_agent(agent, sd, hist)
    ref_model = copy.deepcopy(model).double().eval()

    class Ref(nn.Module):
        def forward(self, obs):
            return ref_model.mean_from_tensor(obs.double())

    ref = Ref().eval()
    inner = model.as_jit().eval()
    torch.manual_seed(0)
    if "obs_normalizer._mean" in sd:
        mu = sd["obs_normalizer._mean"].float().reshape(1, -1)
        sg = sd["obs_normalizer._std"].float().reshape(1, -1)
    else:
        mu, sg = torch.zeros(1, one_step * hist), torch.ones(1, one_step * hist)
    obs = torch.cat([mu + 3.0 * sg * torch.randn(2048, one_step * hist),
                     torch.randn(512, one_step * hist), torch.zeros(1, one_step * hist)])
    bound = _input_bounds(deploy, one_step * hist).float()
    obs = torch.maximum(torch.minimum(obs, bound), -bound)
    with torch.inference_mode():
        err = (inner(obs).double() - ref(obs)).abs().max().item()
    if err > 2e-3:
        raise SystemExit(f"[ERROR] inference copy differs from the checkpoint by {err:.3e}")
    print(f"[INFO] actor (inference copy, not fused) matches the checkpoint to {err:.1e}")
    keep = sd.get("action_keep")
    locked = [] if keep is None else [int(i) for i in (keep == 0).nonzero().flatten().tolist()]
    if "history_lstm.layers.0.weight_hh" in sd:
        n_layers = len({k.split(".")[2] for k in sd if k.startswith("history_lstm.layers.")})
        hidden = int(sd["history_lstm.layers.0.weight_hh"].shape[1])
        encoder = (f"LSTM, {n_layers} layer(s) x {hidden} units, over the {hist}-frame window "
                   "(zero state at the oldest frame, output after the newest)")
    else:
        convs = _conv_layers(sd)
        encoder = (f"Conv1d stack over the {hist}-frame window ("
                   + ", ".join(f"{int(w.shape[0])} ch k{int(w.shape[2])} s{st}" for w, _, st in convs)
                   + ") + estimator + MLP, not fused (the command gate needs the real network)")
    _ARCH_INFO = {
        "encoder": encoder,
        "locked_actions": locked,
        "locked_actions_what": ("these action slots are always exactly 0 (the hip abductions: "
                                "target = default 0 rad, held by the PD)") if locked else "none",
    }
    gmask = sd.get("gate_mask")
    if gmask is not None:
        gated = [int(i) for i in (gmask > 0).nonzero().flatten().tolist()]
        lo, hi = sd["gate_lo"].tolist(), sd["gate_hi"].tolist()
        _ARCH_INFO["command_gated_actions"] = gated
        _ARCH_INFO["command_gate"] = (
            f"slots {gated} (hips) are multiplied by g = clamp(max((|v_y cmd| - {lo[0]:g}) / "
            f"{hi[0] - lo[0]:g}, (|w_z cmd| - {lo[1]:g}) / {hi[1] - lo[1]:g}), 0, 1), read from the "
            "(rate-limited) command inside final.pt: 0 on a straight forward/backward command "
            "(hips held at 0 rad, no drift), 1 for sideways or yaw commands")
    print(f"[INFO] {_ARCH_INFO['encoder']}; locked actions {locked}; "
          f"gated actions {_ARCH_INFO.get('command_gated_actions', [])}")
    return _export_stateful(a, ckpt, sd, inner, ref, deploy, [one_step * hist, NUM_ACTIONS], run_dir)


def _load_deploy(run_dir: Path) -> dict:
    for cand in (run_dir / "params" / "deploy.yaml", run_dir / "deploy.yaml"):
        if cand.exists():
            import yaml
            return yaml.safe_load(cand.read_text()) or {}
    return {}


def _input_bounds(deploy: dict, obs_dim: int) -> torch.Tensor:
    """|obs_i| can never exceed this: the term's clip times its scale.

    The history is term-major (each term's frames contiguous), so every input
    of a term shares its bound. Falls back to the +-100 clip for all inputs
    when deploy.yaml does not describe the layout.
    """
    out = torch.full((obs_dim,), _DEFAULT_BOUND, dtype=torch.float64)
    terms = deploy.get("observations") or []
    hist = int(deploy.get("history_size") or 0)
    dims = [_TERM_DIMS.get(t.get("name"), 0) for t in terms]
    if not terms or not hist or 0 in dims or sum(dims) * hist != obs_dim:
        print("[WARN] deploy.yaml does not describe the obs layout; assuming "
              f"every input is clipped to +-{_DEFAULT_BOUND:g}")
        return out
    off = 0
    for t, d in zip(terms, dims):
        clip = t.get("clip") or [-_DEFAULT_BOUND, _DEFAULT_BOUND]
        bound = max(abs(float(clip[0])), abs(float(clip[1]))) * abs(float(t.get("scale", 1.0)))
        out[off:off + d * hist] = bound
        off += d * hist
    return out


def _linears(sd: dict, prefix: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """[(weight, bias), ...] of a flat rsl-rl MLP stored under ``prefix.N.*``."""
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd
                  if k.startswith(prefix) and k.endswith(".weight")})
    return [(sd[f"{prefix}{i}.weight"].double(), sd[f"{prefix}{i}.bias"].double())
            for i in idx]


def _conv_layers(sd: dict) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """[(weight, bias, stride), ...] of the history conv stack, or []."""
    idx = sorted({int(k.split(".")[2]) for k in sd
                  if k.startswith("history_conv.convs.") and k.endswith(".weight")})
    if not idx:
        return []
    strides = sd["history_conv.strides"].long().tolist()
    return [(sd[f"history_conv.convs.{i}.weight"].double(),
             sd[f"history_conv.convs.{i}.bias"].double(), int(strides[n]))
            for n, i in enumerate(idx)]


def _convs_as_linears(sd: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The history conv stack (``history_conv.*``) as equivalent dense layers,
    the first one on the normalized term-major obs; [] when the checkpoint has
    no conv.

    A convolution is linear, so pushing the identity matrix through it (bias
    off) gives the dense weight column by column. Each layer's output order is
    the model's: channel-major, ``channels x remaining frames``.
    """
    out = []
    for n, (w, b, stride) in enumerate(_conv_layers(sd)):
        c_in = int(w.shape[1])
        if n == 0:      # regroup the term-major obs frame by frame
            idx = sd["history_conv.frame_idx"].long()
            width = idx.numel()
            x = torch.eye(width, dtype=torch.float64).index_select(-1, idx)
            x = x.reshape(width, width // c_in, c_in).transpose(1, 2)
        else:
            width = int(out[-1][0].shape[0])
            x = torch.eye(width, dtype=torch.float64).reshape(width, c_in, width // c_in)
        dense = nn.functional.conv1d(x, w, stride=stride).flatten(1).T.contiguous()
        out.append((dense, b.repeat_interleave(dense.shape[0] // w.shape[0])))
    return out


def fuse_actor(sd: dict, activation: str, deploy: dict) -> tuple[dict, list[int], bool]:
    """Fold the obs normalizer and the history estimator INTO the actor MLP.

    The organisers' tools size and run a policy from ``actor_state_dict``'s
    ``mlp.N.*`` alone: a flat Linear/activation stack fed the raw observation.
    A HistoryEstimatorModel checkpoint stores the 79-wide policy trunk under
    that name, with the estimator and normalizer beside it, so those tools see
    a policy that wants 79 numbers from the robot. The 19 estimator outputs
    are internal to the policy (HIM = hybrid INTERNAL model); this rewrites the
    same function as one flat MLP whose first layer takes the full history::

        layer 0   obs(360) -> [estimator hidden 1 | newest frame + c]   normalizer folded in
        layer 1            -> [estimator hidden 2 | newest frame + c]
        layer 2            -> trunk hidden 1      (estimator output layer and
                                                   the offset c folded in)
        layer 3..          -> rest of the trunk, unchanged

    The newest frame has to cross two activations untouched. ELU/ReLU are the
    identity on positive inputs, so each of its values is carried as
    ``x + c`` with ``c`` chosen from the input's clip bound so that ``x + c``
    is always >= 1, and ``c`` is subtracted again inside layer 2. Within the
    clip range deploy.yaml declares, the fused net equals the original.

    With the history conv stack (``history_conv.*`` keys) each Conv1d becomes
    one more layer in front, written out as a dense layer; the first takes the
    place of "estimator hidden 1" in layer 0 and the estimator layers move
    down.

    Returns ``(state_dict with only mlp.* [+ std], layer widths, was_fused)``.
    A stock checkpoint with no estimator and no normalizer is passed through.
    """
    trunk = _linears(sd, "mlp.")
    if not trunk:
        raise SystemExit(
            "[ERROR] 'actor_state_dict' has no 'mlp.N.weight' keys, so this is "
            "not an rsl-rl MLP actor. Script your own actor -- see the module "
            "docstring in this file."
        )
    has_est = any(k.startswith("estimator.") for k in sd)
    has_norm = "obs_normalizer._mean" in sd
    convs = _convs_as_linears(sd) if has_est else []
    obs_dim = (int(convs[0][0].shape[1]) if convs
               else int(sd["estimator.0.weight"].shape[1]) if has_est
               else int(trunk[0][0].shape[1]))

    if has_norm:
        mean = sd["obs_normalizer._mean"].double().reshape(-1)
        # rsl-rl EmpiricalNormalization: (x - mean) / (std + eps), eps = 1e-2
        inv = 1.0 / (sd["obs_normalizer._std"].double().reshape(-1) + 1e-2)
        if mean.numel() != obs_dim:
            raise SystemExit(
                f"[ERROR] normalizer width {mean.numel()} != obs dim {obs_dim}")
    else:
        mean = torch.zeros(obs_dim, dtype=torch.float64)
        inv = torch.ones(obs_dim, dtype=torch.float64)

    def fold_norm(w, b):        # layer(norm(obs)) as a layer on raw obs
        return w * inv, b - w @ (mean * inv)

    if not has_est:
        layers = [fold_norm(*trunk[0])] + trunk[1:]
    else:
        if activation.lower() not in ("elu", "relu", "crelu"):
            raise SystemExit(
                f"[ERROR] cannot fuse the estimator through activation "
                f"{activation!r}: the newest-frame carry needs one that is the "
                "identity on positive inputs (elu, relu).")
        est = _linears(sd, "estimator.")
        if convs:       # each conv + activation = one more hidden layer
            est = convs + est
            print("[INFO] history conv stack written as dense layers "
                  + " -> ".join(str(v) for v in [obs_dim] + [int(w.shape[0]) for w, _ in convs]))
        idx = sd["newest_idx"].long()
        n_new, n_est = idx.numel(), int(est[-1][0].shape[0])
        t1_w, t1_b = trunk[0]
        if t1_w.shape[1] != n_new + n_est:
            raise SystemExit(
                f"[ERROR] trunk takes {t1_w.shape[1]} inputs but newest frame "
                f"({n_new}) + estimator ({n_est}) does not match")
        t1_new, t1_est = t1_w[:, :n_new], t1_w[:, n_new:]

        # Carry offset: normalized newest frame + c >= 1 over the clip range.
        bound = _input_bounds(deploy, obs_dim)[idx]
        c = (bound + mean[idx].abs()) * inv[idx] + 1.0

        layers = []
        carry_w = torch.zeros(n_new, obs_dim, dtype=torch.float64)
        carry_w[torch.arange(n_new), idx] = inv[idx]
        carry_b = -mean[idx] * inv[idx] + c
        w, b = fold_norm(*est[0])
        layers.append((torch.cat([w, carry_w]), torch.cat([b, carry_b])))
        eye = torch.eye(n_new, dtype=torch.float64)
        for w, b in est[1:-1]:
            layers.append((torch.block_diag(w, eye),
                           torch.cat([b, torch.zeros(n_new, dtype=torch.float64)])))
        e_w, e_b = est[-1]      # linear output layer: merge into the trunk's first
        layers.append((torch.cat([t1_est @ e_w, t1_new], dim=1),
                       t1_b + t1_est @ e_b - t1_new @ c))
        layers += trunk[1:]
        print(f"[INFO] history estimator {obs_dim} -> ... -> {n_est} fused into "
              "the actor (internal)")
    if has_norm:
        print("[INFO] obs normalizer folded into layer 0")

    fused = {k: v.clone() for k, v in sd.items() if k.startswith("distribution.")}
    for n, (w, b) in enumerate(layers):
        fused[f"mlp.{2 * n}.weight"] = w.float()
        fused[f"mlp.{2 * n}.bias"] = b.float()
    dims = [obs_dim] + [int(w.shape[0]) for w, _ in layers]
    return fused, dims, (has_est or has_norm)


def _reference_actor(sd: dict, activation: str) -> nn.Module:
    """The checkpoint's own inference path, unfused -- to verify the fusion."""
    act = _ACT.get(activation.lower(), nn.ELU)

    def seq(prefix):
        pairs = _linears(sd, prefix)
        mods: list[nn.Module] = []
        for w, b in pairs:
            lin = nn.Linear(w.shape[1], w.shape[0]).double()
            lin.weight.data, lin.bias.data = w.clone(), b.clone()
            mods += [lin, act()]
        return nn.Sequential(*mods[:-1])

    trunk = seq("mlp.")
    est = seq("estimator.") if any(k.startswith("estimator.") for k in sd) else None
    idx = sd["newest_idx"].long() if est is not None else None
    convs = _conv_layers(sd)    # the real convolutions, not their dense rewrite
    if convs:
        fidx = sd["history_conv.frame_idx"].long()
        one_step = int(convs[0][0].shape[1])
        hist = fidx.numel() // one_step
        conv_act = act()
    if "obs_normalizer._mean" in sd:
        mean = sd["obs_normalizer._mean"].double().reshape(1, -1)
        denom = sd["obs_normalizer._std"].double().reshape(1, -1) + 1e-2
    else:
        mean, denom = 0.0, 1.0

    class Ref(nn.Module):
        def forward(self, obs):
            x = (obs.double() - mean) / denom
            if est is not None:
                h = x
                if convs:
                    h = x.index_select(-1, fidx).reshape(-1, hist, one_step)
                    h = h.transpose(1, 2)
                    for w, b, stride in convs:
                        h = conv_act(nn.functional.conv1d(h, w, b, stride=stride))
                    h = h.flatten(1)
                x = torch.cat([x.index_select(-1, idx), est(h)], dim=-1)
            return trunk(x)

    return Ref().eval()


def _rewrite_agent_yaml(text: str, hidden: list[int]) -> str:
    """Make agent.yaml's ``actor:`` block describe the fused network: a stock
    MLPModel with these hidden widths and no separate normalizer/estimator."""
    out, in_actor, skip_list = [], False, False
    drop = ("estimator_hidden_dims:", "latent_dim:", "aux_target_dim:", "history_length:",
            "trunk_frames:", "conv_channels:", "conv_kernels:", "conv_strides:",
            "free_latent_dim:")
    for line in text.splitlines():
        top = bool(line) and not line[0].isspace()
        if top:
            in_actor = line.rstrip() == "actor:"
        s = line.strip()
        if in_actor and not top:
            if skip_list:
                if s.startswith("- "):
                    continue
                skip_list = False
            if s.startswith("hidden_dims:"):
                out.append("  hidden_dims: !!python/tuple")
                out += [f"  - {h}" for h in hidden]
                skip_list = True
                continue
            if s.startswith(drop):
                skip_list = True        # drops the key and any list under it
                continue
            if s.startswith("obs_normalization:"):
                line = "  obs_normalization: false"
            elif line.startswith("  class_name:"):
                line = "  class_name: MLPModel"
        out.append(line)
    return "\n".join(out) + "\n"


def _reference_window(frames: list[torch.Tensor], hist: int) -> torch.Tensor:
    """Term-major history built term by term, independently of the wrapper's
    index: each term's last ``hist`` frames oldest first, terms in order.
    ``frames`` is the episode so far (backfilled with its first frame)."""
    padded = [frames[0]] * max(0, hist - len(frames)) + frames[-hist:]
    win = torch.stack(padded)                       # (hist, one_step)
    parts, off = [], 0
    for d in ACTOR_TERM_DIMS:
        parts.append(win[:, off:off + d].reshape(-1))
        off += d
    return torch.cat(parts)


def verify_stateful(ref: nn.Module, policy: nn.Module, sd: dict, deploy: dict,
                    hist: int) -> float:
    """Max |action| difference, stateful module (one frame in) vs the unfused
    checkpoint fed an explicitly built history, over a 3-env rollout with an
    automatic reset (env 1, zero last_action) and an explicit reset()."""
    torch.manual_seed(0)
    one_step = int(sum(ACTOR_TERM_DIMS))
    newest = newest_frame_index(ACTOR_TERM_DIMS, hist, 1)
    if "obs_normalizer._mean" in sd:
        mu = sd["obs_normalizer._mean"].float().reshape(-1)[newest]
        sg = sd["obs_normalizer._std"].float().reshape(-1)[newest]
    else:
        mu, sg = torch.zeros(one_step), torch.ones(one_step)
    bound = _input_bounds(deploy, one_step * hist).float()[newest]
    k = list(ACTOR_TERM_NAMES).index("actions")
    lo = sum(ACTOR_TERM_DIMS[:k])
    hi = lo + ACTOR_TERM_DIMS[k]
    n_env, steps = 3, int(hist * 1.6) + 10
    if CLOCK_PERIOD > 0.0:
        steps = max(steps, int(3 * CLOCK_PERIOD) + 10)
    episodes: list[list[torch.Tensor]] = [[] for _ in range(n_env)]
    k_ep = [0] * n_env
    worst = 0.0
    policy.reset()
    for t in range(steps):
        explicit = t == steps // 2
        if explicit:
            policy.reset()
        frame = mu + sg * torch.randn(n_env, one_step)
        frame = torch.maximum(torch.minimum(frame, bound), -bound)
        for e in range(n_env):
            start = t == 0 or explicit or (e == 1 and t == steps // 3)
            if start:
                episodes[e] = []
                k_ep[e] = 0
                frame[e, lo:hi] = 0.0              # mjlab / evaluator reset
            if CLOCK_PERIOD > 0.0:                 # mjlab's gait_clock at step k
                ph = 2.0 * torch.pi * ((k_ep[e] * POLICY_DT * GAIT_FREQ) % 1.0)
                frame[e, -2] = float(torch.sin(torch.tensor(ph)))
                frame[e, -1] = float(torch.cos(torch.tensor(ph)))
            k_ep[e] += 1
            episodes[e].append(frame[e].clone())
        ref_x = torch.stack([_reference_window(ep, hist) for ep in episodes])
        with torch.inference_mode():
            want = ref(ref_x)
            out = policy(frame[:, :one_step - CLOCK_DIM])
        if out.shape != (n_env, NUM_ACTIONS):
            raise SystemExit(f"[ERROR] stateful output shape {tuple(out.shape)}")
        worst = max(worst, (out.double() - want).abs().max().item())
    return worst


def verify_cmd_rate(limited: nn.Module, net: nn.Module, sd: dict, deploy: dict,
                    hist: int, rate: list[float]) -> float:
    """Max |action| difference, limited final.pt vs an UNLIMITED stateful
    policy fed the reference limiter's output (the training law in
    commands.XTerraVelocityCommand._apply_rate_limit): a 0 -> 9.5 step, a
    reversal, a sideways and a yaw step, an automatic reset (zero last
    action) and an explicit reset()."""
    torch.manual_seed(2)
    one_step = int(sum(ACTOR_TERM_DIMS))
    plain = StatefulHistoryPolicy(net, ACTOR_TERM_DIMS, hist, ACTOR_TERM_NAMES,
                                  clock_period_steps=CLOCK_PERIOD).eval()
    k = list(ACTOR_TERM_NAMES).index("actions")
    a_lo = sum(ACTOR_TERM_DIMS[:k]); a_hi = a_lo + ACTOR_TERM_DIMS[k]
    step = torch.tensor([float(r) * POLICY_DT for r in rate])
    n_env, steps = 3, 400
    state = torch.zeros(n_env, 3)
    worst = 0.0
    limited.reset(); plain.reset()
    for t in range(steps):
        explicit = t == 250
        if explicit:
            limited.reset(); plain.reset()
        frame = 0.3 * torch.randn(n_env, one_step - CLOCK_DIM)
        target = torch.tensor([[9.5 if t < 150 else -1.5, 0.0, 0.0],
                               [0.0, 1.0 if t < 200 else -1.0, 0.0],
                               [2.0, 0.0, 1.0 if t % 120 < 60 else -1.0]])
        frame[:, 0:3] = target
        restart = torch.zeros(n_env, dtype=torch.bool)
        if t == 0 or explicit:
            restart[:] = True
        if t == 100:
            restart[1] = True
            frame[1, a_lo:a_hi] = 0.0
        if t == 0 or explicit:
            frame[:, a_lo:a_hi] = 0.0
        state = torch.where(restart.unsqueeze(1), torch.zeros_like(state), state)
        state = state + torch.maximum(torch.minimum(target - state, step), -step)
        ref_frame = frame.clone()
        ref_frame[:, 0:3] = state
        with torch.inference_mode():
            worst = max(worst, (limited(frame) - plain(ref_frame)).abs().max().item())
    return worst


def _write_stateful_deploy(src: Path, dst: Path, hist: int,
                           cmd_rate: list[float] | None = None) -> None:
    """The run's deploy.yaml, but the policy input is ONE frame and the
    history is declared as internal state of final.pt."""
    deploy = yaml.safe_load(src.read_text()) or {}
    one_step = int(deploy.get("num_one_step_obs", sum(ACTOR_TERM_DIMS)))
    if CLOCK_PERIOD > 0.0:
        # The clock is computed INSIDE final.pt: not a robot input.
        deploy["observations"] = [t for t in deploy.get("observations") or []
                                  if t.get("name") != "gait_clock"]
        one_step -= CLOCK_DIM
    deploy["history_size"] = 1
    deploy["history_length"] = 0
    deploy["num_one_step_obs"] = one_step
    deploy["policy_input_dim"] = one_step
    deploy["policy_output_dim"] = NUM_ACTIONS
    deploy["policy_state"] = {
        "stateful": True,
        "input": f"the CURRENT one-step obs only ({one_step} values, observations order above)",
        "internal_history_size": hist,
        "internal_history_layout": "term_major_oldest_first",
        "internal_history_backfill_first_frame": True,
        "reset": ("call reset() on the TorchScript module at the start of every "
                  "episode. Also automatic: the batch size changes, or a row's "
                  "last_action slice is all zero (both mjlab and the evaluator "
                  "zero the last action on reset)."),
    }
    if cmd_rate:
        deploy["policy_state"]["cmd_rate_limit"] = {
            "rate": [float(r) for r in cmd_rate],
            "units": "v_x m/s^2, v_y m/s^2, w_z rad/s^2",
            "what": ("the velocity command (first 3 obs values) is slewed inside "
                     "final.pt toward the value supplied, at most rate * 0.02 per "
                     "call, from 0 at every reset; the policy was trained on "
                     "exactly this limited command. The robot supplies the raw "
                     "command."),
        }
    if _ARCH_INFO is not None:
        deploy["policy_state"]["network"] = dict(_ARCH_INFO)
    if _GAIT_REF_INFO is not None:
        deploy["policy_state"]["internal_gait_reference"] = dict(
            _GAIT_REF_INFO,
            what=("action = network + fixed optimal-gait feed-forward of (internal gait clock, "
                  "velocity command); computed inside final.pt, no extra robot input"))
    if CLOCK_PERIOD > 0.0:
        deploy["policy_state"]["internal_gait_clock"] = {
            "freq_hz": GAIT_FREQ,
            "period_policy_steps": CLOCK_PERIOD,
            "what": ("(sin, cos)(2 pi k / period), k = policy calls since the "
                     "episode reset; appended inside final.pt as the last 2 "
                     "values of every internal frame. The robot supplies "
                     "nothing extra."),
        }
    dst.write_text(yaml.safe_dump(deploy, sort_keys=False))


def check(path: Path) -> int:
    """Load a final.pt the way we will and report what it is."""
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        print("       Run this script on your checkpoint to convert it.")
        return 1
    ts.eval()
    if hasattr(ts, "reset"):
        try:
            with torch.inference_mode():
                for b in (1, 4):
                    ts.reset()
                    ts(torch.randn(b, 60))
                    out = ts(torch.randn(b, 60))
                    if out.shape != (b, NUM_ACTIONS) or not torch.isfinite(out).all():
                        print(f"[FAIL] batch {b}: output {tuple(out.shape)}")
                        return 1
            ts.reset()
            print(f"[OK] TorchScript loads. STATEFUL: obs (B, 60) -> action "
                  f"(B, {NUM_ACTIONS}), history kept inside, reset() exported")
            return 0
        except Exception:  # noqa: BLE001
            pass
    for dim in (1200, 360, 270, 60):
        try:
            with torch.inference_mode():
                out = ts(torch.zeros(1, dim))
        except Exception:
            continue
        print(f"[OK] TorchScript loads. obs {dim} -> action {tuple(out.shape)}")
        if out.shape[-1] != 16:
            print(f"[FAIL] action width {out.shape[-1]}, expected 16")
            return 1
        return 0
    print("[FAIL] loaded, but no common observation width was accepted. "
          "Check the input width against your deploy.yaml.")
    return 1


class _TupleLoader(yaml.SafeLoader):
    """SafeLoader that also reads the ``!!python/tuple`` tags mjlab writes."""


_TupleLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def _verify_raw_weights(weights: Path, agent_path: Path, ref: nn.Module,
                        sd: dict, hist: int) -> None:
    """Rebuild the actor from agent.yaml + repo code the way the organisers do,
    load final_weights.pt strictly, and check it is the exported policy."""
    import inspect
    from tensordict import TensorDict
    from xterra_loco.mjlab.rl.models import HistoryEstimatorModel

    actor_cfg = dict(yaml.load(agent_path.read_text(), Loader=_TupleLoader)["actor"])
    if not str(actor_cfg.get("class_name", "")).endswith("HistoryEstimatorModel"):
        print(f"[WARN] agent.yaml actor is {actor_cfg.get('class_name')}; "
              "skipping the final_weights.pt reload check")
        return
    accepted = set(inspect.signature(HistoryEstimatorModel.__init__).parameters)
    kwargs = {k: (tuple(v) if isinstance(v, list) else v)
              for k, v in actor_cfg.items() if k in accepted}
    for k in ("obs", "obs_groups", "obs_set", "output_dim"):
        kwargs.pop(k, None)
    one_step = int(sum(ACTOR_TERM_DIMS))
    obs = TensorDict({"actor": torch.zeros(1, one_step * hist)}, batch_size=[1])
    model = HistoryEstimatorModel(obs, {"actor": ["actor"]}, "actor", NUM_ACTIONS, **kwargs)
    raw = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(raw["actor_state_dict"], strict=True)
    model.eval()
    torch.manual_seed(1)
    mu = sd["obs_normalizer._mean"].float().reshape(1, -1) if "obs_normalizer._mean" in sd else 0.0
    sg = sd["obs_normalizer._std"].float().reshape(1, -1) if "obs_normalizer._std" in sd else 1.0
    x = mu + sg * torch.randn(512, one_step * hist)
    with torch.inference_mode():
        err = (model.mean_from_tensor(x).double() - ref(x)).abs().max().item()
    if err > 1e-4:
        raise SystemExit(f"[ERROR] final_weights.pt rebuilt from agent.yaml differs "
                         f"from the exported policy by {err:.3e}")
    print(f"[INFO] final_weights.pt loads strictly into HistoryEstimatorModel built "
          f"from agent.yaml ({one_step * hist}-d history) and matches to {err:.1e}")


def _export_stateful(a, ckpt: dict, sd: dict, net: nn.Module, ref: nn.Module,
                     deploy: dict, dims: list[int], run_dir: Path) -> int:
    """Wrap the fused MLP so final.pt takes ONE frame and keeps the history."""
    one_step = int(sum(ACTOR_TERM_DIMS))
    obs_dim = dims[0]
    if obs_dim % one_step:
        raise SystemExit(f"[ERROR] obs dim {obs_dim} is not a multiple of the "
                         f"{one_step}-d one-step obs; use --flat")
    hist = obs_dim // one_step
    if deploy.get("history_size") and int(deploy["history_size"]) != hist:
        raise SystemExit(f"[ERROR] deploy.yaml history_size {deploy['history_size']} "
                         f"!= {hist} frames in the network")
    policy = StatefulHistoryPolicy(net, ACTOR_TERM_DIMS, hist, ACTOR_TERM_NAMES,
                                   clock_period_steps=CLOCK_PERIOD).eval()
    err = verify_stateful(ref, policy, sd, deploy, hist)
    if err > 2e-3:
        raise SystemExit(f"[ERROR] stateful policy differs from the checkpoint by {err:.3e}")
    print(f"[INFO] stateful policy (1 frame in, {hist} kept inside) matches the "
          f"checkpoint to {err:.1e}")
    ts = torch.jit.script(policy)
    err = verify_stateful(ref, ts, sd, deploy, hist)
    if err > 2e-3:
        raise SystemExit(f"[ERROR] scripted stateful policy differs by {err:.3e}")
    print(f"[INFO] scripted stateful policy matches the checkpoint to {err:.1e}")
    ts.reset()
    if a.cmd_rate:
        limited = StatefulHistoryPolicy(net, ACTOR_TERM_DIMS, hist, ACTOR_TERM_NAMES,
                                        clock_period_steps=CLOCK_PERIOD,
                                        cmd_rate=a.cmd_rate, step_dt=POLICY_DT).eval()
        ts = torch.jit.script(limited)
        err = verify_cmd_rate(ts, net, sd, deploy, hist, a.cmd_rate)
        if err > 1e-5:
            raise SystemExit(f"[ERROR] command-rate limiter differs from its reference by {err:.3e}")
        print(f"[INFO] command-rate limiter {a.cmd_rate} inside final.pt matches the "
              f"training law to {err:.1e}")
        ts.reset()

    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out}  (input (B, {one_step - CLOCK_DIM}) -> (B, {NUM_ACTIONS}); "
          f"{hist}x{one_step} history internal"
          + (f", gait clock {GAIT_FREQ} Hz internal)" if CLOCK_DIM else ")"))

    # final_weights.pt: the RAW checkpoint of this run, weights only (README:
    # "the raw checkpoint, weights only"). The organisers rebuild the network
    # from the repo code + agent.yaml (HistoryEstimatorModel) and load it.
    weights = out_dir / "final_weights.pt"
    raw = {k: v for k, v in ckpt.items() if k != "optimizer_state_dict"}
    torch.save(raw, weights)
    print(f"[INFO] wrote {weights} (raw training checkpoint, optimizer dropped; "
          f"keys: {', '.join(raw)})")

    src = next((c for c in (run_dir / "params" / "deploy.yaml", run_dir / "deploy.yaml")
                if c.exists()), None)
    if src is None:
        print("[WARN] no deploy.yaml next to the checkpoint -- the evaluator needs it")
    else:
        _write_stateful_deploy(src, out_dir / "deploy.yaml", hist, a.cmd_rate)
        print(f"[INFO] wrote deploy.yaml (history_size 1, policy_input_dim {one_step - CLOCK_DIM}, "
              "policy_state block)")
    agent = next((c for c in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml")
                  if c.exists()), None)
    if agent is not None and agent.resolve() != (out_dir / "agent.yaml").resolve():
        shutil.copy2(agent, out_dir / "agent.yaml")
        print("[INFO] copied agent.yaml (unchanged: describes the real network)")
    if agent is not None:
        _verify_raw_weights(weights, agent, ref, sd, hist)
    print("\nVerify with:\n"
          f"  python scripts/export_final_fused.py --check {a.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path,
                    help="a model_<N>.pt from your run, or --check a final.pt")
    ap.add_argument("--check", action="store_true",
                    help="verify an existing final.pt instead of converting")
    ap.add_argument("--out", type=Path, default=Path("submission/final.pt"))
    ap.add_argument("--cmd-rate", type=float, nargs=3, default=None,
                    metavar=("VX", "VY", "WZ"),
                    help="cl 65: slew-limit the velocity command inside final.pt "
                         "(m/s^2, m/s^2, rad/s^2), as the param7 stage trains it")
    ap.add_argument("--flat", action="store_true",
                    help="old behaviour: stateless policy that takes the full "
                         "history (e.g. 1200 values) as input")
    a = ap.parse_args()

    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and "actor_state_dict" in ckpt):
        raise SystemExit(
            f"[ERROR] {a.checkpoint} has no 'actor_state_dict'. If it is "
            "already TorchScript, just copy it to submission/final.pt and run "
            "--check. If it is a custom architecture, script your own actor "
            "(see the docstring in this file)."
        )

    run_dir = a.checkpoint.parent
    activation = _activation(run_dir)
    sd = ckpt["actor_state_dict"]
    deploy = _load_deploy(run_dir)
    # cl 67: an LSTM encoder, or (cl 67d) a command-gated actor of either
    # encoder, cannot be folded into one MLP: export the real network.
    if any(k.startswith("history_lstm.") for k in sd) or "gate_mask" in sd:
        if a.flat:
            raise SystemExit("[ERROR] --flat needs a fusable actor (no LSTM, no command gate)")
        return _export_lstm(a, ckpt, sd, run_dir, deploy)
    fused_sd, dims, was_fused = fuse_actor(sd, activation, deploy)
    print(f"[INFO] exported actor: {' -> '.join(map(str, dims))}  {activation}")

    net, _ = build_stock_actor({"actor_state_dict": fused_sd}, activation)

    # The fused net must be the checkpoint's own policy. Compare on inputs
    # spread over the observation statistics and clipped the way deploy.yaml
    # clips them (the range the fusion is exact on), float64 for the reference.
    ref = _reference_actor(sd, activation)
    gref = _gait_reference(sd, run_dir, dims[0] // int(sum(ACTOR_TERM_DIMS)))
    if gref is not None:          # cl 66: action = network + optimal-gait feed-forward
        net = AddGaitReference(net, gref).eval()
        ref = AddGaitReference(ref, gref).eval()
    torch.manual_seed(0)
    if "obs_normalizer._mean" in sd:
        mu = sd["obs_normalizer._mean"].float().reshape(1, -1)
        sg = sd["obs_normalizer._std"].float().reshape(1, -1)
    else:
        mu, sg = torch.zeros(1, dims[0]), torch.ones(1, dims[0])
    obs = torch.cat([mu + 3.0 * sg * torch.randn(4096, dims[0]),
                     torch.randn(1024, dims[0]), torch.zeros(1, dims[0])])
    bound = _input_bounds(deploy, dims[0]).float()
    obs = torch.maximum(torch.minimum(obs, bound), -bound)
    with torch.inference_mode():
        err = (net(obs).double() - ref(obs)).abs().max().item()
    if err > 2e-3:
        raise SystemExit(f"[ERROR] fused actor differs from the checkpoint by "
                         f"{err:.3e}; aborting")
    print(f"[INFO] fused actor matches the checkpoint's policy to {err:.1e} "
          f"(max |action| difference over {obs.shape[0]} inputs)")

    ts = torch.jit.script(net)
    with torch.inference_mode():
        err = (ts(obs) - net(obs)).abs().max().item()
    if err > 1e-6:
        raise SystemExit(f"[ERROR] scripted output differs by {err:.3e}; aborting")
    print(f"[INFO] scripted output matches eager to {err:.1e}")

    if not a.flat and dims[0] > sum(ACTOR_TERM_DIMS):   # has a history to hide
        return _export_stateful(a, ckpt, sd, net, ref, deploy, dims, run_dir)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out}")

    # final_weights.pt: the same fused actor as a stock checkpoint, so anything
    # that rebuilds the policy from ``mlp.N.*`` gets obs_dim -> 16 as well.
    weights = a.out.parent / "final_weights.pt"
    out_ckpt = {k: v for k, v in ckpt.items() if k != "optimizer_state_dict"}
    out_ckpt["actor_state_dict"] = fused_sd
    if was_fused:
        keep = a.out.parent / "him_checkpoint.pt"
        if a.checkpoint.resolve() != keep.resolve():
            shutil.copy2(a.checkpoint, keep)
        print(f"[INFO] kept the unfused training checkpoint as {keep} "
              "(use this one for --warm_start / --resume)")
    torch.save(out_ckpt, weights)
    print(f"[INFO] wrote {weights}")

    for name in ("deploy.yaml", "agent.yaml"):
        for cand in (run_dir / "params" / name, run_dir / name):
            if cand.exists():
                dst = a.out.parent / name
                if cand.resolve() != dst.resolve():
                    shutil.copy2(cand, dst)
                print(f"[INFO] copied {name}")
                break
        else:
            print(f"[WARN] no {name} found next to the checkpoint -- "
                  "we need it to replay your policy")
    agent = a.out.parent / "agent.yaml"
    if was_fused and agent.exists():
        agent.write_text(_rewrite_agent_yaml(agent.read_text(), dims[1:-1]))
        print(f"[INFO] agent.yaml actor block now describes the fused MLP "
              f"(hidden {dims[1:-1]})")
    print("\nCommit submission/ and push. Verify with:\n"
          f"  python scripts/export_final.py --check {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
