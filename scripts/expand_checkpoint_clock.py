#!/usr/bin/env python3
"""Expand a 60-d-frame checkpoint to the gait-clock layout (changelog 26).

    python scripts/expand_checkpoint_clock.py boba/model_9999.pt boba/model_9999_clock.pt
    XTERRA_GAIT_CLOCK=1 scripts/train_hs_dhav1w.sh --warm_start boba/model_9999_clock.pt

The clock run adds a 2-d ``gait_clock`` term LAST in every actor frame (62-d,
1240-d history) and last in the critic obs. Every new input gets a ZERO
weight, so the expanded policy and value function compute exactly what the
donor did; PPO then learns to use the clock. Changed tensors:

    actor  obs_normalizer (1, 1200) -> (1, 1240)   new dims: mean 0, var 1
           history_conv.convs.0.weight (64, 60, 4) -> (64, 62, 4)
           mlp.0.weight (512, 215) -> (512, 221)   6 zero columns at 180
           newest_idx, history_conv.frame_idx      rebuilt for 62-d frames
    critic obs_normalizer (1, N) -> (1, N + 2), mlp.0.weight (512, N) -> (512, N + 2)

The script checks the equivalence on random inputs before writing.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tensordict import TensorDict  # noqa: E402

from xterra_loco.mjlab.rl.models import (  # noqa: E402
    HistoryEstimatorModel,
    frame_major_index,
    newest_frame_index,
)

BASE_DIMS = (3, 3, 3, 16, 16, 16, 3)
CLOCK_DIMS = BASE_DIMS + (2,)
CLOCK = 2


class _TupleLoader(yaml.SafeLoader):
    pass


_TupleLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def _pad_normalizer(sd: dict, prefix: str, n_new: int) -> None:
    for key, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
        k = f"{prefix}obs_normalizer.{key}"
        if k in sd:
            t = sd[k]
            sd[k] = torch.cat([t, torch.full((*t.shape[:-1], n_new), fill, dtype=t.dtype)], dim=-1)


def _insert_cols(w: torch.Tensor, at: int, n: int) -> torch.Tensor:
    z = torch.zeros(w.shape[0], n, dtype=w.dtype)
    return torch.cat([w[:, :at], z, w[:, at:]], dim=1)


def _actor_kwargs(agent_yaml: Path) -> dict:
    cfg = dict(yaml.load(agent_yaml.read_text(), Loader=_TupleLoader)["actor"])
    accepted = set(inspect.signature(HistoryEstimatorModel.__init__).parameters)
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items() if k in accepted}
    for k in ("obs", "obs_groups", "obs_set", "output_dim", "term_dims"):
        kw.pop(k, None)
    return kw


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    a = dict(ck["actor_state_dict"])
    c = dict(ck["critic_state_dict"])

    hist = a["history_conv.frame_idx"].numel() // sum(BASE_DIMS)
    if a["history_conv.convs.0.weight"].shape[1] != sum(BASE_DIMS):
        raise SystemExit("[ERROR] donor is not a 60-d-frame checkpoint (already expanded?)")
    trunk_frames = a["newest_idx"].numel() // sum(BASE_DIMS)

    # ---- actor ----
    _pad_normalizer(a, "", CLOCK * hist)
    w = a["history_conv.convs.0.weight"]
    a["history_conv.convs.0.weight"] = torch.cat(
        [w, torch.zeros(w.shape[0], CLOCK, w.shape[2], dtype=w.dtype)], dim=1)
    a["mlp.0.weight"] = _insert_cols(a["mlp.0.weight"], sum(BASE_DIMS) * trunk_frames,
                                     CLOCK * trunk_frames)
    a["newest_idx"] = newest_frame_index(CLOCK_DIMS, hist, trunk_frames)
    a["history_conv.frame_idx"] = frame_major_index(CLOCK_DIMS, hist)

    # ---- critic (gait_clock appended last) ----
    _pad_normalizer(c, "", CLOCK)
    c["mlp.0.weight"] = _insert_cols(c["mlp.0.weight"], c["mlp.0.weight"].shape[1], CLOCK)

    # ---- equivalence check (actor) ----
    agent = next((p for p in (src.parent / "agent.yaml", src.parent / "params" / "agent.yaml")
                  if p.exists()), None)
    if agent is not None:
        import copy
        old = HistoryEstimatorModel(
            TensorDict({"actor": torch.zeros(1, sum(BASE_DIMS) * hist)}, batch_size=[1]),
            {"actor": ["actor"]}, "actor", 16, term_dims=BASE_DIMS,
            **copy.deepcopy(_actor_kwargs(agent)))
        new = HistoryEstimatorModel(
            TensorDict({"actor": torch.zeros(1, sum(CLOCK_DIMS) * hist)}, batch_size=[1]),
            {"actor": ["actor"]}, "actor", 16, term_dims=CLOCK_DIMS,
            **copy.deepcopy(_actor_kwargs(agent)))
        old.load_state_dict(ck["actor_state_dict"], strict=True)
        new.load_state_dict(a, strict=True)
        old.eval(), new.eval()
        torch.manual_seed(0)
        mu = ck["actor_state_dict"]["obs_normalizer._mean"].reshape(1, -1)
        sg = ck["actor_state_dict"]["obs_normalizer._std"].reshape(1, -1)
        x = mu + sg * torch.randn(256, mu.shape[1])
        clock = torch.randn(256, CLOCK * hist)
        with torch.inference_mode():
            err = (old.mean_from_tensor(x) - new.mean_from_tensor(torch.cat([x, clock], 1))).abs().max().item()
        print(f"[INFO] expanded actor matches the donor to {err:.1e} (clock inputs random)")
        if err > 1e-5:
            raise SystemExit("[ERROR] expansion changed the policy")
    else:
        print("[WARN] no agent.yaml next to the donor: equivalence check skipped")

    out = {k: v for k, v in ck.items() if k != "optimizer_state_dict"}
    out["actor_state_dict"], out["critic_state_dict"] = a, c
    torch.save(out, dst)
    print(f"[INFO] wrote {dst}: actor frame 60 -> 62 ({hist} frames, trunk {trunk_frames}), "
          f"critic {c['mlp.0.weight'].shape[1] - CLOCK} -> {c['mlp.0.weight'].shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
