#!/usr/bin/env python3
"""Per-layer weight map of a checkpoint, for pruning analysis.

    python scripts/inspect_weights.py submission/final_weights.pt
    python scripts/inspect_weights.py submission/final_weights.pt --out weight_report --plots

For every Linear layer (mlp.N.weight / bias) of the actor and critic it reports:
  * shape, parameter count, exact-zero fraction (structural sparsity)
  * mean / std / |w| mean / min / max, Frobenius norm, spectral norm
  * fraction of weights below magnitude thresholds (unstructured pruning view)
  * row (output-neuron) and column (input) L2 norms: near-dead neurons and
    unused inputs (structured pruning view)
  * effective rank: #singular values for 90/99% of energy (low-rank view)

The fused actor (scripts/export_final_fused.py) has extra structure in its first
four layers: the history Conv1d stack written out as dense banded matrices, the
estimator, and an identity "carry" of the newest frame (180 values). The carry
rows/blocks are reported separately with --blocks (on by default for the fused
layout) because they are NOT prunable: zeroing them breaks the policy.

Outputs (with --out DIR): summary.csv, per-layer row/col norms in norms.npz,
and with --plots a histogram + |W| heatmap + singular-value plot per layer.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

THRESH = (1e-4, 1e-3, 1e-2, 5e-2)


def linear_layers(sd: dict, prefix: str = "mlp.") -> list[tuple[str, torch.Tensor, torch.Tensor | None]]:
    """Linear/Conv layers under ``prefix`` in index order; conv (out, in, k) -> (out, in*k)."""
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd
                  if k.startswith(prefix) and k.endswith(".weight") and sd[k].ndim >= 2})
    return [(f"{prefix}{i}", sd[f"{prefix}{i}.weight"].double().flatten(1), sd.get(f"{prefix}{i}.bias"))
            for i in idx]


# Unfused HistoryEstimatorModel (him_checkpoint.pt / model_*.pt): inference order.
HIM_MODULES = ("history_conv.convs.", "estimator.", "mlp.", "aux_decoder.")


def fused_blocks(dims: list[int], n_new: int = 180) -> dict[int, list[tuple[str, slice, slice]]]:
    """(name, rows, cols) sub-blocks of the fused actor's first 4 layers.

    Layout from export_final_fused.fuse_actor with the history conv stack:
      L0  obs           -> [conv0 | carry]
      L1  [conv0|carry] -> [conv1 | carry]      block_diag(conv1, I)
      L2  [conv1|carry] -> [est0  | carry]      block_diag(est0, I)
      L3  [est0 |carry] -> [est2  | carry]      block_diag(est2, I)
      L4  [est2 |carry] -> trunk1               [t1_est @ est4 | t1_new]
    """
    out: dict[int, list] = {}
    for li in range(4):
        r_main = dims[li + 1] - n_new
        rows_m, rows_c = slice(0, r_main), slice(r_main, dims[li + 1])
        if li == 0:
            out[li] = [("main", rows_m, slice(None)), ("carry", rows_c, slice(None))]
        else:
            c_main = dims[li] - n_new
            out[li] = [("main", rows_m, slice(0, c_main)),
                       ("carry(I)", rows_c, slice(c_main, None)),
                       ("off-diag", rows_m, slice(c_main, None))]
    c_main = dims[4] - n_new
    out[4] = [("from-estimator", slice(None), slice(0, c_main)),
              ("from-newest-frame", slice(None), slice(c_main, None))]
    return out


def stats(w: np.ndarray) -> dict:
    a = np.abs(w)
    d = {
        "params": w.size,
        "zero_frac": float((w == 0).mean()),
        "mean": float(w.mean()), "std": float(w.std()),
        "abs_mean": float(a.mean()), "min": float(w.min()), "max": float(w.max()),
        "fro": float(np.linalg.norm(w)),
    }
    for t in THRESH:
        d[f"lt_{t:g}"] = float((a < t).mean())
    if w.ndim == 2 and min(w.shape) > 0:
        s = np.linalg.svd(w, compute_uv=False)
        d["spec"] = float(s[0])
        if s[0] == 0:
            d["rank90"] = d["rank99"] = 0
        else:
            e = np.cumsum(s ** 2) / (s ** 2).sum()
            d["rank90"] = int(np.searchsorted(e, 0.90) + 1)
            d["rank99"] = int(np.searchsorted(e, 0.99) + 1)
        d["full_rank"] = min(w.shape)
        row = np.linalg.norm(w, axis=1)
        col = np.linalg.norm(w, axis=0)
        d["dead_rows"] = int((row < 1e-3 * max(np.median(row), 1e-30)).sum())
        d["dead_cols"] = int((col < 1e-3 * max(np.median(col), 1e-30)).sum())
        d["weak_rows_10pct"] = int((row < 0.1 * np.median(row)).sum())
        d["weak_cols_10pct"] = int((col < 0.1 * np.median(col)).sum())
    return d


def fmt_row(name: str, shape, d: dict) -> str:
    r = f"{d.get('rank90', '-')}/{d.get('rank99', '-')}/{d.get('full_rank', '-')}"
    return (f"{name:34s} {str(shape):12s} {d['params']:>8d} {100*d['zero_frac']:6.1f}% "
            f"{d['abs_mean']:8.4f} {d['std']:8.4f} {d['min']:8.3f} {d['max']:8.3f} "
            f"{d.get('spec', float('nan')):8.3f} {r:>13s} "
            f"{100*d['lt_0.001']:6.1f}% {100*d['lt_0.01']:6.1f}% "
            f"{d.get('weak_rows_10pct', 0):>4d} {d.get('weak_cols_10pct', 0):>4d}")


HEADER = (f"{'layer':34s} {'shape':12s} {'params':>8s} {'zero':>7s} {'|w|mean':>8s} {'std':>8s} "
          f"{'min':>8s} {'max':>8s} {'spec':>8s} {'rank90/99/max':>13s} "
          f"{'<1e-3':>7s} {'<1e-2':>7s} {'wRow':>4s} {'wCol':>4s}")


def plot_layer(path: Path, name: str, w: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    nz = w[w != 0].ravel()
    ax[0].hist(nz, bins=200, color="#3b6ea5")
    ax[0].set_yscale("log")
    ax[0].set_title(f"{name}: non-zero weights ({100*(w==0).mean():.1f}% exact zeros)")
    im = ax[1].imshow(np.log10(np.abs(w) + 1e-6), aspect="auto", cmap="magma",
                      interpolation="nearest", vmin=-6)
    ax[1].set_title("log10|W|  (rows = outputs, cols = inputs)")
    fig.colorbar(im, ax=ax[1])
    s = np.linalg.svd(w, compute_uv=False)
    ax[2].semilogy(s, color="#a5533b")
    ax[2].set_title("singular values")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


TERMS = (("command", 3), ("ang_vel", 3), ("gravity", 3), ("joint_pos", 16),
         ("joint_vel", 16), ("actions", 16), ("pose_cmd", 3))
JOINTS = [f"{leg}_{j}" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
AXES = ("x", "y", "z")


CONST_STD = 0.01   # obs noise on a zeroed input (U(-0.01, 0.01): std 0.0058) stays under this


def feature_names() -> list[str]:
    names = []
    for t, d in TERMS:
        names += [f"{t}.{JOINTS[i] if d == 16 else AXES[i]}" for i in range(d)]
    return names


def _bar(v: float, vmax: float, width: int = 24) -> str:
    return "#" * int(round(width * v / vmax)) if vmax > 0 else ""


def him_report(sd: dict, out: Path | None) -> None:
    """Which inputs, filters and estimates the unfused HIM actor actually uses.

    Inputs are normalized before the conv / trunk, so column norms are on a
    common scale. Estimator outputs are NOT normalized: a trunk column norm for
    v/z/e says how strongly the trunk weights it, not its full contribution.
    """
    names = feature_names()
    one, hist = len(names), int(sd["obs_normalizer._std"].numel()) // len(names)
    std = sd["obs_normalizer._std"].double().reshape(-1).numpy()
    # term-major (term, frame, dim) -> per-feature std averaged over frames
    mean = sd["obs_normalizer._mean"].double().reshape(-1).numpy()
    feat_std, feat_mean, off = [], [], 0
    for _, d in TERMS:
        feat_std += list(std[off:off + hist * d].reshape(hist, d).mean(0))
        feat_mean += list(mean[off:off + hist * d].reshape(hist, d).mean(0))
        off += hist * d
    feat_std, feat_mean = np.array(feat_std), np.array(feat_mean)

    def table(title, labels, vals, extra=None, top=None):
        order = np.argsort(vals)
        vmax = vals.max()
        print(f"\n--- {title}")
        for i in (order if top is None else order[:top]):
            e = f"  {extra[i]}" if extra is not None else ""
            print(f"  {labels[i]:24s} {vals[i]:8.4f}  {_bar(vals[i], vmax)}{e}")

    def by_term(title, col_norm_per_feat):
        print(f"\n--- {title}  (RMS of per-feature norms)")
        i, vmax = 0, None
        rows = []
        for t, d in TERMS:
            rows.append((t, float(np.sqrt((col_norm_per_feat[i:i + d] ** 2).mean()))))
            i += d
        vmax = max(r[1] for r in rows)
        for t, v in rows:
            print(f"  {t:12s} {v:8.4f}  {_bar(v, vmax)}")

    print("\n" + "=" * 30 + " HIM input / channel usage " + "=" * 30)

    const = np.where(feat_std < CONST_STD)[0]
    print(f"\n--- normalizer: {len(const)} of {one} one-step features have std < {CONST_STD:g}"
          " (constant, or only obs noise around a constant):")
    print("  " + (", ".join(f"{names[i]} (mean {feat_mean[i]:+.1e}, std {feat_std[i]:.1e})" for i in const) or "none"))
    print("  These carry no information. At a constant value the weights reading them only shift"
          "\n  the bias, so they can be removed exactly (fold w * normalized const into the bias;"
          "\n  for a literal-zero deploy input with ~0 mean that term is ~0).")

    c0 = sd.get("history_conv.convs.0.weight")
    if c0 is not None:
        c0 = c0.double().numpy()                                # (out, in=60, k)
        in_norm = np.linalg.norm(c0, axis=(0, 2))
        flag = ["<- no-info input" if feat_std[i] < CONST_STD else "" for i in range(one)]
        table(f"conv0 input-feature norms (L2 over {c0.shape[0]} filters x {c0.shape[2]} taps), weakest first",
              names, in_norm, flag)
        by_term("conv0 usage per obs term", in_norm)
        tap = np.linalg.norm(c0, axis=(0, 1))
        print(f"\n--- conv0 per time-tap norm (oldest -> newest within the kernel): "
              + "  ".join(f"{v:.3f}" for v in tap))
        convs = linear_layers(sd, "history_conv.convs.")
        for name, w, _ in convs:
            fn = np.linalg.norm(w.numpy(), axis=1)
            print(f"\n--- {name} filter (output-channel) norms: min {fn.min():.3f}  median "
                  f"{np.median(fn):.3f}  max {fn.max():.3f}  weak(<25% median) {int((fn < .25*np.median(fn)).sum())}")
        # estimator.0 reads conv1 output flattened channel-major (C, positions)
        c_last = int(convs[-1][1].shape[0])
        e0 = sd["estimator.0.weight"].double().numpy()
        pos = e0.shape[1] // c_last
        e0 = e0.reshape(e0.shape[0], c_last, pos)
        ch_use = np.linalg.norm(e0, axis=(0, 2))
        f_last = np.linalg.norm(convs[-1][1].numpy(), axis=1)
        score = ch_use * f_last
        print(f"\n--- last conv channel usage (filter norm x estimator.0 read norm), "
              f"weakest 10 of {c_last}:")
        for i in np.argsort(score)[:10]:
            print(f"  ch{i:<3d} filter {f_last[i]:.3f}  read {ch_use[i]:.3f}  score {score[i]:.3f}")
        print(f"  median score {np.median(score):.3f}")
        print("  estimator.0 read norm per conv time position (oldest -> newest): "
              + "  ".join(f"{v:.3f}" for v in np.linalg.norm(e0, axis=(0, 1))))

    # estimator outputs v / z / e and how the trunk weights them
    est_out = sd[linear_layers(sd, "estimator.")[-1][0] + ".weight"].double().numpy()
    t0 = sd["mlp.0.weight"].double().numpy()
    n_est = est_out.shape[0]
    n_new = t0.shape[1] - n_est
    frames = n_new // one
    col = np.linalg.norm(t0, axis=0)
    lat = (n_est - 3) // 2
    est_names = ([f"v.{a}" for a in AXES] + [f"z{i}" for i in range(lat)]
                 + [f"e{i}" for i in range(n_est - 3 - lat)])
    print(f"\n--- trunk mlp.0 inputs: {n_new} newest-frame values ({frames} frames) + {n_est} estimates")
    print(f"  mean column norm  newest frames {col[:n_new].mean():.4f}   v {col[n_new:n_new+3].mean():.4f}"
          f"   z {col[n_new+3:n_new+3+lat].mean():.4f}   e {col[n_new+3+lat:].mean():.4f}")
    table("trunk mlp.0 column norm per estimator output, weakest first",
          est_names, col[n_new:],
          [f"est row norm {r:.3f}" for r in np.linalg.norm(est_out, axis=1)])
    # newest frames: layout term by term, each term `frames` x d (oldest first)
    per_frame = np.zeros((frames, one))
    i, f0 = 0, 0
    for _, d in TERMS:
        blk = col[i:i + frames * d].reshape(frames, d)
        per_frame[:, f0:f0 + d] = blk
        i += frames * d
        f0 += d
    print("\n--- trunk mlp.0 newest-frame usage per term (RMS column norm) per frame, oldest -> newest")
    j = 0
    for t, d in TERMS:
        v = np.sqrt((per_frame[:, j:j + d] ** 2).mean(1))
        print(f"  {t:12s} " + "  ".join(f"{x:.4f}" for x in v))
        j += d
    feat = np.linalg.norm(per_frame, axis=0)
    flag = ["<- no-info input" if feat_std[i] < CONST_STD else "" for i in range(one)]
    table("trunk mlp.0 per-feature norm (all frames), weakest 15", names, feat, flag, top=15)

    if "aux_decoder.0.weight" in sd:
        n = sum(v.numel() for k, v in sd.items() if k.startswith("aux_decoder."))
        print(f"\n--- aux_decoder ({n:,} params) is training-only: not in final.pt, nothing to prune at deploy.")

    if out:
        np.savez(out / "him_usage.npz", feature_names=np.array(names), feat_std=feat_std,
                 trunk_col_norm=col, **({"conv0_in_norm": in_norm} if c0 is not None else {}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--out", type=Path, help="write summary.csv / norms.npz (and plots) here")
    ap.add_argument("--plots", action="store_true", help="save per-layer PNGs (needs --out)")
    ap.add_argument("--no-blocks", action="store_true", help="skip fused sub-block breakdown")
    ap.add_argument("--n-new", type=int, default=180, help="newest-frame carry width in the fused actor")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    nets = {k: ck[k] for k in ("actor_state_dict", "critic_state_dict") if k in ck} or {"state_dict": ck}

    rows_csv, norms = [], {}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    for net, sd in nets.items():
        him = "estimator.0.weight" in sd
        layers = ([l for p in HIM_MODULES for l in linear_layers(sd, p)] if him
                  else linear_layers(sd))
        if not layers:
            continue
        dims = [int(layers[0][1].shape[1])] + [int(w.shape[0]) for _, w, _ in layers]
        total = sum(w.numel() + (b.numel() if b is not None else 0) for _, w, b in layers)
        if him:
            print(f"\n===== {net} (unfused HistoryEstimatorModel, {total:,} params)")
            for p in HIM_MODULES:
                ls = linear_layers(sd, p)
                if ls:
                    print(f"  {p[:-1]:20s} " + " -> ".join(
                        str(v) for v in [tuple(sd[ls[0][0] + '.weight'].shape[1:])] + [int(w.shape[0]) for _, w, _ in ls]))
        else:
            print(f"\n===== {net}: {' -> '.join(map(str, dims))}   ({total:,} params)")
        if "distribution.std_param" in sd:
            print(f"  action std: {np.round(sd['distribution.std_param'].numpy(), 3).tolist()}")
        print(HEADER)

        fused = (net == "actor_state_dict" and not him and not args.no_blocks and len(dims) > 5
                 and all(dims[i] > args.n_new for i in range(1, 5)))
        blocks = fused_blocks(dims, args.n_new) if fused else {}

        for li, (name, w_t, b_t) in enumerate(layers):
            w = w_t.numpy()
            d = stats(w)
            print(fmt_row(f"{name}  [L{li}]", tuple(w.shape), d))
            rows_csv.append({"net": net, "layer": name, "block": "all", "shape": "x".join(map(str, w.shape)), **d})
            if b_t is not None:
                b = b_t.double().numpy()
                print(f"{'':36s}bias |b|mean {np.abs(b).mean():.4f}  min {b.min():.3f}  max {b.max():.3f}")
            norms[f"{net}/{name}/row"] = np.linalg.norm(w, axis=1)
            norms[f"{net}/{name}/col"] = np.linalg.norm(w, axis=0)
            for bname, rs, cs in blocks.get(li, []):
                sub = w[rs, cs]
                if sub.size == 0:
                    continue
                sd_ = stats(sub)
                print(fmt_row(f"   └ {bname}", tuple(sub.shape), sd_))
                rows_csv.append({"net": net, "layer": name, "block": bname,
                                 "shape": "x".join(map(str, sub.shape)), **sd_})
            if args.out and args.plots and w.ndim == 2:
                plot_layer(args.out / f"{net.split('_')[0]}_{name.replace('.', '_')}.png", name, w)

        if him:
            him_report(sd, args.out)

    if fused_any := any(r["block"] != "all" for r in rows_csv):
        print("\nNotes for the fused actor:"
              "\n  * L0/L1 'main' are Conv1d layers unrolled to dense: their exact zeros are"
              "\n    structural (outside the kernel band) -- already free, not prunable gains."
              "\n  * 'carry(I)' blocks are the identity that ferries the newest frame through"
              "\n    the estimator; L0 'carry' is its normalizer-scaled selector. Do NOT prune."
              "\n  * Prune the unfused checkpoint (him_checkpoint.pt) and re-fuse, rather than"
              "\n    pruning these fused matrices directly.")
    _ = fused_any

    print("\nColumns: zero = exact zeros; spec = largest singular value; rank90/99 = #SVs for"
          "\n90/99% of energy; <1e-3/<1e-2 = fraction of |w| under threshold;"
          "\nwRow/wCol = output rows / input cols with L2 norm < 10% of the layer median.")

    if args.out:
        keys = list(dict.fromkeys(k for r in rows_csv for k in r))
        with open(args.out / "summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows_csv)
        np.savez(args.out / "norms.npz", **norms)
        print(f"\nwrote {args.out}/summary.csv, norms.npz" + (" and plots" if args.plots else ""))


if __name__ == "__main__":
    main()
