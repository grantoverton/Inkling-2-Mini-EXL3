"""Engine-free KL harness: reference vs candidate expert matrices.

Staged layout so the pair fits under the memory ceiling: phase A writes the
reference model's per-position float32 logprobs to disk; phase B swaps the
model's expert projections for float SwitchLinear weights (releasing the
packed experts) and scores each row against the memmapped reference.
"""

import copy
import json
from pathlib import Path

import numpy as np


def _log_softmax(x, axis=-1):
    from mlx import nn as mxnn

    return mxnn.log_softmax(x, axis=axis)


def load_reference(model_dir):
    from mlx_lm.utils import load

    return load(model_dir)


def layer_matrices(model_dir, layer, noise_layer=None, noise_std=0.0, seed=0):
    """Canonical float32 {gate,up,down} for one layer; per-layer-seeded noise."""
    from inkling2_exl3 import unpack

    m = unpack.unpack_layer(model_dir, layer)
    if noise_layer is not None and layer == noise_layer:
        rng = np.random.default_rng((seed, layer))
        m = {
            k: (v + v * rng.standard_normal(v.shape, dtype=np.float32) * noise_std).astype(
                np.float32
            )
            for k, v in m.items()
        }
    return m


def matrices_all_layers(model_dir, noise_layer=None, noise_std=0.0, seed=0):
    """Canonical float32 matrices {gate,up,down} [128,out,in] for all 24 layers."""
    return {
        layer: layer_matrices(model_dir, layer, noise_layer, noise_std, seed)
        for layer in range(24)
    }


# EXL3 pack projection name -> canonical unpack key, public [in,out] dims
_PACK_PROJS = {
    "gate_proj": ("gate", 2304, 1152),
    "up_proj": ("up", 2304, 1152),
    "down_proj": ("down", 1152, 2304),
}
_PACK_PREFIX = "model.llm.layers.{L}.mlp.experts.{e}.{p}"


def layer_matrices_from_pack(pack_path, layer, *, fast: bool = True):
    """Decode one layer of an inkling2-mini EXL3 pack to canonical float32.

    Reads the per-expert keys ``model.llm.layers.{L}.mlp.experts.{e}.{proj}``
    and returns ``{gate,up,down}`` each ``[128, out, in]`` float32 - the same
    layout ``unpack.unpack_layer`` produces, so ``swap_layer`` is unchanged.
    """
    from ponyexl3.ref.layer import EXL3Layer
    from ponyexl3.ref.loader import layer_meta_from_config, _load_tensor

    if fast:
        from ponyexl3.convert.hessian import reconstruct_oracle_public_fast
    else:
        from ponyexl3.ref.reconstruct import reconstruct_public_weights

    m = {
        "gate": np.empty((128, 1152, 2304), dtype=np.float32),
        "up": np.empty((128, 1152, 2304), dtype=np.float32),
        "down": np.empty((128, 2304, 1152), dtype=np.float32),
    }
    for proj, (canon, inn, out) in _PACK_PROJS.items():
        for e in range(128):
            key = _PACK_PREFIX.format(L=layer, e=e, p=proj)
            meta = layer_meta_from_config(pack_path, key)
            lay = EXL3Layer(
                key=key,
                in_features=meta["in_features"],
                out_features=meta["out_features"],
                k=meta["k"],
                trellis=_load_tensor(pack_path, f"{key}.trellis").astype(np.uint16),
                suh=_load_tensor(pack_path, f"{key}.suh"),
                svh=_load_tensor(pack_path, f"{key}.svh"),
                mcg=meta["mcg"],
                mul1=meta["mul1"],
            )
            if fast:
                public = np.asarray(reconstruct_oracle_public_fast(lay), dtype=np.float32)
            else:
                public = np.asarray(
                    reconstruct_public_weights(
                        lay.trellis, lay.suh, lay.svh, lay.k,
                        mcg=lay.mcg, mul1=lay.mul1,
                    ),
                    dtype=np.float32,
                )
            m[canon][e] = np.ascontiguousarray(public.T)
    return m


def matrices_from_pack(pack_path, n_layers=24, *, fast: bool = True):
    """Decode an EXL3 pack to canonical {gate,up,down} float32 matrices."""
    return {
        layer: layer_matrices_from_pack(pack_path, layer, fast=fast)
        for layer in range(n_layers)
    }


def _float_experts(mats, dtype):
    """(gate_up, down) SwitchLinear modules built from canonical matrices."""
    import mlx.core as mx
    from mlx_lm.layers.moe import SwitchLinear

    gate, up, down = mats["gate"], mats["up"], mats["down"]
    n_exp, h, d = gate.shape
    gup = np.empty((n_exp, 2 * h, d), dtype=np.float32)
    gup[:, 0::2, :] = gate
    gup[:, 1::2, :] = up
    gate_up = SwitchLinear(d, 2 * h, n_exp, bias=False)
    gate_up.weight = mx.array(gup, dtype=dtype)
    dn = SwitchLinear(down.shape[1], down.shape[0], n_exp, bias=False)
    dn.weight = mx.array(down.astype(np.float32), dtype=dtype)
    return gate_up, dn


def swap_layer(model, layer_idx, mats, dtype):
    """Replace one layer's expert projections in place; packed arrays freed."""
    gate_up, dn = _float_experts(mats, dtype)
    layer = model.model.language_model.layers[layer_idx]
    layer.mlp.experts.gate_up_proj = gate_up
    layer.mlp.experts.down_proj = dn
    return model


def swap_experts(model, mats_by_layer, dtype):
    """Replace every layer's expert projections in place; packed arrays freed."""
    for i in mats_by_layer:
        swap_layer(model, i, mats_by_layer[i], dtype)
    return model


def build_candidate(model, mats_by_layer, dtype):
    """Second model object sharing all non-expert arrays with R."""
    model_c = copy.copy(model)
    model_c.model = copy.copy(model.model)
    model_c.model.language_model = copy.copy(model.model.language_model)
    lm = model_c.model.language_model
    lm.layers = [copy.copy(l) for l in lm.layers]
    for l2, l in zip(lm.layers, model.model.language_model.layers):
        l2.mlp = copy.copy(l.mlp)
        l2.mlp.experts = copy.copy(l.mlp.experts)
    swap_experts(model_c, mats_by_layer, dtype)
    return model_c


def reference_logprobs(model, ids, chunk=256):
    """(T, V) float32 logprobs in memory - the write_logprobs computation, no file."""
    import mlx.core as mx

    cache = model.make_cache()
    logits = model(mx.array(ids)[None], cache=cache)[0].astype(mx.float32)
    T, V = logits.shape
    out = np.empty((T, V), dtype=np.float32)
    for i in range(0, T, chunk):
        out[i : i + chunk] = np.array(_log_softmax(logits[i : i + chunk], axis=-1))
    del logits
    return out


def write_logprobs(model, ids, path, chunk=256):
    """Teacher-forced forward; float32 log_softmax per position -> memmap file."""
    lp = reference_logprobs(model, ids, chunk)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=lp.shape)
    mm[:] = lp
    mm.flush()
    return path


def row_metrics(model_c, ids, lp_r, chunk=256):
    """Candidate forward; per-position KL(R||C), top-1 agreement, NLL under each.

    lp_r: reference logprobs, a (T_file, V) float32 array or memmap - identical
    numerics whether it came from disk (phase A) or was computed in-process.
    """
    import mlx.core as mx

    cache = model_c.make_cache()
    logits = model_c(mx.array(ids)[None], cache=cache)[0].astype(mx.float32)
    T = logits.shape[0] - 1
    tgt = np.asarray(ids[1:], dtype=np.int64)
    kl_sum = 0.0
    agree_sum = 0.0
    nll_r = np.zeros(T, dtype=np.float64)
    nll_c = np.zeros(T, dtype=np.float64)
    for i in range(0, T, chunk):
        j = min(i + chunk, T)
        a = np.asarray(_log_softmax(logits[i:j], axis=-1), dtype=np.float64)
        b = np.asarray(lp_r[i:j], dtype=np.float64)
        pa = np.exp(b)
        kl_sum += float((pa * (b - a)).sum())
        agree_sum += float((b.argmax(-1) == a.argmax(-1)).sum())
        idx = np.arange(i, j)
        nll_r[i:j] = -b[idx - i, tgt[i:j]]
        nll_c[i:j] = -a[idx - i, tgt[i:j]]
    return kl_sum / T, agree_sum / T, nll_r, nll_c


def row_metrics_from_file(model_c, ids, lp_r_path, chunk=256):
    """row_metrics against a phase-A reference-logprob file on disk."""
    lp_r = np.load(lp_r_path, mmap_mode="r")
    return row_metrics(model_c, ids, lp_r, chunk)


# Bootstrap defaults for receipt CIs / paired deltas: percentile bootstrap
# over eval ROWS (rows are the independent unit; positions within a row are
# correlated). 10k resamples, fixed seed -> receipts are reproducible.
BOOT_N = 10000
BOOT_SEED = 0
BOOT_ALPHA = 0.05


def bootstrap_mean_ci(x, weights=None, n_boot=BOOT_N, seed=BOOT_SEED,
                      alpha=BOOT_ALPHA):
    """Percentile-bootstrap CI for a (weighted) mean of per-row values.

    x: 1-D array of per-row values; weights: optional per-row weights (e.g.
    token counts).  Returns ``(point_estimate, [lo, hi])``.
    """
    x = np.asarray(x, dtype=np.float64)
    w = (np.ones(len(x), dtype=np.float64) if weights is None
         else np.asarray(weights, dtype=np.float64))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    wb = w[idx]
    means = (x[idx] * wb).sum(axis=1) / wb.sum(axis=1)
    point = float((x * w).sum() / w.sum())
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, [float(lo), float(hi)]


def paired_delta_ci(a, b, n_boot=BOOT_N, seed=BOOT_SEED, alpha=BOOT_ALPHA):
    """Bootstrap CI for the mean per-row difference ``a - b``.

    ``a`` and ``b`` are equal-length per-row value arrays (e.g. per-row mean
    KL or top-1 agreement) measured on the SAME rows in the SAME order  - 
    receipts from kl_eval on one data manifest qualify.  Returns
    ``{"mean_delta", "ci95", "n_rows"}``; positive ``mean_delta`` means ``a``
    is larger (for KL: worse; for top-1 agreement: better).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"paired delta needs identical row sets: {a.shape} vs {b.shape}")
    d = a - b
    mean, ci = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed, alpha=alpha)
    return {"mean_delta": float(mean), "ci95": ci, "n_rows": int(d.size)}


def _group_ci95(sel, n_boot, rng):
    """Vectorized row-bootstrap 95% CIs for one aggregate() group's stats.

    sel: list of per_row tuples (mean_kl, top1, nll_r, nll_c).  Rows are
    resampled with replacement; every replicate recomputes the group's
    token-weighted KL/top-1 and pooled-NLL PPL exactly as aggregate() does.
    """
    m = len(sel)
    kl_v = np.array([r[0] for r in sel], dtype=np.float64)
    ag_v = np.array([r[1] for r in sel], dtype=np.float64)
    ntok = np.array([len(r[2]) for r in sel], dtype=np.float64)
    nll_r = np.array([float(np.sum(r[2])) for r in sel], dtype=np.float64)
    nll_c = np.array([float(np.sum(r[3])) for r in sel], dtype=np.float64)
    bidx = rng.integers(0, m, size=(n_boot, m))
    wb = ntok[bidx]
    wsum = wb.sum(axis=1)
    kl_b = (kl_v[bidx] * wb).sum(axis=1) / wsum
    ag_b = (ag_v[bidx] * wb).sum(axis=1) / wsum
    pr_b = np.exp(nll_r[bidx].sum(axis=1) / wsum)
    pc_b = np.exp(nll_c[bidx].sum(axis=1) / wsum)
    pct = [100 * BOOT_ALPHA / 2, 100 * (1 - BOOT_ALPHA / 2)]
    return {
        "mean_kl_nats": [float(x) for x in np.percentile(kl_b, pct)],
        "top1_agreement_pct": [float(x) for x in np.percentile(ag_b, pct) * 100],
        "ppl_r": [float(x) for x in np.percentile(pr_b, pct)],
        "ppl_c": [float(x) for x in np.percentile(pc_b, pct)],
    }


def aggregate(per_row, rows_meta, n_boot=BOOT_N, seed=BOOT_SEED):
    """per_row: (mean_kl, top1, nll_r, nll_c); rows_meta: [{domain, sha256?}].

    Each group's stats dict gains a ``"ci95"`` block: percentile-bootstrap
    95% intervals (``n_boot`` resamples over the group's rows, ``seed`` for
    reproducibility) for mean_kl_nats, top1_agreement_pct, ppl_r and ppl_c.
    """
    rng = np.random.default_rng(seed)
    groups = {d: [i for i, m in enumerate(rows_meta) if m["domain"] == d]
              for d in sorted({m["domain"] for m in rows_meta})}
    groups["overall"] = list(range(len(per_row)))
    out = {}
    for domain, idxs in groups.items():
        sel = [per_row[i] for i in idxs]
        n = sum(len(r[2]) for r in sel)
        kl = sum(r[0] * len(r[2]) for r in sel) / n
        ag = sum(r[1] * len(r[2]) for r in sel) / n
        nr = np.concatenate([r[2] for r in sel])
        nc = np.concatenate([r[3] for r in sel])
        out[domain] = {
            "tokens": int(n),
            "mean_kl_nats": float(kl),
            "top1_agreement_pct": float(ag * 100),
            "ppl_r": float(np.exp(nr.mean())),
            "ppl_c": float(np.exp(nc.mean())),
            "ci95": _group_ci95(sel, n_boot, rng),
        }
    return out
