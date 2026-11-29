"""Per-layer activation Hessian capture for Inkling-2-Mini (``inkling2_loop``).

For every decoder layer we accumulate two input second moments in the PUBLIC
activation domain (before any EXL3 Hadamard/scale transform):

* ``H_in``  [hidden, hidden]  — router-input hidden states, i.e. the tensor the
  TopKRouter and every expert's gate/up projection consume. Shared by gate and
  up of ALL experts (the standard cheap MoE approximation).
* ``H_dn``  [inter, inter]    — the expert-intermediate states that feed
  ``down_proj`` (the SoftcappedSwiGLU output, one row per token x expert-slot).
  This is a mixture across experts and across the 8 slots of each token.

Loop awareness: layers ``loop_core`` (6..17 here) execute ``num_passes`` (3)
times per forward at different visit states, but the SAME weights serve every
visit. The correct Gauss-Newton Hessian for those shared weights is the sum
over visits, ``H_total = sum_v X_v^T X_v`` — which is exactly what plain
per-call accumulation produces, since the same module object is invoked once
per visit. Layers outside the core run once per forward.

Mechanism: monkeypatch ``SparseMoeBlock.__call__`` (captures its input =
router hidden states) and ``SoftcappedSwiGLU.__call__`` (captures its return =
down-proj input) with registry dispatch keyed by ``id(module)``. No module
structure is changed and no activations are stored: ``X^T X`` is accumulated
online per call in MLX float32 and materialized once per row.

The saved Hessians are SUMS plus row counts (consumers divide; PonyExl3's
``capture_hessian`` convention is the mean, ``prepare_hessian_for_ldl`` damps
relative to ``diag_mean`` so the scale is immaterial). Checkpoints every
``checkpoint_every`` rows store sums + counts, so a restart resumes exactly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

N_LAYERS = 24
HIDDEN = 2304
INTER = 1152
N_EXPERTS = 128
TOP_K = 8

# ---------------------------------------------------------------------------
# monkeypatch plumbing
# ---------------------------------------------------------------------------

_sparse_registry: dict[int, int] = {}   # id(SparseMoeBlock) -> layer index
_act_registry: dict[int, int] = {}      # id(SoftcappedSwiGLU) -> layer index
_acc = None                             # active HessianAccumulator | None
_installed = False
_orig_sparse_call = None
_orig_act_call = None


def _patched_sparse_call(self, hidden_states):
    idx = _sparse_registry.get(id(self))
    if idx is not None and _acc is not None:
        _acc.add_router_input(idx, hidden_states)
    return _orig_sparse_call(self, hidden_states)


def _patched_act_call(self, gate, up):
    out = _orig_act_call(self, gate, up)
    idx = _act_registry.get(id(self))
    if idx is not None and _acc is not None:
        _acc.add_down_input(idx, out)
    return out


def install_hooks():
    """Patch the two module classes once (idempotent)."""
    global _installed, _orig_sparse_call, _orig_act_call
    if _installed:
        return
    from mlx_lm.models.inkling2.layers import SoftcappedSwiGLU, SparseMoeBlock

    _orig_sparse_call = SparseMoeBlock.__call__
    _orig_act_call = SoftcappedSwiGLU.__call__
    SparseMoeBlock.__call__ = _patched_sparse_call
    SoftcappedSwiGLU.__call__ = _patched_act_call
    _installed = True


def register_model(model):
    """Map every text decoder layer's MoE modules to its index."""
    install_hooks()
    layers = model.model.language_model.layers
    assert len(layers) == N_LAYERS, f"expected {N_LAYERS} layers, got {len(layers)}"
    for i, layer in enumerate(layers):
        _sparse_registry[id(layer.mlp)] = i
        _act_registry[id(layer.mlp.experts.act_fn)] = i
    return len(layers)


# ---------------------------------------------------------------------------
# accumulator
# ---------------------------------------------------------------------------

class HessianAccumulator:
    """Online X^T X accumulation, one H_in and one H_dn per layer (sums)."""

    def __init__(self, n_layers: int = N_LAYERS, hidden: int = HIDDEN, inter: int = INTER):
        import mlx.core as mx

        self.n_layers = n_layers
        self.hidden = hidden
        self.inter = inter
        self.h_in = [mx.zeros((hidden, hidden), mx.float32) for _ in range(n_layers)]
        self.h_dn = [mx.zeros((inter, inter), mx.float32) for _ in range(n_layers)]
        # row counts (tokens x visits for h_in; token-slots x visits for h_dn)
        self.n_in = np.zeros(n_layers, dtype=np.int64)
        self.n_dn = np.zeros(n_layers, dtype=np.int64)
        self.rows_done = 0
        self.t0 = time.perf_counter()

    def add_router_input(self, idx: int, x):
        """x: router hidden states [B, L, hidden] -> one row per token."""
        import mlx.core as mx

        xf = x.astype(mx.float32).reshape(-1, self.hidden)
        self.h_in[idx] = self.h_in[idx] + xf.T @ xf
        self.n_in[idx] += int(xf.shape[0])

    def add_down_input(self, idx: int, a):
        """a: expert-intermediate [B*L*K, 1, inter] -> one row per token-slot."""
        import mlx.core as mx

        xf = a.astype(mx.float32).reshape(-1, self.inter)
        self.h_dn[idx] = self.h_dn[idx] + xf.T @ xf
        self.n_dn[idx] += int(xf.shape[0])

    def pending(self):
        return [*self.h_in, *self.h_dn]

    def eval_pending(self):
        import mlx.core as mx

        mx.eval(*self.pending())

    def snapshot(self):
        """Materialize current SUMS as float32 numpy."""
        h_in = [np.array(h, dtype=np.float32) for h in self.h_in]
        h_dn = [np.array(h, dtype=np.float32) for h in self.h_dn]
        return h_in, h_dn


def hessian_stats(h: np.ndarray) -> dict:
    """Cheap conditioning report on a MEAN Hessian: trace, diag range, top eig."""
    d = np.diag(h).astype(np.float64)
    tr = float(np.trace(h))
    # top eigenvalue via power iteration (cheap; no full eigh needed for a sanity check)
    rng = np.random.default_rng(0)
    n = h.shape[0]
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    hf = h.astype(np.float64)
    lam = 0.0
    for _ in range(80):
        w = hf @ v
        nv = np.linalg.norm(w)
        if nv == 0:
            break
        v = w / nv
        lam = float(v @ (hf @ v))
    asym = float(np.abs(h - h.T).max())
    return {
        "trace": tr,
        "diag_min": float(d.min()),
        "diag_max": float(d.max()),
        "diag_mean": float(d.mean()),
        "top_eig": lam,
        "cond_top_over_mean": lam / (float(d.mean()) + 1e-30),
        "max_abs": float(np.abs(h).max()),
        "asymmetry_max_abs": asym,
    }


def _acc_from_checkpoint(path) -> tuple[HessianAccumulator, int] | None:
    """Rebuild an accumulator from a checkpoint npz; returns (acc, rows_done)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        z = np.load(p, allow_pickle=False)
        meta_raw = z["__meta__"]
        meta = json.loads(bytes(meta_raw.tolist()).decode())
        rows_done = int(meta.get("rows_done", 0))
        if rows_done <= 0:
            return None
        acc = HessianAccumulator(meta["n_layers"], meta["hidden"], meta["inter"])
        import mlx.core as mx

        for i in range(acc.n_layers):
            acc.h_in[i] = mx.array(z[f"h_in_sum_{i:02d}"], dtype=mx.float32)
            acc.h_dn[i] = mx.array(z[f"h_dn_sum_{i:02d}"], dtype=mx.float32)
            acc.n_in[i] = int(z[f"n_in_{i:02d}"][0])
            acc.n_dn[i] = int(z[f"n_dn_{i:02d}"][0])
        acc.rows_done = rows_done
        return acc, rows_done
    except Exception as e:
        print(f"checkpoint load failed ({e}); starting fresh", flush=True)
        return None


def save_hessians(path, acc: HessianAccumulator, extra_meta: dict | None = None):
    """Write sums + counts + stats to an .npz (tmp + rename)."""
    acc.eval_pending()
    h_in, h_dn = acc.snapshot()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")  # np.savez keeps a .npz suffix
    arrays = {}
    stats = {}
    for i in range(acc.n_layers):
        hi = (h_in[i] / max(1, int(acc.n_in[i]))).astype(np.float32)
        hd = (h_dn[i] / max(1, int(acc.n_dn[i]))).astype(np.float32)
        hi = (hi + hi.T) * np.float32(0.5)
        hd = (hd + hd.T) * np.float32(0.5)
        arrays[f"h_in_{i:02d}"] = hi                      # mean (for consumers)
        arrays[f"h_dn_{i:02d}"] = hd
        arrays[f"h_in_sum_{i:02d}"] = h_in[i]              # raw sums (for resume)
        arrays[f"h_dn_sum_{i:02d}"] = h_dn[i]
        arrays[f"n_in_{i:02d}"] = np.array([acc.n_in[i]], dtype=np.int64)
        arrays[f"n_dn_{i:02d}"] = np.array([acc.n_dn[i]], dtype=np.int64)
        stats[f"layer_{i:02d}"] = {
            "h_in": hessian_stats(hi),
            "h_dn": hessian_stats(hd),
            "visits_expected": 3 if 6 <= i < 18 else 1,
        }
        print(
            f"  layer {i:02d}: H_in trace={stats[f'layer_{i:02d}']['h_in']['trace']:.4g} "
            f"top/mean={stats[f'layer_{i:02d}']['h_in']['cond_top_over_mean']:.3g} | "
            f"H_dn trace={stats[f'layer_{i:02d}']['h_dn']['trace']:.4g} "
            f"top/mean={stats[f'layer_{i:02d}']['h_dn']['cond_top_over_mean']:.3g} "
            f"n_in={acc.n_in[i]} n_dn={acc.n_dn[i]}",
            flush=True,
        )
    meta = {
        "format": "inkling2-layerwise-hessians-v1",
        "n_layers": acc.n_layers,
        "hidden": acc.hidden,
        "inter": acc.inter,
        "rows_done": acc.rows_done,
        "elapsed_s": time.perf_counter() - acc.t0,
        "hessian_stats": stats,
    }
    if extra_meta:
        meta.update(extra_meta)
    arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(tmp, **arrays)
    tmp.replace(out)
    return meta


def load_hessians(path):
    """Return ({layer: {"h_in","h_dn","n_in","n_dn"}}, meta) — means."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["__meta__"].tolist()).decode())
    out = {}
    for i in range(meta["n_layers"]):
        out[i] = {
            "h_in": z[f"h_in_{i:02d}"],
            "h_dn": z[f"h_dn_{i:02d}"],
            "n_in": int(z[f"n_in_{i:02d}"][0]),
            "n_dn": int(z[f"n_dn_{i:02d}"][0]),
        }
    return out, meta


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def load_rows(data_dir):
    data_dir = Path(data_dir)
    return [json.loads(l) for l in (data_dir / "rows.jsonl").read_text().splitlines()]


def run_capture(model_dir, data_dir, out_npz, *, max_rows=None,
                checkpoint_every=25, log_every=5, resume=True):
    """Teacher-force every calib row; accumulate Hessians; checkpoint resumable."""
    import mlx.core as mx

    global _acc
    from mlx_lm.utils import load

    print(f"loading model {model_dir}", flush=True)
    model, _tok = load(model_dir)
    n_reg = register_model(model)
    print(f"registered {n_reg} layers", flush=True)

    rows = load_rows(data_dir)
    if max_rows is not None:
        rows = rows[:max_rows]
    print(f"{len(rows)} rows x 2048 tokens", flush=True)

    acc = None
    start = 0
    if resume:
        got = _acc_from_checkpoint(out_npz)
        if got is not None:
            acc, start = got
            print(f"resuming from {start} rows already captured", flush=True)
    if acc is None:
        acc = HessianAccumulator()
    _acc = acc

    t_all = time.perf_counter()
    todo = rows[start:]
    for j, row in enumerate(todo):
        i = start + j
        ids = row["token_ids"]
        cache = model.make_cache()
        logits = model(mx.array(ids)[None], cache=cache)
        mx.eval(logits, *acc.pending())
        del logits, cache
        acc.rows_done += 1
        mx.clear_cache()
        el = time.perf_counter() - t_all
        if (j + 1) % log_every == 0 or j == 0:
            print(
                f"row {i:3d}/{len(rows) - 1} domain={row['domain']:13s} "
                f"{el:7.1f}s elapsed ({el / max(1, j + 1):.2f}s/row)",
                flush=True,
            )
        if checkpoint_every and (j + 1) % checkpoint_every == 0:
            save_hessians(out_npz, acc, extra_meta={"partial": True})
            print(f"  checkpoint -> {out_npz} (rows_done={acc.rows_done})", flush=True)

    meta = save_hessians(out_npz, acc,
                         extra_meta={"model_dir": str(model_dir), "data_dir": str(data_dir)})
    print(f"wrote {out_npz} rows_done={acc.rows_done} in {time.perf_counter() - t_all:.0f}s")
    _acc = None
    return meta
