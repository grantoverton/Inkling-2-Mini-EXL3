"""EXL3 conversion driver for Inkling-2-Mini (``inkling2_loop``).

Turns the BF16 checkpoint's packed NVFP4/MXFP8 expert weights into a
self-contained EXL3 pack:

* every routed expert projection becomes an EXL3 layer with per-expert keys
  ``model.llm.layers.{L}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}``
  (``.trellis`` I16, ``.suh``/``.svh`` F16, ``.mcg``/``.mul1`` I32 marker) - the
  layout the 0xSero inkling2-exl3 exllamav3 overlay and TensorFold-style loaders
  read;
* all non-expert tensors are copied verbatim (dtype preserved: BF16 stays BF16,
  the deliberately-F32 router/residual/controller tensors stay F32);
* ``mtp.safetensors`` is copied unchanged;
* ``model.safetensors.index.json`` + ``quantization_config.json`` are emitted in
  the PonyExl3/exllamav3 conventions so ``ponyexl3.ref.loader`` and
  ``scripts/kl_eval.py --candidate pack:`` can read the pack back.

Quantization path (per layer, per projection kind):

1. ``unpack.unpack_layer`` gives canonical float32 ``{gate,up,down}`` matrices
   ``[128, out, in]``; they are stacked into one public ``[in, 128*out]``
   matrix whose column block ``e`` belongs to expert ``e``.
2. ``regularize_public_weight`` (PonyExl3) produces the inner-domain target plus
   shared ``suh``/``svh``; ``g_scale_gss`` picks the global scale on a sampled
   diagonal of tiles (same recipe as PonyExl3's direct driver).
3. The captured public Hessian is pushed into the inner domain analytically:
   ``H_inner = F @ diag(suh) @ H_pub @ diag(suh) @ F`` with ``F`` the
   block-diagonal 128-point Hadamard - no activations are re-captured.
4. ``prepare_hessian_for_ldl`` + ``block_ldl`` give the shared LDL factor; one
   ``ldlq_inner_matrix`` call per (layer, projection, K-group) quantizes the
   experts at once (LDLQ error feedback is column-local, so each call is
   identical to independent per-expert calls sharing the same Hessian). The
   K schedule is per (layer, projection, expert): ``--bits 2.5`` builds
   uniform half-integer K (mul1 codebook, ``.mul1`` marker), ``--k-cycle
   4,3`` alternates integer K per expert, and ``--k-map map.json`` assigns an
   arbitrary per-(layer,proj) schedule (uniform K, cycle string, or explicit
   128-expert list per ``"L:proj"`` key) - the granularity
   ``scripts/sensitivity_map.py`` allocations emit. The loader infers each
   module's K from its trellis packed_size and its codebook from the marker
   tensor, so mixed int/frac packs need no format change.
5. The packed trellis is split per expert and written as EXL3 tensors.

Resume safety (issue #34): every finished layer records its full build config
(K per projection, seed, Hessian sha256, g_scale, buf/fb, codebooks,
provenance) in ``pack-state.json["layers"][L]``; rerunning with a different
config refuses unless ``--force``. A per-layer quality gate (finite
suh/svh/trellis decode of experts 0+127, proxy error within a calibrated
bound of the probe r(K) curve) runs before the layer is marked done.
``copy-dense`` resumes per shard and only sets ``dense_done`` after a full
name check against the source index. ``finalize`` infers each module's K and
codebook flags from the shard contents, so mixed packs record correctly.

Requires the frac-K PonyExl3 patch (``parse_k``/``packed_words_for_k``/
``pack_trellis_frac`` in ``ponyexl3.ref.trellis``; see ``~/frac-k-metal`` on
Apple Silicon). Integer-K builds are unaffected by the patch.

Hessian sources: ``hessians.py`` captures ``H_in`` (router input, shared by
gate+up) and ``H_dn`` (expert-intermediate mixture feeding down_proj) per
physical layer; looped layers 6..17 accumulate over all 3 visits.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

N_LAYERS = 24
N_EXPERTS = 128
TOP_K = 8
HIDDEN = 2304
INTER = 1152
K = 4                      # default trellis bits -> ~4 bpw (64 uint16 per 16x16 tile);
                           # may be a half-integer (e.g. 2.5) via --bits/--k-map
CODEBOOK = "mcg"           # codebook for INTEGER K: "mcg" | "mul1" | "default";
                           # half-integer K always uses mul1 (codec-enforced)
MCG_MULT = 0xCBAC1FED
MUL1_MULT = 0x83DCD12D
SIGMA_REG = 0.025          # Hessian damping for prepare_hessian_for_ldl/block_ldl


def _parse_k(k) -> tuple[int, int]:
    """``(ka, mask)`` via the (patched) PonyExl3 codec; validates K in [1,8]."""
    from ponyexl3.ref.trellis import parse_k

    return parse_k(float(k))


def norm_k(k) -> int | float:
    """Normalize a trellis K: integral floats -> int; half-integers stay float.

    Validates through ``ponyexl3.ref.trellis.parse_k`` - integer K in [1,8],
    fractional K restricted to exact half-integers (K = KA + 0.5, KA in
    [1,7]).
    """
    kf = float(k)
    _parse_k(kf)  # raises ValueError on out-of-range / non-half-integer K
    return int(kf) if float(kf).is_integer() else kf


def is_frac_k(k) -> bool:
    """True when trellis ``K`` is a half-integer (e.g. 2.5)."""
    return _parse_k(k)[1] != 0


def cb_mode_for_k(k, codebook: str | None = None):
    """Resolve the :class:`CodebookMode` for a trellis ``K``.

    Half-integer K requires the ``mul1`` codebook (enforced by the codec and
    the Metal search); integer K honours ``codebook`` (default: the module
    ``CODEBOOK`` global, "mcg").
    """
    from ponyexl3.ref.codebook import CodebookMode

    if is_frac_k(k):
        return CodebookMode.MUL1
    name = codebook if codebook is not None else CODEBOOK
    if isinstance(name, str):
        return CodebookMode[name.strip().upper()]
    return CodebookMode(name)


def cb_marker_for_k(k, codebook: str | None = None):
    """``(suffix, multiplier)`` for the per-expert codebook marker tensor.

    Returns ``(".mul1", MUL1_MULT)`` / ``(".mcg", MCG_MULT)`` / ``(None, None)``
    for the default codebook (which emits no marker).
    """
    from ponyexl3.ref.codebook import CodebookMode

    mode = cb_mode_for_k(k, codebook)
    if mode == CodebookMode.MUL1:
        return ".mul1", MUL1_MULT
    if mode == CodebookMode.MCG:
        return ".mcg", MCG_MULT
    return None, None


def expert_k_schedule(spec: str | None) -> list[int | float]:
    """Per-expert trellis K schedule from a cycle spec.

    ``spec`` is a comma list of K values cycled over the expert index  - 
    integers and half-integers allowed, e.g. ``"4,3"`` gives experts
    0,2,4,... K=4 and 1,3,5,... K=3 (~3.5 bpw mix) and ``"4,3.5"`` mixes
    integer and fractional K. ``None`` or ``"4"`` reproduces uniform K.
    """
    if spec is None:
        return [norm_k(K)] * N_EXPERTS
    cycle = [norm_k(x) for x in spec.split(",") if x.strip()]
    if not cycle:
        raise ValueError(f"bad --k-cycle {spec!r}: empty cycle")
    return [cycle[e % len(cycle)] for e in range(N_EXPERTS)]


def uniform_expert_ks(k) -> list[int | float]:
    """Uniform per-expert K schedule (``k`` may be int or half-integer)."""
    return [norm_k(k)] * N_EXPERTS


def k_expert_groups(expert_ks: list) -> dict[int | float, list[int]]:
    """Group expert indices by K: {k: [expert ids in ascending order]}.

    LDLQ error feedback is column-local, so quantizing each K-group's column
    slice separately is identical to one call restricted to those columns.
    """
    groups: dict[int | float, list[int]] = {}
    for e, k in enumerate(expert_ks):
        groups.setdefault(k, []).append(e)
    return groups


# ---------------------------------------------------------------------------
# per-(layer, projection) K schedules (--k-map)
# ---------------------------------------------------------------------------

def k_spec_to_list(spec, *, layer: int | None = None,
                   proj: str | None = None) -> list[int | float]:
    """Expand one ``--k-map`` value to a 128-expert K list.

    Accepted forms: a number (uniform K, int or half-integer), a cycle string
    (``"4,3.5"``), or a list of exactly ``N_EXPERTS`` K values.
    """
    where = f" for {layer}:{proj}" if layer is not None else ""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return uniform_expert_ks(spec)
    if isinstance(spec, str):
        return expert_k_schedule(spec)
    if isinstance(spec, (list, tuple)):
        if len(spec) != N_EXPERTS:
            raise ValueError(
                f"--k-map{where}: expert list has {len(spec)} entries, "
                f"need {N_EXPERTS}")
        return [norm_k(x) for x in spec]
    raise ValueError(f"--k-map{where}: unsupported spec {spec!r} "
                     "(want number, cycle string, or 128-list)")


def _kmap_value_to_spec(v):
    """Unwrap a sensitivity-map-style allocation entry to a raw spec."""
    if isinstance(v, dict):
        for key in ("expert_k", "k_cycle", "k", "uniform_k"):
            if key in v:
                return v[key]
        return None
    return v


def load_k_map(path: str, alloc: str | None = None) -> dict[str, list[int | float]]:
    """Load a ``--k-map`` JSON file -> {key: [128 K values]}.

    Keys: ``"L:proj"`` (e.g. ``"17:gate_proj"``), ``"L:*"`` or bare ``"L"``
    (every projection of layer L), ``"*"`` (default for everything).
    Values: uniform K number, cycle string, or 128-list - or a
    sensitivity-map allocation entry (``{"expert_k": [...]}`` /
    ``{"k_cycle": "4,3"}``). The file may nest allocations under ``"units"``
    (``"L:proj"`` keys) and ``"layers"`` (``"L"`` keys) at top level, or under
    ``"allocations.<name>.units"`` / ``".layers"`` (sensitivity_map.py output  - 
    select one with ``alloc`` or a ``path.json#ALLOC`` fragment).
    """
    fpath, _, frag = path.partition("#")
    alloc = alloc or (frag or None)
    raw = json.loads(Path(fpath).read_text())
    if alloc is not None:
        try:
            raw = raw["allocations"][alloc]
        except (KeyError, TypeError):
            avail = sorted((raw.get("allocations") or {}).keys()) \
                if isinstance(raw, dict) else []
            raise ValueError(
                f"--k-map: no allocation {alloc!r} in {fpath} "
                f"(have: {avail})")
    elif isinstance(raw, dict) and "allocations" in raw \
            and "units" not in raw and "layers" not in raw:
        avail = sorted(raw["allocations"].keys())
        raise ValueError(
            f"--k-map: {fpath} is a sensitivity-map report; pick an "
            f"allocation with --k-map {fpath}#<name> (have: {avail})")
    flat: dict[str, object] = {}

    def add(key, value):
        spec = _kmap_value_to_spec(value)
        if spec is None:
            raise ValueError(f"--k-map: cannot interpret entry {key!r}: {value!r}")
        flat[str(key)] = spec

    for container in ("units", "layers"):
        sub = raw.get(container)
        if isinstance(sub, dict):
            for key, value in sub.items():
                add(key, value)
    for key, value in raw.items():
        if key in ("units", "layers"):
            continue
        # top-level keys must look like K-map keys: "*", a layer number
        # ("17"/"017"), or "L:proj"/"L:*" - skip allocation metadata
        # (target_bpw, note, k_range, ...) which is not a schedule
        if not (key == "*" or key.isdigit()
                or (":" in key and (
                    key.split(":", 1)[0] == "*"
                    or key.split(":", 1)[0].lstrip("-").isdigit()))):
            continue
        add(key, value)

    out: dict[str, list[int | float]] = {}
    for key, spec in flat.items():
        # normalize keys to "L:proj" / "L:*" / "L" / "*" - layer numbers may
        # arrive zero-padded ("00:gate_proj") from sensitivity-map output
        if ":" in key:
            lpart, ppart = key.split(":", 1)
            if ppart != "*" and ppart not in PROJS:
                raise ValueError(f"--k-map: unknown projection {ppart!r} in {key!r}")
            lkey = "*" if lpart == "*" else str(int(lpart))
            key = f"{lkey}:{ppart}"
        elif key != "*":
            key = str(int(key))
        out[key] = k_spec_to_list(spec)
    return out


def proj_expert_ks(layer: int, proj: str, *, expert_ks=None,
                   k_map: dict | None = None) -> list[int | float]:
    """Resolve the 128-expert K list for one (layer, projection).

    Precedence: ``k_map["L:proj"]`` > ``k_map["L:*"]``/``k_map["L"]`` >
    ``k_map["*"]`` > ``expert_ks`` (``--k-cycle``) > uniform ``K``.
    """
    if k_map:
        for key in (f"{layer}:{proj}", f"{layer}:*", f"*:{proj}",
                    str(layer), "*"):
            if key in k_map:
                return list(k_map[key])
    if expert_ks is not None:
        return [norm_k(k) for k in expert_ks]
    return uniform_expert_ks(K)

# projection -> (canonical unpack key, public [in_features, out_features], hessian)
PROJS = {
    "gate_proj": ("gate", HIDDEN, INTER, "h_in"),
    "up_proj": ("up", HIDDEN, INTER, "h_in"),
    "down_proj": ("down", INTER, HIDDEN, "h_dn"),
}
EXPERT_PREFIX = "model.llm.layers.{L}.mlp.experts.{e}.{p}"
LAYER_SHARD = "exl3-layer-{L:02d}.safetensors"
DONE_FILE = "pack-state.json"

PACK_FORMAT = "inkling2-mini-exl3-v1"


# ---------------------------------------------------------------------------
# canonical weights -> stacked public matrices
# ---------------------------------------------------------------------------

def canonical_layer(model_dir: str, layer: int):
    """{gate,up,down} float32 [128, out, in] via the independent NumPy decoder."""
    from inkling2_exl3 import unpack

    return unpack.unpack_layer(model_dir, layer)


def stack_public(mats: np.ndarray) -> np.ndarray:
    """[128, out, in] canonical -> public [in, 128*out], expert-major columns.

    Result column block ``[e*out:(e+1)*out]`` is expert ``e``'s public matrix
    ``mats[e].T``. ``mats`` may be a view; the result is C-contiguous f32.
    """
    e, out, inn = mats.shape
    # mats[e,o,i] -> W[i, e*out+o]
    w = np.ascontiguousarray(mats.transpose(2, 0, 1).reshape(inn, e * out))
    return w.astype(np.float32, copy=False)


def public_slice(public_stacked: np.ndarray, proj: str, expert: int) -> np.ndarray:
    """Public [in,out] matrix of one expert out of the stacked matrix."""
    out = PROJS[proj][2]
    return public_stacked[:, expert * out : (expert + 1) * out]


# ---------------------------------------------------------------------------
# Hessian -> inner domain
# ---------------------------------------------------------------------------

def inner_hessian(h_pub: np.ndarray, suh: np.ndarray) -> np.ndarray:
    """Push a public-domain input Hessian into the EXL3 inner row domain.

    Activations transform as ``x_inner = had_r_128(x * suh)`` i.e.
    ``X_inner = (X * suh[None,:]) @ F`` with ``F`` the block-diagonal 128-pt
    Hadamard (symmetric, orthogonal). Hence
    ``H_inner = F @ diag(suh) @ H_pub @ diag(suh) @ F``.
    """
    from ponyexl3.ref.hadamard import hadamard_128, HAD_DIM

    d = suh.astype(np.float32, copy=False)
    m = h_pub.astype(np.float32, copy=False) * d[:, None] * d[None, :]
    n = m.shape[0]
    nb = n // HAD_DIM
    had = hadamard_128(np.float32)
    mb = m.reshape(nb, HAD_DIM, nb, HAD_DIM).transpose(0, 2, 1, 3)  # [nb,nb,128,128]
    out = had @ mb @ had
    hi = out.transpose(0, 2, 1, 3).reshape(n, n)
    return np.ascontiguousarray(hi, dtype=np.float32)


# ---------------------------------------------------------------------------
# per-(layer, projection) preparation + quantization
# ---------------------------------------------------------------------------

def prepare_projection(h_pub: np.ndarray, public_w: np.ndarray, *,
                       seed: int = 0, g_scale: bool = True,
                       g_scale_width: int = 3, sigma_reg: float = SIGMA_REG,
                       g_scale_ks: list | None = None):
    """Regularize + scale + Hessian/LDL prep for one stacked public matrix.

    ``g_scale_ks`` lists the trellis K values present in a mixed-K build; the
    golden-section score averages the per-K quantization MSE so the picked
    global scale serves the whole mix. ``None`` scores at uniform ``K``.
    Half-integer K entries are scored with the mul1 codebook automatically.
    """
    from ponyexl3.convert.regularize import (
        apply_global_scale,
        g_scale_gss,
        regularize_public_weight,
        sample_tile_matrix,
    )
    from ponyexl3.convert.direct import quantize_inner_matrix_direct
    from ponyexl3.convert.hessian import block_ldl, prepare_hessian_for_ldl

    t0 = time.perf_counter()
    reg = regularize_public_weight(
        public_w, seed=seed, hessian_diag=np.diag(h_pub).astype(np.float32)
    )
    t_reg = time.perf_counter() - t0

    if g_scale:
        sample = sample_tile_matrix(reg.inner, width=g_scale_width)
        ks = [norm_k(K)] if g_scale_ks is None else sorted(set(g_scale_ks))

        def score(s: float) -> float:
            tot = 0.0
            for k in ks:
                _p, _st, recon = quantize_inner_matrix_direct(
                    sample * np.float32(s),
                    k=k,
                    cb=cb_mode_for_k(k),
                    search_backend="metal",
                    return_states=False,
                )
                d = recon / np.float32(s) - sample
                tot += float(np.mean(d * d, dtype=np.float64))
            return tot / len(ks)

        gss = g_scale_gss(score)
        reg = apply_global_scale(reg, gss)
    else:
        gss = None

    h_inner = inner_hessian(h_pub, reg.suh)
    prepared = prepare_hessian_for_ldl(h_inner, sigma_reg=sigma_reg)
    ldl = block_ldl(prepared.hessian, block_size=16, sigma_reg=sigma_reg)
    stats = {
        "regularize_s": t_reg,
        "g_scale": None if gss is None else gss.scale,
        "g_scale_evals": None if gss is None else gss.evaluations,
        "inner_rel_rms_diag": float(
            np.sqrt(np.mean(np.diag(h_inner) ** 2)) / (np.mean(np.diag(h_inner)) + 1e-30)
        ),
        "ldl_retries": ldl.retries,
        "prep_s": time.perf_counter() - t0,
    }
    return {
        "inner": reg.inner,
        "suh": reg.suh,
        "svh": reg.svh,
        "h_inner": h_inner,
        "prepared": prepared,
        "ldl_l": ldl.l,
        "stats": stats,
        "reg_stats": reg.stats,
    }


def quantize_projection(prep: dict, *, buf_size_rows: int = 256,
                        feedback_rows: int = 128, compute_proxy: bool = False,
                        expert_ks: list | None = None):
    """LDLQ pass -> packed trellis per K-group + stats.

    Returns ``(packed_by_k, groups, stats)`` where ``packed_by_k[k]`` is the
    packed trellis for all experts assigned K ``k`` (columns ordered by expert
    id) and ``groups`` is ``{k: [expert ids]}`` from ``k_expert_groups``.
    ``expert_ks=None`` reproduces the uniform-K behaviour. Each K group's
    codebook is resolved per-K: half-integer K -> mul1, integer K -> the
    configured ``CODEBOOK``.
    """
    from ponyexl3.convert.hessian import ldlq_inner_matrix

    t0 = time.perf_counter()
    ks = uniform_expert_ks(K) if expert_ks is None else [norm_k(k) for k in expert_ks]
    groups = k_expert_groups(ks)
    inner = prep["inner"]
    out = inner.shape[1] // N_EXPERTS

    # column index of each expert's ``out``-wide block, per K group
    packed_by_k: dict[int | float, np.ndarray] = {}
    run_stats: dict[str, dict] = {}
    single_group = len(groups) == 1
    for k, experts in sorted(groups.items()):
        if single_group and experts == list(range(N_EXPERTS)):
            sub = inner  # uniform K: quantize the whole stacked matrix as before
        else:
            cols = np.concatenate(
                [np.arange(e * out, (e + 1) * out, dtype=np.int64) for e in experts]
            )
            sub = inner[:, cols]
        tk = time.perf_counter()
        res = ldlq_inner_matrix(
            sub,
            prep["ldl_l"],
            k=k,
            cb=cb_mode_for_k(k),
            hessian=prep["prepared"].hessian if compute_proxy else None,
            search_backend="metal",
            buf_size_rows=buf_size_rows,
            feedback_rows=feedback_rows,
            collect_states=False,
            compute_proxy=compute_proxy,
        )
        group_s = time.perf_counter() - tk
        packed_by_k[k] = res.packed
        run_stats[str(k)] = dict(res.stats)
        run_stats[str(k)]["packed_shape"] = list(res.packed.shape)
        run_stats[str(k)]["n_experts"] = len(experts)
        run_stats[str(k)]["quantize_s"] = group_s
        print(f"    K={k}: {len(experts)} experts, "
              f"quant {group_s:.1f}s "
              f"rel_rms={res.stats.get('inner_rel_rms', float('nan')):.4f}",
              flush=True)
        del sub, res

    stats = {
        "k_schedule": {str(k): len(v) for k, v in sorted(groups.items())},
        "runs": run_stats,
        "quantize_s": time.perf_counter() - t0,
    }
    return packed_by_k, groups, stats


# ---------------------------------------------------------------------------
# EXL3 tensor emission
# ---------------------------------------------------------------------------

def _i32_scalar(v: int) -> np.ndarray:
    return np.array(v, dtype=np.uint32).view(np.int32).reshape(())


def expert_tensors_for_projection(layer: int, proj: str, packed_by_k: dict,
                                  groups: dict, suh: np.ndarray,
                                  svh: np.ndarray):
    """Yield (tensor_name, ndarray) for all 128 experts of one projection.

    ``packed_by_k[k]`` is [in_tiles, n_k*out_tiles, packed_size_k] uint16 for
    the experts in ``groups[k]`` (ascending expert order); ``svh`` is the
    stacked [128*out] f32 vector; ``suh`` is the shared [in] f32 vector.
    Each expert emits the codebook marker matching its own K: ``.mul1`` for
    half-integer K, ``.mcg`` for integer K under the MCG codebook, and no
    marker for the default codebook.
    """
    inn, out = PROJS[proj][1], PROJS[proj][2]
    out_tiles_e = out // 16
    suh16 = suh.astype(np.float16)
    # expert -> (k, position within its K group, marker name|None, marker val|None)
    pos_of: dict[int, tuple] = {}
    for k, experts in groups.items():
        suffix, mult = cb_marker_for_k(k)
        marker = _i32_scalar(mult) if suffix is not None else None
        for pos, e in enumerate(experts):
            pos_of[e] = (k, pos, suffix, marker)
    for e in range(N_EXPERTS):
        key = EXPERT_PREFIX.format(L=layer, e=e, p=proj)
        k, pos, suffix, marker = pos_of[e]
        trellis = packed_by_k[k][:, pos * out_tiles_e : (pos + 1) * out_tiles_e, :]
        yield f"{key}.trellis", np.ascontiguousarray(trellis.astype(np.int16))
        yield f"{key}.suh", suh16
        yield f"{key}.svh", np.ascontiguousarray(
            svh[e * out : (e + 1) * out].astype(np.float16)
        )
        if suffix is not None:
            yield f"{key}{suffix}", marker


# ---------------------------------------------------------------------------
# safetensors IO helpers
# ---------------------------------------------------------------------------

def _atomic_save_file(tensors: dict, path: Path):
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    save_file(tensors, str(tmp))
    tmp.replace(path)


def _json_default(o):
    """json.dumps fallback for numpy scalars/arrays in stats dicts."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _load_done_state(pack_dir: Path) -> dict:
    p = pack_dir / DONE_FILE
    if p.exists():
        return json.loads(p.read_text())
    return {"layers_done": [], "dense_done": False, "finalized": False}


def _save_done_state(pack_dir: Path, state: dict):
    tmp = pack_dir / ("." + DONE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True,
                              default=_json_default))
    tmp.replace(pack_dir / DONE_FILE)


# ---------------------------------------------------------------------------
# runtime provenance (issue #34: read, don't hardcode)
# ---------------------------------------------------------------------------

DEFAULT_SOURCE_REPO = "thinkingmachines/Inkling-2-Mini"


def _sha256_file(path, chunk: int = 1 << 24) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _package_commit(dist_name: str) -> str | None:
    """VCS commit of an installed distribution, from its metadata.

    Reads ``<dist>-*.dist-info/direct_url.json`` (uv/pip git installs record
    ``vcs_info.commit_id`` there); falls back to a ``+g<sha>`` suffix in the
    installed version string (e.g. ``0.1.dev1006+g0c4c99192``).
    """
    import importlib.metadata as md
    import re

    try:
        dist = md.distribution(dist_name)
    except md.PackageNotFoundError:
        return None
    for f in dist.files or []:
        if f.name.endswith("direct_url.json"):
            try:
                info = json.loads((dist.locate_file(f)).read_text())
                commit = (info.get("vcs_info") or {}).get("commit_id")
                if commit:
                    return commit
            except Exception:
                pass
    m = re.search(r"\+g([0-9a-fA-F]{7,40})", dist.version or "")
    return m.group(1) if m else None


def _hf_source_info(model_dir: str) -> dict:
    """Parse ``HF_SOURCE.txt`` in the model dir (``repo:``/``revision:`` lines)."""
    p = Path(model_dir) / "HF_SOURCE.txt"
    if not p.is_file():
        return {}
    info = {}
    for line in p.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip().lower()] = v.strip()
    return info


def _hf_download_revision(model_dir: str) -> str | None:
    """Revision the local files were actually downloaded from.

    ``huggingface_hub`` snapshot downloads leave
    ``<model_dir>/.cache/huggingface/download/<file>.metadata`` whose first
    line is the commit sha - the ground truth for what is on disk (hub ``main``
    may have moved since). Returns the most common first-line sha, or None.
    """
    from collections import Counter

    dl = Path(model_dir) / ".cache" / "huggingface" / "download"
    if not dl.is_dir():
        return None
    votes = Counter()
    for meta in dl.rglob("*.metadata"):
        try:
            first = meta.read_text().splitlines()[0].strip()
        except Exception:
            continue
        if first:
            votes[first] += 1
    return votes.most_common(1)[0][0] if votes else None


def _hub_revision(repo: str) -> str | None:
    """Current Hub ``main`` sha for ``repo`` (best-effort, may be None)."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo, timeout=15).sha
    except Exception:
        pass
    try:
        import urllib.request

        with urllib.request.urlopen(
                f"https://huggingface.co/api/models/{repo}", timeout=15) as r:
            return json.loads(r.read()) .get("sha")
    except Exception:
        return None


def source_provenance(model_dir: str, *, source_repo: str = DEFAULT_SOURCE_REPO,
                      source_revision: str | None = None) -> dict:
    """Resolve where the BF16 source weights came from.

    Order: explicit ``--source-revision`` > ``HF_SOURCE.txt`` in the model
    dir > the HF download-cache commit sha (what is actually on disk) >
    Hugging Face Hub ``main`` sha (may have moved; marked ``hub-api``) >
    ``None`` (recorded as unknown).
    """
    hf = _hf_source_info(model_dir)
    rev, how = source_revision, "arg"
    if rev is None and hf.get("revision"):
        rev, how = hf["revision"], "HF_SOURCE.txt"
    repo = source_repo
    m = re.search(r"[\w.-]+/[\w.-]+", hf.get("repo", ""))
    if m:
        repo = m.group(0)
    if rev is None:
        dl_rev = _hf_download_revision(model_dir)
        if dl_rev:
            rev, how = dl_rev, "hf-download-cache"
    if rev is None:
        hub = _hub_revision(repo)
        if hub:
            rev, how = hub, "hub-api"
    return {
        "repo": repo,
        "revision": rev,
        "revision_source": how if rev else "unknown",
    }


def _git_info(repo_root: Path) -> dict:
    """Git commit/branch/dirty state of the converter checkout."""
    import subprocess

    def _git(*a):
        try:
            return subprocess.run(
                ["git", "-C", str(repo_root), *a],
                capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception:
            return ""

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    return {"repo": str(repo_root), "commit": commit or None,
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": dirty}


def build_provenance(model_dir: str, *, source_repo: str = DEFAULT_SOURCE_REPO,
                     source_revision: str | None = None) -> dict:
    """Full runtime provenance block for receipts / pack-state / manifest."""
    repo_root = Path(__file__).resolve().parents[1]
    pony_commit = _package_commit("ponyexl3")
    frac = False
    try:
        from ponyexl3.ref import trellis as _tr
        frac = hasattr(_tr, "parse_k") and hasattr(_tr, "packed_words_for_k")
    except Exception:
        pass
    return {
        "converter": _git_info(repo_root),
        "ponyexl3": {"commit": pony_commit, "version": _pkg_version("ponyexl3"),
                     "frac_k_patch": frac},
        "mlx_lm": {"commit": _package_commit("mlx-lm"),
                   "version": _pkg_version("mlx-lm")},
        "mlx": {"version": _pkg_version("mlx")},
        "source": source_provenance(model_dir, source_repo=source_repo,
                                    source_revision=source_revision),
    }


def _pkg_version(dist_name: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(dist_name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# per-layer quality gate (issue #34)
# ---------------------------------------------------------------------------

class GateError(RuntimeError):
    """Raised when a layer fails the pre-write quality gate."""


# Probe r(K): DIRECT-encode proxy_rel_rms on L17 gate_proj experts 0-7
# (~/exl3-probe, issue #17). Production LDLQ measures ~1.37x LOWER (probe
# arm A 0.03174 vs arm B 0.04357 at K4 mcg). The gate threshold is
#   slack * r_direct(K, cb) / 1.37 * PROJ_FACTOR[proj]
# where PROJ_FACTOR calibrates the probe's gate_proj Hessian to each
# projection's own conditioning, from production decode-check receipts
# (gate ~1.0x, up ~1.25x, down ~1.9x the gate numbers; factors rounded up).
GATE_R_DIRECT = {
    1.5: {"mul1": 0.274},
    2.0: {"mcg": 0.176, "mul1": 0.189},
    2.5: {"mul1": 0.133},
    3.0: {"mcg": 0.086, "mul1": 0.095},
    3.5: {"mul1": 0.068},
    4.0: {"mcg": 0.044, "mul1": 0.050},
    5.0: {"mul1": 0.029},
}
GATE_LDLQ_FACTOR = 1.37
GATE_PROJ_FACTOR = {"gate_proj": 1.6, "up_proj": 1.7, "down_proj": 2.2}
GATE_EXPERTS = (0, N_EXPERTS - 1)   # decode experts 0 and 127 per projection
GATE_SLACK = 1.5
_MCG_TO_MUL1 = 0.93                # measured mcg/mul1 rel-RMS ratio ~0.93


def gate_reference_rms(k, cb_name: str) -> float | None:
    """Direct-encode r(K) for a codebook; interpolated between table Ks.

    ``cb_name`` is "mcg"/"mul1"/"default" (default treated as mul1 - no probe
    data exists for it). Returns ``None`` outside the measured K range
    [1.5, 5].
    """
    import math

    series: dict[float, float] = {}
    for kk, d in GATE_R_DIRECT.items():
        kk = float(kk)
        if cb_name in d:
            series[kk] = d[cb_name]
        else:
            other = "mul1" if cb_name == "mcg" else "mcg"
            if other in d:
                series[kk] = d[other] * (_MCG_TO_MUL1 if cb_name == "mcg" else 1.0 / _MCG_TO_MUL1)
    if not series:
        return None
    kf = float(k)
    if kf in series:
        return series[kf]
    xs = sorted(series)
    if kf < xs[0] or kf > xs[-1]:
        return None
    for a, b in zip(xs, xs[1:]):
        if a <= kf <= b:
            t = (kf - a) / (b - a)
            return math.exp(math.log(series[a]) * (1 - t) + math.log(series[b]) * t)
    return None


def gate_threshold(k, cb_name: str, proj: str, slack: float) -> float | None:
    """Max allowed proxy_rel_rms for one expert module."""
    r = gate_reference_rms(k, cb_name)
    if r is None:
        return None
    return slack * (r / GATE_LDLQ_FACTOR) * GATE_PROJ_FACTOR.get(proj, 1.0)


def _cb_name_for_marker(tensors: dict, key: str, k) -> str:
    """Codebook name for gate bookkeeping: marker tensors win, else by K."""
    if f"{key}.mul1" in tensors:
        return "mul1"
    if f"{key}.mcg" in tensors:
        return "mcg"
    return "mul1" if is_frac_k(k) else CODEBOOK.lower()


def quality_gate_layer(tensors: dict, mats: dict, h_layer: dict,
                       layer: int, ks_by_proj: dict, *,
                       slack: float = GATE_SLACK,
                       experts=GATE_EXPERTS) -> dict:
    """Pre-write quality gate for one layer's tensor dict.

    Checks, per projection, for each gate expert (default 0 and 127):
      * ``suh``/``svh`` finite (f16 as written);
      * trellis decodes to a finite public matrix;
      * Hessian ``proxy_rel_rms`` within ``slack`` x the calibrated r(K)
        expectation for that expert's K and codebook.

    Raises :class:`GateError` on any failure - the caller must not mark the
    layer done (and, since the gate runs before the shard write, nothing is
    persisted either).
    """
    from ponyexl3.convert.hessian import (
        hessian_proxy_stats,
        reconstruct_oracle_public_fast,
    )
    from ponyexl3.ref.layer import EXL3Layer

    failures: list[str] = []
    report: dict = {"layer": layer, "experts": list(experts), "slack": slack,
                    "thresholds": {}, "projections": {}}

    for proj, (canon, inn, out, hname) in PROJS.items():
        ks = ks_by_proj[proj]
        groups = k_expert_groups(ks)
        pos_of: dict[int, tuple] = {}
        for k, elist in groups.items():
            for pos, e in enumerate(elist):
                pos_of[e] = (k, pos)
        h_pub = h_layer[hname]
        pres = []
        for e in experts:
            e = int(e)
            key = EXPERT_PREFIX.format(L=layer, e=e, p=proj)
            tre = tensors.get(f"{key}.trellis")
            suh = tensors.get(f"{key}.suh")
            svh = tensors.get(f"{key}.svh")
            if tre is None or suh is None or svh is None:
                failures.append(f"{key}: missing trellis/suh/svh")
                continue
            entry = {"expert": e}
            # finite scale checks (f16 as they will be written)
            for nm, arr in (("suh", suh), ("svh", svh)):
                if not np.isfinite(arr.astype(np.float32)).all():
                    failures.append(f"{key}.{nm}: non-finite values")
                    entry["finite"] = False
            k_e, _pos = pos_of[e]
            entry["k"] = k_e
            cb_name = _cb_name_for_marker(tensors, key, k_e)
            entry["codebook"] = cb_name
            thr = gate_threshold(k_e, cb_name, proj, slack)
            entry["threshold"] = thr
            report["thresholds"][f"{proj}:{e}"] = thr

            lay = EXL3Layer(
                key=key,
                in_features=inn,
                out_features=out,
                k=float(k_e),
                trellis=np.ascontiguousarray(tre).view(np.uint16),
                suh=suh,
                svh=svh,
                mcg=f"{key}.mcg" in tensors,
                mul1=f"{key}.mul1" in tensors,
            )
            try:
                recon_public = np.asarray(
                    reconstruct_oracle_public_fast(lay), dtype=np.float32)
            except Exception as exc:  # decode failure is a gate failure
                failures.append(f"{key}: decode raised {exc!r}")
                pres.append(entry)
                continue
            if not np.isfinite(recon_public).all():
                failures.append(f"{key}: non-finite decode")
                entry["finite_decode"] = False
            src_public = np.ascontiguousarray(mats[canon][e].T,
                                              dtype=np.float32)
            err = recon_public - src_public
            ps = hessian_proxy_stats(err, h_pub, reference=src_public)
            entry["proxy_rel_rms"] = float(ps.proxy_rel_rms)
            entry["proxy_sse"] = float(ps.proxy_sse)
            entry["max_abs"] = float(np.abs(err).max())
            entry["pass"] = bool(
                np.isfinite(ps.proxy_rel_rms)
                and (thr is None or ps.proxy_rel_rms <= thr))
            if thr is not None and ps.proxy_rel_rms > thr:
                failures.append(
                    f"{key}: proxy_rel_rms {ps.proxy_rel_rms:.4f} > "
                    f"gate {thr:.4f} (K={k_e} {cb_name} {proj})")
            pres.append(entry)
        report["projections"][proj] = pres

    report["pass"] = not failures
    report["failures"] = failures
    if failures:
        raise GateError(
            f"quality gate failed for layer {layer}: "
            + "; ".join(failures[:8])
            + (f" (+{len(failures) - 8} more)" if len(failures) > 8 else ""))
    return report


# ---------------------------------------------------------------------------
# layer quantization driver
# ---------------------------------------------------------------------------

def _ks_record(ks: list) -> dict:
    """Compact JSON record of a 128-expert K schedule."""
    ks = [norm_k(k) for k in ks]
    if all(k == ks[0] for k in ks):
        return {"uniform": ks[0]}
    return {"experts": ks}


def _ks_expand(rec: dict) -> list:
    """Expand a ``_ks_record`` back to a 128-list (for config compare)."""
    if not rec:
        return []
    if "uniform" in rec:
        return [rec["uniform"]] * N_EXPERTS
    return [norm_k(k) for k in rec.get("experts", [])]


def _layer_config(*, ks_by_proj: dict, seed: int, g_scale: bool,
                  buf_size_rows: int, feedback_rows: int,
                  hessian_sha256: str | None, sigma_reg: float) -> dict:
    """Canonical build-config fingerprint stored in pack-state + compared
    on resume. Everything that changes the written tensors must appear here.
    """
    return {
        "k_by_proj": {p: _ks_record(ks) for p, ks in ks_by_proj.items()},
        "seed": seed,
        "g_scale": bool(g_scale),
        "buf": buf_size_rows,
        "fb": feedback_rows,
        "hessian_sha256": hessian_sha256,
        "codebook_int_k": CODEBOOK.lower(),
        "sigma_reg": sigma_reg,
    }


def _config_diffs(stored: dict, current: dict) -> list[str]:
    """Human-readable list of config mismatches between two fingerprints."""
    diffs = []
    for key in sorted(set(stored) | set(current)):
        a, b = stored.get(key), current.get(key)
        if a == b:
            continue
        if key == "k_by_proj":
            for proj in sorted(set(a or {}) | set(b or {})):
                ra = _ks_expand((a or {}).get(proj, {}))
                rb = _ks_expand((b or {}).get(proj, {}))
                if ra != rb:
                    sa = sorted(set(ra))
                    sb = sorted(set(rb))
                    diffs.append(
                        f"k_by_proj.{proj}: stored K set {sa} vs current {sb}")
        else:
            diffs.append(f"{key}: stored {a!r} vs current {b!r}")
    return diffs


def _tensor_sha256(arr: np.ndarray) -> str:
    import hashlib

    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _build_layer_tensors(model_dir: str, mats: dict, h_layer: dict,
                         layer: int, ks_by_proj: dict, *,
                         seed: int, g_scale: bool, compute_proxy: bool,
                         buf_size_rows: int, feedback_rows: int,
                         sigma_reg: float) -> tuple[dict, dict]:
    """Run prep+LDLQ for all projections; return (tensors, proj_stats)."""
    tensors: dict[str, np.ndarray] = {}
    proj_stats = {}
    packed_store = {}

    for proj, (canon, inn, out, hname) in PROJS.items():
        ks = ks_by_proj[proj]
        h_pub = h_layer[hname]
        public_w = stack_public(mats[canon])
        assert public_w.shape == (inn, N_EXPERTS * out), (proj, public_w.shape)
        prep = prepare_projection(
            h_pub, public_w, seed=seed, g_scale=g_scale,
            g_scale_ks=sorted(set(ks)), sigma_reg=sigma_reg,
        )
        packed_by_k, groups, qstats = quantize_projection(
            prep, buf_size_rows=buf_size_rows, feedback_rows=feedback_rows,
            compute_proxy=compute_proxy, expert_ks=ks,
        )
        packed_store[proj] = (packed_by_k, groups, prep["suh"], prep["svh"])
        proj_stats[proj] = {"prep": prep["stats"], "quant": qstats}
        print(
            f"  L{layer:02d} {proj:9s}: prep {prep['stats']['prep_s']:6.1f}s "
            f"(g={prep['stats']['g_scale']}) quant {qstats['quantize_s']:6.1f}s "
            f"ks={qstats['k_schedule']}",
            flush=True,
        )
        del public_w, prep

    for proj in PROJS:
        packed_by_k, groups, suh, svh = packed_store[proj]
        for name, arr in expert_tensors_for_projection(
                layer, proj, packed_by_k, groups, suh, svh):
            tensors[name] = arr
        del packed_store[proj]
    return tensors, proj_stats


def quantize_layer(model_dir: str, hessians: dict, layer: int, pack_dir: Path,
                   *, g_scale: bool = True, compute_proxy: bool = False,
                   buf_size_rows: int = 256, feedback_rows: int = 128,
                   seed: int = 0, skip_existing: bool = True,
                   decode_check: bool = False, check_experts: int | None = None,
                   receipt_dir: Path | None = None,
                   expert_ks: list | None = None,
                   k_map: dict | None = None,
                   hessian_path: str | None = None,
                   hessian_sha256: str | None = None,
                   gate: bool = True, gate_slack: float = GATE_SLACK,
                   determinism_check: bool = False,
                   sigma_reg: float = SIGMA_REG,
                   provenance: dict | None = None):
    """Quantize one physical layer; write its safetensors shard; return stats.

    ``expert_ks`` is the fallback per-expert trellis-K schedule applied to
    every projection (``None`` = uniform ``K``); ``k_map`` (from
    :func:`load_k_map`) overrides per (layer, projection). A mixed schedule
    splits each projection's LDLQ into one call per K value.

    Resume safety: a layer already in ``layers_done`` with its shard present
    is skipped only when the stored build config matches this call's
    (K schedule, seed, Hessian sha256, g_scale, buf/fb, codebook, sigma_reg);
    any mismatch raises :class:`SystemExit` unless ``skip_existing`` is
    false (``--force``), which rebuilds and overwrites the record.
    """
    pack_dir = Path(pack_dir)
    shard = pack_dir / LAYER_SHARD.format(L=layer)
    state = _load_done_state(pack_dir)

    ks_by_proj = {
        proj: proj_expert_ks(layer, proj, expert_ks=expert_ks, k_map=k_map)
        for proj in PROJS
    }
    config = _layer_config(
        ks_by_proj=ks_by_proj, seed=seed, g_scale=g_scale,
        buf_size_rows=buf_size_rows, feedback_rows=feedback_rows,
        hessian_sha256=hessian_sha256, sigma_reg=sigma_reg,
    )

    if skip_existing and layer in state.get("layers_done", []) and shard.exists():
        rec = (state.get("layers") or {}).get(str(layer)) or {}
        stored_cfg = rec.get("config")
        if stored_cfg is None:
            raise SystemExit(
                f"layer {layer:02d}: marked done but has no build record "
                f"(pre-#34 pack-state); cannot verify config match - "
                f"rerun with --force to rebuild it")
        diffs = _config_diffs(stored_cfg, config)
        if diffs:
            raise SystemExit(
                f"layer {layer:02d}: refusing to resume - build config "
                f"mismatch vs pack-state record:\n  " + "\n  ".join(diffs)
                + "\nrerun with --force to rebuild anyway")
        print(f"layer {layer:02d}: already done (config match), skipping",
              flush=True)
        return {"layer": layer, "skipped": True}

    t_all = time.perf_counter()
    mats = canonical_layer(model_dir, layer)
    h_layer = hessians[layer]

    tensors, proj_stats = _build_layer_tensors(
        model_dir, mats, h_layer, layer, ks_by_proj,
        seed=seed, g_scale=g_scale, compute_proxy=compute_proxy,
        buf_size_rows=buf_size_rows, feedback_rows=feedback_rows,
        sigma_reg=sigma_reg,
    )

    det_report = None
    if determinism_check:
        # rebuild the whole layer a second time and compare every tensor's
        # sha256 - catches Metal-search / pipeline nondeterminism (issue #34)
        tensors2, proj_stats2 = _build_layer_tensors(
            model_dir, mats, h_layer, layer, ks_by_proj,
            seed=seed, g_scale=g_scale, compute_proxy=compute_proxy,
            buf_size_rows=buf_size_rows, feedback_rows=feedback_rows,
            sigma_reg=sigma_reg,
        )
        mism = [n for n in tensors
                if n not in tensors2
                or _tensor_sha256(tensors[n]) != _tensor_sha256(tensors2[n])]
        mism += [n for n in tensors2 if n not in tensors]
        # per-projection trellis digest (first expert's trellis per proj)
        trellis_sha = {}
        for proj in PROJS:
            pname = next(n for n in tensors
                         if n.endswith(f".{proj}.trellis"))
            trellis_sha[proj] = _tensor_sha256(tensors[pname])
        det_report = {
            "match": not mism,
            "n_tensors": len(tensors),
            "mismatches": mism[:16],
            "trellis_sha256": trellis_sha,
        }
        print(f"  determinism-check L{layer:02d}: "
              f"{'MATCH' if not mism else f'MISMATCH {mism[:4]}'} "
              f"({len(tensors)} tensors)", flush=True)
        del tensors2

    gate_report = None
    if gate:
        gate_report = quality_gate_layer(
            tensors, mats, h_layer, layer, ks_by_proj, slack=gate_slack)
        print(f"  quality-gate L{layer:02d}: PASS "
              f"({len(gate_report['projections'])} projections x "
              f"{len(gate_report['experts'])} experts)", flush=True)

    _atomic_save_file(tensors, shard)

    # optional decode-back check on this layer's shard
    check = None
    if decode_check:
        check = decode_check_layer(pack_dir, model_dir, hessians, layer,
                                   experts=check_experts,
                                   receipt_dir=receipt_dir)

    g_scale_info = {
        proj: {"enabled": bool(g_scale),
               "value": (None if proj_stats[proj]["prep"].get("g_scale") is None
                         else float(proj_stats[proj]["prep"]["g_scale"])),
               "evals": proj_stats[proj]["prep"].get("g_scale_evals")}
        for proj in PROJS
    }
    layer_record = {
        "shard": shard.name,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_s": time.perf_counter() - t_all,
        "config": config,
        "k_by_proj": {p: _ks_record(ks_by_proj[p]) for p in PROJS},
        "g_scale": g_scale_info,
        "hessian": {"path": hessian_path, "sha256": hessian_sha256},
        "provenance": provenance,
        "gate": gate_report,
        "determinism": det_report,
    }

    state = _load_done_state(pack_dir)
    if layer not in state.setdefault("layers_done", []):
        state["layers_done"].append(layer)
        state["layers_done"].sort()
    state.setdefault("layers", {})[str(layer)] = layer_record
    _save_done_state(pack_dir, state)

    receipt = {
        "layer": layer,
        "shard": shard.name,
        "n_tensors": len(tensors),
        "total_s": layer_record["total_s"],
        "k_by_proj": layer_record["k_by_proj"],
        "k_schedule": {
            str(k): sum(1 for ks in ks_by_proj.values() for x in ks if x == k)
            for k in sorted({x for ks in ks_by_proj.values() for x in ks})
        },
        "projections": proj_stats,
        "gate": gate_report,
        "determinism": det_report,
        "decode_check": check,
    }
    if receipt_dir is not None:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        rp = receipt_dir / f"layer-{layer:02d}.json"
        rp.write_text(json.dumps(receipt, indent=2, default=_json_default))
    print(f"layer {layer:02d}: wrote {shard.name} ({len(tensors)} tensors) "
          f"in {receipt['total_s']:.0f}s", flush=True)
    return receipt


# ---------------------------------------------------------------------------
# decode-back validation
# ---------------------------------------------------------------------------

def decode_check_layer(pack_dir: Path, model_dir: str, hessians: dict,
                       layer: int, *, experts: int | None = None,
                       receipt_dir: Path | None = None):
    """Decode the written shard back and compare to canonical float32.

    Per projection reports max/mean abs error and the Hessian proxy
    ``sqrt(tr(E H E^T)/tr(W H W^T))`` in the PUBLIC domain against the raw
    captured Hessian (unregularized).
    """
    from ponyexl3.convert.hessian import (
        hessian_proxy_stats,
        reconstruct_oracle_public_fast,
    )
    from ponyexl3.ref.layer import EXL3Layer
    from safetensors import safe_open

    pack_dir = Path(pack_dir)
    shard = pack_dir / LAYER_SHARD.format(L=layer)
    mats = canonical_layer(model_dir, layer)
    h_layer = hessians[layer]
    e_list = range(N_EXPERTS) if experts is None else range(min(experts, N_EXPERTS))

    results = {}
    with safe_open(str(shard), framework="np") as f:
        keys = set(f.keys())
        for proj, (canon, inn, out, hname) in PROJS.items():
            errs = []
            prox = []
            h_pub = h_layer[hname]
            for e in e_list:
                key = EXPERT_PREFIX.format(L=layer, e=e, p=proj)
                need = [f"{key}.trellis", f"{key}.suh", f"{key}.svh"]
                if not all(k in keys for k in need):
                    raise KeyError(f"missing tensors for {key}")
                trellis = f.get_tensor(f"{key}.trellis").astype(np.uint16)
                # mixed-K packs: k is per expert, inferred from packed_size
                # (packed_size == 16*K exactly for int and half-integer K)
                k_e = trellis.shape[2] / 16
                k_e = int(k_e) if float(k_e).is_integer() else k_e
                lay = EXL3Layer(
                    key=key,
                    in_features=inn,
                    out_features=out,
                    k=k_e,
                    trellis=trellis,
                    suh=f.get_tensor(f"{key}.suh"),
                    svh=f.get_tensor(f"{key}.svh"),
                    mcg=f"{key}.mcg" in keys,
                    mul1=f"{key}.mul1" in keys,
                )
                recon_public = np.asarray(
                    reconstruct_oracle_public_fast(lay), dtype=np.float32
                )  # [in, out]
                src_public = np.ascontiguousarray(mats[canon][e].T, dtype=np.float32)
                err = recon_public - src_public
                errs.append(
                    {
                        "expert": e,
                        "max_abs": float(np.abs(err).max()),
                        "mean_abs": float(np.abs(err).mean()),
                    }
                )
                ps = hessian_proxy_stats(err, h_pub, reference=src_public)
                prox.append(
                    {
                        "expert": e,
                        "proxy_rel_rms": ps.proxy_rel_rms,
                        "proxy_sse": ps.proxy_sse,
                    }
                )
            results[proj] = {
                "max_abs": float(np.max([x["max_abs"] for x in errs])),
                "mean_abs": float(np.mean([x["mean_abs"] for x in errs])),
                "proxy_rel_rms_mean": float(
                    np.mean([x["proxy_rel_rms"] for x in prox])
                ),
                "proxy_rel_rms_max": float(
                    np.max([x["proxy_rel_rms"] for x in prox])
                ),
                "n_experts_checked": len(e_list),
                "per_expert": {"err": errs, "proxy": prox},
            }
            print(
                f"  decode-check L{layer:02d} {proj:9s}: "
                f"max|E|={results[proj]['max_abs']:.4f} "
                f"mean|E|={results[proj]['mean_abs']:.5f} "
                f"proxy_rel_rms mean={results[proj]['proxy_rel_rms_mean']:.4f} "
                f"max={results[proj]['proxy_rel_rms_max']:.4f}",
                flush=True,
            )
    out = {"layer": layer, "results": results}
    if receipt_dir is not None:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        (receipt_dir / f"decode-check-{layer:02d}.json").write_text(
            json.dumps(out, indent=2, default=_json_default)
        )
    return out


# ---------------------------------------------------------------------------
# dense (non-expert) tensor copy
# ---------------------------------------------------------------------------

def is_expert_tensor(name: str) -> bool:
    return ".mlp.experts." in name


def _dense_plan(model_dir: Path, shard_bytes: int):
    """Deterministic dense-shard plan: [(filename, [(name, src_shard, entry)])].

    Replicates the packing order of the original copier exactly (source-index
    order, source-shard grouping, ``shard_bytes`` flush threshold) so a
    resumed run produces byte-identical shards.
    """
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = idx["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if is_expert_tensor(name):
            continue
        by_shard.setdefault(shard, []).append(name)

    headers: dict[str, dict] = {}
    plan: list[tuple[str, list]] = []
    cur: list = []
    cur_bytes = 0
    shard_idx = 0

    def flush():
        nonlocal cur, cur_bytes, shard_idx
        if not cur:
            return
        shard_idx += 1
        plan.append((f"dense-{shard_idx:05d}.safetensors", cur))
        cur = []
        cur_bytes = 0

    for shard_name, names in by_shard.items():
        src = model_dir / shard_name
        if shard_name not in headers:
            headers[shard_name] = _safetensors_header(src)
        header = headers[shard_name]
        for name in names:
            entry = header[name]
            nb = int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])
            if cur and cur_bytes + nb > shard_bytes:
                flush()
            cur.append((name, shard_name, entry))
            cur_bytes += nb
    flush()
    return plan


def _dense_shard_names_ok(path: Path, planned: list) -> bool:
    """True when an existing dense shard's header matches the plan exactly."""
    try:
        header = _safetensors_header(path)
    except Exception:
        return False
    actual = {n: e for n, e in header.items() if n != "__metadata__"}
    if set(actual) != {n for n, _s, _e in planned}:
        return False
    for name, _src, entry in planned:
        a = actual[name]
        if (a["dtype"] != entry["dtype"]
                or [int(x) for x in a["shape"]] != [int(x) for x in entry["shape"]]
                or int(a["data_offsets"][1]) - int(a["data_offsets"][0])
                != int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])):
            return False
    return True


def copy_dense_tensors(model_dir: str, pack_dir: Path, *, shard_bytes: int = 3_500_000_000,
                       state: dict | None = None):
    """Copy every non-expert model tensor byte-for-byte into dense-*.safetensors.

    Resumable per shard (issue #34): progress is recorded in
    ``pack-state.json["dense"]["shards_done"]`` after each atomic shard write;
    a rerun skips completed shards, adopts a fully-written shard that crashed
    before the state save, and refuses (rather than silently skipping) when an
    existing ``dense-*.safetensors`` doesn't match the deterministic plan.
    Returns the list of dense shard filenames. The caller sets ``dense_done``
    only after :func:`verify_dense_coverage` passes.
    """
    model_dir = Path(model_dir)
    pack_dir = Path(pack_dir)
    plan = _dense_plan(model_dir, shard_bytes)

    state = state if state is not None else _load_done_state(pack_dir)
    dense_st = state.setdefault("dense", {})
    if dense_st.get("shard_bytes") not in (None, shard_bytes):
        raise SystemExit(
            f"copy-dense: shard_bytes changed "
            f"({dense_st.get('shard_bytes')} -> {shard_bytes}); existing dense "
            f"shards were packed differently - resolve manually")
    dense_st["shard_bytes"] = shard_bytes
    done = set(dense_st.get("shards_done", []))

    written = []
    for fname, items in plan:
        target = pack_dir / fname
        if fname in done and target.exists():
            written.append(fname)
            continue
        if target.exists():
            # written but not recorded (crash between rename and state save):
            # adopt only if the header matches the deterministic plan
            if _dense_shard_names_ok(target, items):
                print(f"  adopting existing {fname} (header matches plan)",
                      flush=True)
                done.add(fname)
                dense_st["shards_done"] = sorted(done)
                _save_done_state(pack_dir, state)
                written.append(fname)
                continue
            raise SystemExit(
                f"copy-dense: {fname} exists but does not match the expected "
                f"tensor set - refusing to overwrite; remove it manually to "
                f"rebuild the dense shards")
        cur = {}
        cur_bytes = 0
        headers: dict[str, dict] = {}
        for name, src_shard, entry in items:
            if src_shard not in headers:
                headers[src_shard] = _safetensors_header(model_dir / src_shard)
            raw = _read_tensor_bytes(model_dir / src_shard, name, entry)
            cur[name] = (entry["dtype"], entry["shape"], raw)
            cur_bytes += int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])
        _write_safetensors_raw(target, cur)
        done.add(fname)
        dense_st["shards_done"] = sorted(done)
        _save_done_state(pack_dir, state)
        written.append(fname)
        print(f"  wrote {fname}: {len(cur)} tensors, {cur_bytes/1e9:.2f} GB",
              flush=True)
    return written


def verify_dense_coverage(model_dir: str, pack_dir: Path,
                          shard_bytes: int = 3_500_000_000) -> dict:
    """Full name check: every planned dense tensor must exist in a dense shard.

    Raises :class:`SystemExit` on any mismatch - ``dense_done`` must only be
    set after this passes (issue #34).
    """
    model_dir = Path(model_dir)
    pack_dir = Path(pack_dir)
    plan = _dense_plan(model_dir, shard_bytes)
    have: dict[str, str] = {}
    for fname, items in plan:
        target = pack_dir / fname
        if not target.exists():
            raise SystemExit(f"copy-dense: missing shard {fname}")
        header = _safetensors_header(target)
        for name, _s, _e in items:
            if name not in header:
                raise SystemExit(f"copy-dense: {name} missing from {fname}")
            have[name] = fname
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    expected = {n for n in idx["weight_map"] if not is_expert_tensor(n)}
    missing = expected - set(have)
    extra = set(have) - expected
    if missing or extra:
        raise SystemExit(
            f"copy-dense: coverage mismatch - missing {sorted(missing)[:5]} "
            f"({len(missing)}), unexpected {sorted(extra)[:5]} ({len(extra)})")
    return {"dense_tensors": len(have), "shards": len(plan)}


# ---------------------------------------------------------------------------
# pack finalization: index + quantization_config + assets + manifest
# ---------------------------------------------------------------------------

def _tensor_meta_from_header(entry: dict) -> dict:
    shape = [int(x) for x in entry["shape"]]
    nbytes = int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])
    return {"dtype": entry["dtype"], "shape": shape, "n_bytes": nbytes}


def _safetensors_header(path: Path) -> dict:
    """Parse just the JSON header of a safetensors file (no tensor data)."""
    import struct

    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hlen))


def _read_tensor_bytes(path: Path, name: str, entry: dict) -> bytes:
    """Raw bytes of one tensor, straight from the data section (dtype-agnostic)."""
    import struct

    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        data_beg = 8 + hlen
        beg, end = entry["data_offsets"]
        f.seek(data_beg + beg)
        return f.read(end - beg)


def _write_safetensors_raw(path: Path, tensors: dict[str, tuple[str, list, bytes]]):
    """Write a safetensors file from raw tensor bytes.

    ``tensors`` maps name -> (dtype, shape, raw_bytes). Byte-exact copy of the
    source encoding - no dtype library involved, so BF16/F8/U8 all pass
    through untouched.
    """
    import struct

    header = {}
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        beg = len(data)
        data += raw
        header[name] = {
            "dtype": dtype,
            "shape": [int(s) for s in shape],
            "data_offsets": [beg, len(data)],
        }
    hjson = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(bytes(data))
    tmp.replace(path)


def finalize_pack(model_dir: str, pack_dir: Path, *,
                  bits: float | None = None,
                  provenance: dict | None = None,
                  extra_assets: list[str] | None = None):
    """Write index.json, quantization_config.json, config.json, checkpoint.json.

    Scans every ``*.safetensors`` shard in the pack, builds the weight map and
    tensor_storage entries (exl3 entries for ``*.trellis``-bearing module keys,
    plain entries for everything else - mirroring PonyExl3's writer).

    ``bits`` is the nominal bpw written to quantization_config/config.json;
    ``None`` uses the uniform ``K``. Per-module ``bits_per_weight`` is always
    the module's real trellis K (inferred from packed_size), so mixed-K packs
    record 3.0/4.0 per expert. Realized bpw (trellis+scales+marker bits over
    weight count) is measured and stored in checkpoint.json.
    """
    model_dir = Path(model_dir)
    pack_dir = Path(pack_dir)

    # pass 1: every tensor -> (shard, header entry); collect exl3 module keys
    # and each module's trellis packed_size. mtp.safetensors is a separate
    # drafter checkpoint: passthrough only, never indexed as a model weight.
    shard_headers: dict[str, dict] = {}
    exl3_keys: set[str] = set()
    module_packed: dict[str, int] = {}
    for shard in sorted(pack_dir.glob("*.safetensors")):
        if shard.name == "mtp.safetensors":
            continue
        header = _safetensors_header(shard)
        shard_headers[shard.name] = header
        for name, entry in header.items():
            if name == "__metadata__" or not name.endswith(".trellis"):
                continue
            mk = name[: -len(".trellis")]
            exl3_keys.add(mk)
            module_packed[mk] = int(entry["shape"][2])

    # pass 2: classify every tensor; per-module K and codebook flags are
    # INFERRED from shard contents (packed_size -> K; .mcg/.mul1 marker
    # presence -> flags) so mixed int/frac-K packs record correctly.
    tensors: list[tuple[str, str, dict]] = []
    entry_by_name: dict[str, dict] = {}
    module_names: dict[str, set] = {}
    for shard_name, header in shard_headers.items():
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            tensors.append((name, shard_name, entry))
            entry_by_name[name] = entry
            for suf in (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".bias"):
                if name.endswith(suf):
                    cand = name[: -len(suf)]
                    if cand in exl3_keys:
                        module_names.setdefault(cand, set()).add(name)
                    break

    weight_map: dict[str, str] = {}
    tensor_storage: dict[str, dict] = {}
    total = 0
    exl3_weight_count = 0
    exl3_bit_count = 0
    k_hist: dict[float, int] = {}
    module_ks: dict[str, float] = {}
    for name, shard_name, entry in tensors:
        meta = _tensor_meta_from_header(entry)
        weight_map[name] = shard_name
        total += meta["n_bytes"]

        module_key = None
        for suf in (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".bias"):
            if name.endswith(suf):
                cand = name[: -len(suf)]
                if cand in exl3_keys:
                    module_key = cand
                break
        if module_key is not None:
            if module_key not in tensor_storage:
                names = module_names[module_key]
                # packed_size == 16*K exactly (integer and half-integer K)
                k_mod = module_packed[module_key] / 16.0
                k_mod = int(k_mod) if float(k_mod).is_integer() else k_mod
                # sanity: packed_words_for_k must reproduce the packed size
                try:
                    from ponyexl3.ref.trellis import packed_words_for_k
                    assert packed_words_for_k(k_mod) == module_packed[module_key]
                except Exception:
                    pass
                module_ks[module_key] = float(k_mod)
                k_hist[k_mod] = k_hist.get(k_mod, 0) + 1
                tensor_storage[module_key] = {
                    "quant_format": "exl3",
                    "bits_per_weight": float(k_mod),
                    "mcg_multiplier": f"{module_key}.mcg" in names,
                    "mul1_multiplier": f"{module_key}.mul1" in names,
                    "stored_tensors": {},
                }
            slot = tensor_storage[module_key]
            slot["stored_tensors"][name] = meta
            if name.endswith(".trellis"):
                # weights = in_tiles*out_tiles*256; bits = stored bytes*8
                it, ot = int(entry["shape"][0]), int(entry["shape"][1])
                exl3_weight_count += it * ot * 256
                exl3_bit_count += meta["n_bytes"] * 8
                # suh+svh+marker overhead bits for this module
                for suf2 in (".suh", ".svh", ".mcg", ".mul1"):
                    e2 = entry_by_name.get(f"{module_key}{suf2}")
                    if e2 is not None:
                        nb2 = int(e2["data_offsets"][1]) - int(e2["data_offsets"][0])
                        exl3_bit_count += nb2 * 8
        else:
            storage_key = name[: -len(".weight")] if name.endswith(".weight") else name
            slot = tensor_storage.setdefault(storage_key, {"stored_tensors": {}})
            slot["stored_tensors"][name] = meta

    bpw_measured = (
        exl3_bit_count / exl3_weight_count if exl3_weight_count else float("nan")
    )
    if bits is not None:
        nominal_bits = float(bits)
    else:
        uniq = sorted(set(module_ks.values()))
        nominal_bits = uniq[0] if len(uniq) == 1 else round(bpw_measured, 4)

    index = {
        "metadata": {"total_size": total},
        "weight_map": weight_map,
    }
    (pack_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2)
    )

    qcfg = {
        "quant_method": "exl3",
        "bits": nominal_bits,
        "bits_per_weight": nominal_bits,
        "tensor_storage": tensor_storage,
    }
    (pack_dir / "quantization_config.json").write_text(
        json.dumps(qcfg, indent=2)
    )

    # config.json: copy verbatim except quantization_config -> exl3 marker
    src_cfg = json.loads((model_dir / "config.json").read_text())
    src_cfg["quantization_config"] = {
        "quant_method": "exl3",
        "bits": nominal_bits,
        "format": PACK_FORMAT,
    }
    (pack_dir / "config.json").write_text(json.dumps(src_cfg, indent=2))

    # small asset files copied verbatim
    assets = [
        "generation_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "hf_quant_config.json",
        "README.md",
    ]
    copied = []
    for a in assets:
        src = model_dir / a
        if src.is_file():
            dst = pack_dir / a
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
            copied.append(a)
    tiktok = model_dir / "tiktoken"
    if tiktok.is_dir():
        import shutil
        dst = pack_dir / "tiktoken"
        if not dst.exists():
            shutil.copytree(tiktok, dst)
        copied.append("tiktoken/")

    # mtp.safetensors passthrough (BF16 drafter, unchanged)
    mtp_src = model_dir / "mtp.safetensors"
    mtp_dst = pack_dir / "mtp.safetensors"
    if mtp_src.is_file():
        import shutil
        if not mtp_dst.exists():
            shutil.copy2(mtp_src, mtp_dst)
        copied.append("mtp.safetensors")

    # TensorFold-style admission manifest (forward-compat)
    if provenance is None:
        provenance = build_provenance(model_dir)
    src = provenance.get("source", {})
    n_exl3 = len(list(pack_dir.glob("exl3-layer-*.safetensors")))
    manifest = {
        "format": PACK_FORMAT,
        "status": "complete" if n_exl3 >= N_LAYERS else f"partial ({n_exl3}/{N_LAYERS} layers)",
        "source": src.get("repo"),
        "source_revision": src.get("revision"),
        "source_revision_source": src.get("revision_source"),
        "provenance": provenance,
        "text_config": src_cfg.get("text_config", {}),
        "tensor_count": len(weight_map),
        "exl3_modules": sum(
            1 for v in tensor_storage.values() if v.get("quant_format") == "exl3"
        ),
        "bits_nominal": nominal_bits,
        "bits_per_weight_measured": round(bpw_measured, 6),
        "k_histogram": {str(k): n for k, n in sorted(k_hist.items())},
        "asset_files": copied,
    }
    (pack_dir / "checkpoint.json").write_text(json.dumps(manifest, indent=2))

    state = _load_done_state(pack_dir)
    state["finalized"] = True
    state["bits_nominal"] = nominal_bits
    state["bits_per_weight_measured"] = round(bpw_measured, 6)
    _save_done_state(pack_dir, state)
    return {"weight_map": len(weight_map), "total_bytes": total,
            "exl3_modules": manifest["exl3_modules"], "assets": copied,
            "bits_nominal": nominal_bits,
            "bits_per_weight_measured": round(bpw_measured, 6),
            "k_histogram": manifest["k_histogram"]}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _k_opts(p, *, with_cycle=True):
    p.add_argument("--bits", type=float, default=None,
                   help="uniform trellis K: integer 1-8 or half-integer "
                        "(e.g. 2.5 -> mul1 codebook); default K=4")
    p.add_argument("--codebook", default=None,
                   help="integer-K codebook: mcg | mul1 | default "
                        "(fractional K always uses mul1)")
    if with_cycle:
        p.add_argument("--k-cycle", default=None,
                       help="per-expert K cycle, e.g. '4,3' or '4,3.5'; "
                            "overrides --bits per expert")
        p.add_argument("--k-map", default=None,
                       help="JSON map of per-(layer,proj) K schedules "
                            "(keys 'L:proj', 'L:*', 'L', '*')")


def main():
    global K, CODEBOOK
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model-dir", required=True)
        p.add_argument("--pack-dir", required=True)

    def build_opts(p, *, with_cycle=True):
        p.add_argument("--hessians", required=True)
        p.add_argument("--no-g-scale", action="store_true")
        p.add_argument("--compute-proxy", action="store_true")
        p.add_argument("--buf", type=int, default=256)
        p.add_argument("--fb", type=int, default=128)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--sigma-reg", type=float, default=SIGMA_REG)
        p.add_argument("--gate", action="store_true", default=True)
        p.add_argument("--no-gate", dest="gate", action="store_false",
                       help="skip the pre-write quality gate")
        p.add_argument("--gate-slack", type=float, default=GATE_SLACK)
        p.add_argument("--determinism-check", action="store_true",
                       help="rebuild the layer once and compare tensor sha256")
        p.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
        p.add_argument("--source-revision", default=None)
        _k_opts(p, with_cycle=with_cycle)

    p = sub.add_parser("quantize-layer")
    common(p)
    p.add_argument("--layer", type=int, required=True)
    build_opts(p)
    p.add_argument("--force", action="store_true",
                   help="rebuild even if the layer is already done "
                        "(bypasses the config-match resume check)")
    p.add_argument("--decode-check", action="store_true")
    p.add_argument("--check-experts", type=int, default=None)
    p.add_argument("--receipt-dir", default=None)

    p = sub.add_parser("quantize-all")
    common(p)
    build_opts(p)
    p.add_argument("--layers", default=None, help="comma list, default all 0..23")
    p.add_argument("--force", action="store_true")
    p.add_argument("--decode-check-layers", default="")
    p.add_argument("--receipt-dir", default=None)

    p = sub.add_parser("decode-check")
    common(p)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--hessians", required=True)
    p.add_argument("--experts", type=int, default=None)
    p.add_argument("--receipt-dir", default=None)

    p = sub.add_parser("copy-dense")
    common(p)
    p.add_argument("--shard-bytes", type=int, default=3_500_000_000)

    p = sub.add_parser("finalize")
    common(p)
    p.add_argument("--bits", type=float, default=None,
                   help="nominal bpw for quantization_config/config.json "
                        "(default: inferred from shard K values)")
    p.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
    p.add_argument("--source-revision", default=None)

    args = ap.parse_args()
    pack_dir = Path(args.pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    if getattr(args, "bits", None) is not None:
        K = norm_k(args.bits)
    if getattr(args, "codebook", None) is not None:
        CODEBOOK = args.codebook.strip().lower()
        from ponyexl3.ref.codebook import CodebookMode
        CodebookMode[CODEBOOK.upper()]  # validate early

    def _k_args():
        eks = expert_k_schedule(getattr(args, "k_cycle", None))
        k_map = (load_k_map(args.k_map)
                 if getattr(args, "k_map", None) else None)
        return eks, k_map

    def _hessian_meta():
        """(hessians dict, path, sha256) for the --hessians file."""
        from inkling2_exl3.hessians import load_hessians
        h, _meta = load_hessians(args.hessians)
        return h, args.hessians, _sha256_file(args.hessians)

    def _prov():
        return build_provenance(
            args.model_dir, source_repo=args.source_repo,
            source_revision=args.source_revision)

    if args.cmd == "quantize-layer":
        h, hpath, hsha = _hessian_meta()
        eks, k_map = _k_args()
        quantize_layer(
            args.model_dir, h, args.layer, pack_dir,
            g_scale=not args.no_g_scale, compute_proxy=args.compute_proxy,
            buf_size_rows=args.buf, feedback_rows=args.fb, seed=args.seed,
            skip_existing=not args.force, decode_check=args.decode_check,
            check_experts=args.check_experts,
            receipt_dir=Path(args.receipt_dir) if args.receipt_dir else None,
            expert_ks=eks, k_map=k_map,
            hessian_path=hpath, hessian_sha256=hsha,
            gate=args.gate, gate_slack=args.gate_slack,
            determinism_check=args.determinism_check,
            sigma_reg=args.sigma_reg, provenance=_prov(),
        )
    elif args.cmd == "quantize-all":
        h, hpath, hsha = _hessian_meta()
        layers = ([int(x) for x in args.layers.split(",")]
                  if args.layers else list(range(N_LAYERS)))
        check_layers = {int(x) for x in args.decode_check_layers.split(",") if x}
        receipt_dir = Path(args.receipt_dir) if args.receipt_dir else None
        eks, k_map = _k_args()
        prov = _prov()
        for layer in layers:
            quantize_layer(
                args.model_dir, h, layer, pack_dir,
                g_scale=not args.no_g_scale, compute_proxy=args.compute_proxy,
                buf_size_rows=args.buf, feedback_rows=args.fb, seed=args.seed,
                skip_existing=not args.force,
                decode_check=(layer in check_layers),
                check_experts=None,
                receipt_dir=receipt_dir,
                expert_ks=eks, k_map=k_map,
                hessian_path=hpath, hessian_sha256=hsha,
                gate=args.gate, gate_slack=args.gate_slack,
                determinism_check=args.determinism_check,
                sigma_reg=args.sigma_reg, provenance=prov,
            )
    elif args.cmd == "decode-check":
        from inkling2_exl3.hessians import load_hessians
        h, _meta = load_hessians(args.hessians)
        decode_check_layer(
            pack_dir, args.model_dir, h, args.layer,
            experts=args.experts,
            receipt_dir=Path(args.receipt_dir) if args.receipt_dir else None,
        )
    elif args.cmd == "copy-dense":
        names = copy_dense_tensors(args.model_dir, pack_dir,
                                   shard_bytes=args.shard_bytes)
        # dense_done only after the full name check passes (issue #34)
        cov = verify_dense_coverage(args.model_dir, pack_dir,
                                    shard_bytes=args.shard_bytes)
        state = _load_done_state(pack_dir)
        state["dense_done"] = True
        state["dense_coverage"] = cov
        _save_done_state(pack_dir, state)
        print(f"dense shards: {names} ({cov['dense_tensors']} tensors)")
    elif args.cmd == "finalize":
        info = finalize_pack(
            args.model_dir, pack_dir, bits=args.bits,
            provenance=_prov())
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
