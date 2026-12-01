#!/usr/bin/env python3
"""V2 Zero-Bandwidth Budget Reallocation Encoder & Pack Re-Baker.

Re-encodes the three zero-decode-bandwidth components of a Stage 2 Design B pack
to free 531.7 MB for V2's 2.67 bpw EXL3 expert upgrade while shrinking all-in disk
footprint from 10.10 GB to 10.08 GB:

  1. Token embeddings (dense-00001.safetensors):
       model.llm.embed -> EXL3-K4 mcg (row-local FWHT-128, trellis I16 [12564, 144, 64],
       suh F16 [201024], svh F16 [2304], mcg I32 []; 23.44 dB SQNR, saving 245.6 MB).
       All 145 LLM attention + unembed linears remain untouched 128x128 OCP Block-FP8.
  2. Vision encoder (dense-00002.safetensors):
       All 140 vision backbone/projection linears -> ModelOpt NVFP4-4/6 (Four-Over-Six
       adaptive block scaling, group=16; >= 21.16 dB SQNR, saving 138.1 MB).
  3. Bundled DFlash2 r4 drafter (dflash2/model.safetensors):
       37 main linears + 2 candidate-selector codebooks -> ModelOpt NVFP4-4/6
       (codebooks at 21.21 / 21.19 dB SQNR, saving 148.0 MB vs r3). The 10 conv
       kernel projections remain untouched BF16.

Also supports emitting deterministic Python-to-Zig bit-exact contract test fixtures
(--emit-fixtures) and running a CPU round-trip self-test (--self-test).

Usage:
    # Re-encode a Stage 2 pack in place to V2 zero-BW schemas (use --use-viterbi-gpu on Apple Silicon):
    python scripts/07b_bake_v2_zero_bw.py --pack-dir ./work/packs/v2-preheal --use-viterbi-gpu

    # Emit bit-exact cross-language contract fixtures:
    python scripts/07b_bake_v2_zero_bw.py --emit-fixtures ./work/v2-contract-fixtures

    # Run pure-CPU unit self-test:
    python scripts/07b_bake_v2_zero_bw.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

_ST_DTYPE_BYTES = {
    "U8": 1, "I8": 1, "F8_E4M3": 1,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}


def read_st_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def write_st_raw(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> tuple[int, int]:
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    offset = 0
    order = sorted(tensors.keys())
    for name in order:
        dtype, shape, raw = tensors[name]
        if dtype in _ST_DTYPE_BYTES:
            n_elems = 1
            for d in shape:
                n_elems *= int(d)
            want_bytes = n_elems * _ST_DTYPE_BYTES[dtype]
            if len(raw) != want_bytes:
                raise ValueError(
                    f"Safetensors byte-size mismatch for {name}: {dtype} {shape} expects {want_bytes}B, got {len(raw)}B"
                )
        end = offset + len(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        offset = end
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for name in order:
            f.write(tensors[name][2])
    tmp.replace(path)
    return len(order), 8 + len(hdr_bytes) + offset


def read_st_raw(path: Path) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, str]]:
    hdr, data_start = read_st_header(path)
    meta = hdr.pop("__metadata__", {})
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with path.open("rb") as f:
        for name, info in hdr.items():
            b0, b1 = info["data_offsets"]
            f.seek(data_start + b0)
            out[name] = (info["dtype"], list(info["shape"]), f.read(b1 - b0))
    return out, meta


def rebuild_pack_index(pack_dir: Path) -> dict[str, Any]:
    shard_names = [
        fn
        for fn in ["dense-00001.safetensors", "dense-00002.safetensors"]
        + [f"exl3-layer-{layer:02d}.safetensors" for layer in range(24)]
        if (pack_dir / fn).is_file()
    ]
    weight_map: dict[str, str] = {}
    total_size = 0
    for fn in shard_names:
        hdr, _ = read_st_header(pack_dir / fn)
        hdr.pop("__metadata__", None)
        for k, meta in hdr.items():
            weight_map[k] = fn
            b0, b1 = meta["data_offsets"]
            total_size += int(b1 - b0)
    idx_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (pack_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")
    return idx_obj


def _e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for i in range(256):
        if (i & 0x7F) == 0x7F:
            lut[i] = np.nan
        else:
            v = np.frombuffer(struct.pack("<H", (i & 0x7F) << 7), dtype=np.float16).astype(np.float32)[0] * 256.0
            lut[i] = -v if (i & 0x80) else v
    return lut


_E4M3_LUT = _e4m3_lut()
_E4M3_POS = _E4M3_LUT[:127]
_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_ALL = np.concatenate([_E2M1_POS, -_E2M1_POS])


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    sign = (x32 < 0).astype(np.uint8) << 7
    ax = np.clip(np.abs(x32), 0.0, 448.0)
    idx = np.searchsorted(_E4M3_POS, ax, side="left")
    idx = np.clip(idx, 0, 126)
    lo = np.maximum(idx - 1, 0)
    d_hi = np.abs(_E4M3_POS[idx] - ax)
    d_lo = np.abs(_E4M3_POS[lo] - ax)
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & ((lo & 1) == 0))
    mag = np.where(pick_lo, lo, idx).astype(np.uint8)
    mag = np.where(ax == 0.0, np.uint8(0), mag)
    return sign | mag


def f32_to_e2m1(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    sign = (x32 < 0).astype(np.uint8) << 3
    ax = np.clip(np.abs(x32), 0.0, 6.0)
    idx = np.searchsorted(_E2M1_POS, ax, side="left")
    idx = np.clip(idx, 0, 7)
    lo = np.maximum(idx - 1, 0)
    d_hi = np.abs(_E2M1_POS[idx] - ax)
    d_lo = np.abs(_E2M1_POS[lo] - ax)
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & ((lo & 1) == 0))
    mag = np.where(pick_lo, lo, idx).astype(np.uint8)
    return sign | mag


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def encode_nvfp4_fouroversix(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Encode a 2D float32 matrix to ModelOpt NVFP4 using Four-Over-Six adaptive block scaling."""
    w = np.asarray(w_f32, dtype=np.float32)
    n, k = w.shape
    assert k > 0 and k % 16 == 0, f"NVFP4 requires k % 16 == 0, got {w.shape}"
    amax = float(np.max(np.abs(w)))
    global_scale = float(np.float32(max(amax / (6.0 * 448.0), 1e-12)))
    wb = w.reshape(n, k // 16, 16)
    bmax = np.max(np.abs(wb), axis=-1)

    best_q = best_sc = best_dq = None
    best_err = np.full(bmax.shape, np.inf, dtype=np.float32)
    for max_code in (6.0, 4.0):
        s_raw = np.clip(bmax / (max_code * global_scale), 0.0, 448.0)
        s_u8 = f32_to_e4m3fn(s_raw)
        s_eff = _E4M3_LUT[s_u8].astype(np.float32) * np.float32(global_scale)
        inv = np.where(s_eff > 0.0, 1.0 / s_eff, 0.0)[..., None]
        q = f32_to_e2m1(wb * inv)
        dq = (_E2M1_ALL[q] * _E4M3_LUT[s_u8][..., None]) * np.float32(global_scale)
        err = np.mean((wb - dq) ** 2, axis=-1)
        if best_q is None:
            best_q, best_sc, best_dq, best_err = q, s_u8, dq, err
        else:
            better = err < best_err
            best_q = np.where(better[..., None], q, best_q)
            best_sc = np.where(better, s_u8, best_sc)
            best_dq = np.where(better[..., None], dq, best_dq)
            best_err = np.where(better, err, best_err)

    packed = (best_q[..., 0::2] | (best_q[..., 1::2] << np.uint8(4))).astype(np.uint8).reshape(n, k // 2)
    deq = best_dq.reshape(n, k).astype(np.float32)
    sqnr = float(10.0 * math.log10((float(np.mean(w ** 2)) + 1e-30) / (float(np.mean((w - deq) ** 2)) + 1e-30)))
    return np.ascontiguousarray(packed), np.ascontiguousarray(best_sc.astype(np.uint8)), global_scale, deq, sqnr


def decode_nvfp4_matrix_f32(codes_u8: np.ndarray, scales_u8: np.ndarray, global_scale: float) -> np.ndarray:
    """Exact ModelOpt NVFP4 -> float32 decoder matching TensorFold."""
    n, half_k = codes_u8.shape
    k = half_k * 2
    assert k % 16 == 0 and scales_u8.shape == (n, k // 16)
    lo = _E2M1_ALL[codes_u8 & np.uint8(0x0F)]
    hi = _E2M1_ALL[(codes_u8 >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.empty((n, k), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = _E4M3_LUT[scales_u8][:, :, None]
    return ((vals.reshape(n, k // 16, 16) * sc) * np.float32(global_scale)).reshape(n, k)


def dequant_nvfp4_strip_bf16_u16(codes_u8: np.ndarray, scales_u8: np.ndarray, global_scale: float) -> np.ndarray:
    n, half_k = codes_u8.shape
    k = half_k * 2
    ng = k // 16
    e2m1_f64 = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float64,
    )
    lo = codes_u8 & np.uint8(0x0F)
    hi = codes_u8 >> np.uint8(4)
    q = np.empty((n, k), dtype=np.uint8)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    sc_f64 = _E4M3_LUT[scales_u8].astype(np.float64)
    g_f64 = float(np.float32(global_scale))
    vals_f32 = ((e2m1_f64[q].reshape(n, ng, 16) * sc_f64[:, :, None]) * g_f64).reshape(n, k).astype(np.float32)
    return f32_to_bf16_u16(vals_f32)


def encode_fp8_1x128_f16(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    w = np.asarray(w_f32, dtype=np.float32)
    n, k = w.shape
    assert k > 0 and k % 128 == 0, f"1x128 FP8 requires k % 128 == 0, got {w.shape}"
    kb = k // 128
    wb = w.reshape(n, kb, 128)
    amax = np.max(np.abs(wb), axis=-1)
    scales_f16 = np.clip(amax / 448.0, 1e-6, 65504.0).astype(np.float16)
    sc_f32 = scales_f16.astype(np.float32)
    q_u8 = f32_to_e4m3fn(wb / sc_f32[..., None]).reshape(n, k)
    deq = (_E4M3_LUT[q_u8].reshape(n, kb, 128) * sc_f32[..., None]).reshape(n, k).astype(np.float32)
    sqnr = float(10.0 * math.log10((float(np.mean(w ** 2)) + 1e-30) / (float(np.mean((w - deq) ** 2)) + 1e-30)))
    return np.ascontiguousarray(q_u8), np.ascontiguousarray(scales_f16), deq, sqnr


def _exl3_codebook_lut(codebook: str) -> np.ndarray:
    s_all = np.arange(65536, dtype=np.uint32)
    if codebook == "mul1":
        x = (s_all * np.uint32(0x83DCD12D)) & np.uint32(0xFFFFFFFF)
        h = (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)).astype(np.float64)
        sc = float(np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0])
        bi = float(np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0])
        return (h * sc + bi).astype(np.float16).astype(np.float32)
    x = (
        (s_all * np.uint32(0xCBAC1FED)) & np.uint32(0xFFFFFFFF)
        if codebook == "mcg"
        else ((s_all * np.uint32(89226354) + np.uint32(64248484)) & np.uint32(0xFFFFFFFF))
    )
    m = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (m & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = ((m >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    return (lo + hi).astype(np.float16).astype(np.float32)


def _fwht128_rows(x: np.ndarray) -> np.ndarray:
    n, hidden = x.shape
    assert hidden % 128 == 0
    y = x.astype(np.float32, copy=True).reshape(n, hidden // 128, 128)
    step = 1
    while step < 128:
        y = y.reshape(n, hidden // 128, 128 // (2 * step), 2, step)
        u = y[..., 0, :].copy()
        v = y[..., 1, :]
        y[..., 0, :] = u + v
        y[..., 1, :] = u - v
        step *= 2
    return y.reshape(n, hidden)


def decode_exl3_embed_matrix_f32(
    trellis_i16: np.ndarray,
    svh_f16: np.ndarray,
    suh_f16: np.ndarray,
    codebook: str = "mcg",
) -> np.ndarray:
    """Exact row-local EXL3 embedding table -> float32 decoder matching TensorFold."""
    tr, tc, tile_words = trellis_i16.shape
    vocab, hidden = tr * 16, tc * 16
    assert hidden % 128 == 0 and tile_words % 8 == 0
    halves = tile_words // 8
    ring = 128 * halves
    nw = 4 * halves

    w_u16 = trellis_i16.view(np.uint16).reshape(tr, tc, nw, 2)
    words32 = w_u16[..., 0].astype(np.uint32) | (w_u16[..., 1].astype(np.uint32) << np.uint32(16))
    cb_lut = _exl3_codebook_lut(codebook)

    out = np.empty((tr, 16, tc, 16), dtype=np.float32)
    for r in range(16):
        for c in range(16):
            lane = ((c & 7) << 2) | ((r >> 1) & 3)
            elem = ((c >> 3) << 2) | ((r >> 3) << 1) | (r & 1)
            pos = (lane << 3) | elem
            end = ((pos + 1) * halves - ((halves & 1) and ((pos + 1) & 1))) // 2
            start = (end + ring - 16) % ring
            wi = start // 32
            off = start % 32
            nxt = 0 if (wi + 1 == nw) else (wi + 1)
            w0 = words32[:, :, wi]
            w1 = words32[:, :, nxt]
            if off == 0:
                st = (w0 >> np.uint32(16)) & np.uint32(0xFFFF)
            elif off <= 16:
                st = ((w0 << np.uint32(off)) >> np.uint32(16)) & np.uint32(0xFFFF)
            else:
                st = (((w0 << np.uint32(off)) | (w1 >> np.uint32(32 - off))) >> np.uint32(16)) & np.uint32(0xFFFF)
            out[:, r, :, c] = cb_lut[st]

    mat = _fwht128_rows(out.reshape(vocab, hidden))
    mat *= np.float32(0.08838834764831845)
    mat *= svh_f16.astype(np.float32)[None, :]
    mat *= suh_f16.astype(np.float32)[:, None]
    return mat


def encode_exl3_embed_k4_mcg(
    w_f32: np.ndarray,
    *,
    codebook: str = "mcg",
    use_viterbi_gpu: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Encode an embedding matrix [vocab, hidden] to row-local EXL3-K4 mcg."""
    w = np.asarray(w_f32, dtype=np.float32)
    vocab, hidden = w.shape
    assert vocab % 16 == 0 and hidden % 128 == 0
    tr, tc = vocab // 16, hidden // 16

    row_rms = np.sqrt(np.mean(w ** 2, axis=1) + 1e-12)
    suh_f16 = np.clip(row_rms, 1e-4, 65504.0).astype(np.float16)
    svh_f16 = np.ones((hidden,), dtype=np.float16)

    inv_sqrt128 = np.float32(0.08838834764831845)
    w_norm = w / suh_f16.astype(np.float32)[:, None]
    w_rot = _fwht128_rows(w_norm) * inv_sqrt128

    if use_viterbi_gpu:
        from ponyexl3.convert.direct import quantize_inner_matrix_direct
        from ponyexl3.convert.regularize import g_scale_gss, sample_tile_matrix
        from ponyexl3.ref.codebook import CodebookMode

        cb_mode = (
            CodebookMode.MCG
            if codebook == "mcg"
            else (CodebookMode.MUL1 if codebook == "mul1" else CodebookMode.DEFAULT)
        )
        sample = sample_tile_matrix(w_rot, width=4)

        def _score_g(s: float) -> float:
            _p, _st, rec = quantize_inner_matrix_direct(
                sample * np.float32(s), k=4, cb=cb_mode, search_backend="metal", return_states=False
            )
            d = rec / np.float32(s) - sample
            return float(np.mean(d * d, dtype=np.float64))

        gss = g_scale_gss(_score_g)
        g_opt = float(gss.scale)
        svh_f16 = np.full((hidden,), 1.0 / g_opt, dtype=np.float16)
        inv_svh = np.float32(1.0) / svh_f16.astype(np.float32)

        packed_u16, _, deq_rot = quantize_inner_matrix_direct(
            w_rot * inv_svh[None, :], k=4, cb=cb_mode, search_backend="metal", return_states=False
        )
        trellis = np.ascontiguousarray(packed_u16.view(np.int16).reshape(tr, tc, 64))
        deq = (
            (_fwht128_rows(deq_rot) * inv_sqrt128)
            * svh_f16.astype(np.float32)[None, :]
            * suh_f16.astype(np.float32)[:, None]
        )
        chk = decode_exl3_embed_matrix_f32(trellis[:2], svh_f16, suh_f16[:32], codebook=codebook)
        rt_err = float(np.max(np.abs(chk - deq[:32])))
        assert rt_err < 1e-4, f"EXL3-K4 embed round-trip mismatch: max_abs={rt_err}"
        sqnr = float(10.0 * math.log10((float(np.mean(w ** 2)) + 1e-30) / (float(np.mean((w - deq) ** 2)) + 1e-30)))
        print(f"[exl3-k4-embed] g_opt={g_opt:.4f} sqnr={sqnr:.2f} dB roundtrip_max_err={rt_err:.2e}", flush=True)
        return trellis, np.ascontiguousarray(svh_f16), np.ascontiguousarray(suh_f16), deq, sqnr

    p_row = np.empty(256, dtype=np.int32)
    p_col = np.empty(256, dtype=np.int32)
    for p in range(256):
        lane, elem = p // 8, p % 8
        p_row[p] = 2 * (lane % 4) + (elem & 1) + 8 * ((elem >> 1) & 1)
        p_col[p] = (lane // 4) + 8 * (elem >> 2)

    cb_lut = _exl3_codebook_lut(codebook)
    trellis = np.zeros((tr, tc, 64), dtype=np.int16)
    deq_rot = np.empty((vocab, hidden), dtype=np.float32)
    nibs_cand = np.arange(16, dtype=np.uint32)

    for ti in range(tr):
        for tj in range(tc):
            tile_target = w_rot[ti * 16 : (ti + 1) * 16, tj * 16 : (tj + 1) * 16]
            seq_t = tile_target[p_row, p_col]
            nibs = np.zeros(256, dtype=np.uint32)
            state = np.uint32(0)
            for _pass in range(2):
                if _pass == 1:
                    state = (nibs[253] << 8) | (nibs[254] << 4) | nibs[255]
                for p in range(256):
                    cands = ((state << np.uint32(4)) | nibs_cand) & np.uint32(0xFFFF)
                    vals = cb_lut[cands]
                    best = int(np.argmin((vals - seq_t[p]) ** 2))
                    nibs[p] = np.uint32(best)
                    state = cands[best]
            words32 = np.zeros(32, dtype=np.uint32)
            for wi in range(32):
                acc = np.uint32(0)
                for k_n in range(8):
                    acc = (acc << np.uint32(4)) | nibs[wi * 8 + k_n]
                words32[wi] = acc
            tile_u16 = np.empty(64, dtype=np.uint16)
            tile_u16[0::2] = (words32 & np.uint32(0xFFFF)).astype(np.uint16)
            tile_u16[1::2] = (words32 >> np.uint32(16)).astype(np.uint16)
            trellis[ti, tj] = tile_u16.view(np.int16)
            for p in range(256):
                s = (
                    (nibs[(p - 3) % 256] << np.uint32(12))
                    | (nibs[(p - 2) % 256] << np.uint32(8))
                    | (nibs[(p - 1) % 256] << np.uint32(4))
                    | nibs[p]
                )
                deq_rot[ti * 16 + p_row[p], tj * 16 + p_col[p]] = cb_lut[s]

    deq = (
        (_fwht128_rows(deq_rot) * inv_sqrt128)
        * svh_f16.astype(np.float32)[None, :]
        * suh_f16.astype(np.float32)[:, None]
    )
    sqnr = float(10.0 * math.log10((float(np.mean(w ** 2)) + 1e-30) / (float(np.mean((w - deq) ** 2)) + 1e-30)))
    return np.ascontiguousarray(trellis), np.ascontiguousarray(svh_f16), np.ascontiguousarray(suh_f16), deq, sqnr


def _dequant_fp8_tensor_f32(q_raw: bytes, q_shape: list[int], s_dt: str, s_raw: bytes, s_shape: list[int]) -> np.ndarray:
    n, k = q_shape
    q_u8 = np.frombuffer(q_raw, dtype=np.uint8).reshape(n, k)
    q_f32 = _E4M3_LUT[q_u8]
    if s_dt == "F32":
        sc = np.frombuffer(s_raw, dtype="<f4").reshape(s_shape)
    elif s_dt == "F16":
        sc = np.frombuffer(s_raw, dtype="<f2").reshape(s_shape).astype(np.float32)
    elif s_dt == "BF16":
        u16 = np.frombuffer(s_raw, dtype="<u2").reshape(s_shape)
        sc = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        raise ValueError(f"Unsupported FP8 scale dtype: {s_dt}")
    kb = (k + 127) // 128
    pad_k = kb * 128 - k
    if s_shape == [n, kb]:
        if pad_k:
            q_f32 = np.pad(q_f32, ((0, 0), (0, pad_k)))
        return (q_f32.reshape(n, kb, 128) * sc[:, :, None]).reshape(n, kb * 128)[:, :k].astype(np.float32)
    nb = (n + 127) // 128
    pad_n = nb * 128 - n
    if pad_n or pad_k:
        q_f32 = np.pad(q_f32, ((0, pad_n), (0, pad_k)))
    return (q_f32.reshape(nb, 128, kb, 128) * sc[:, None, :, None]).reshape(nb * 128, kb * 128)[:n, :k].astype(np.float32)


def _bf16_raw_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def is_v2_vision_nvfp4_key(name: str, shape: list[int]) -> bool:
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    if shape[1] % 16 != 0:
        return False
    if name in ("model.visual.proj_in.weight", "model.visual.proj_out.weight"):
        return True
    if name.startswith("model.visual.backbone.layers.") and any(
        name.endswith(s)
        for s in (
            ".mlp.c_fc.weight",
            ".mlp.c_proj.weight",
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.out_proj.weight",
        )
    ):
        return True
    return False


def apply_zero_bw_reencode(
    pack_dir: Path,
    *,
    embed_fmt: str = "exl3_k4_mcg",
    df2_cb_fmt: str = "nvfp4_4over6",
    df2_quant_conv: bool = False,
    include_embed: bool = True,
    include_vision: bool = True,
    include_dflash2: bool = True,
    use_viterbi_gpu: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-encode embed, vision, and DFlash2 codebooks in place to V2 zero-BW schemas."""
    summary: dict[str, Any] = {
        "pack_dir": str(pack_dir),
        "embed_fmt": embed_fmt if include_embed else "skip",
        "vision_fmt": "nvfp4_4over6" if include_vision else "skip",
        "df2_cb_fmt": df2_cb_fmt if include_dflash2 else "skip",
        "df2_conv_fmt": ("nvfp4_4over6" if df2_quant_conv else "bf16") if include_dflash2 else "skip",
    }
    if dry_run:
        print(f"[zero-bw-reencode] DRY-RUN {json.dumps(summary)}", flush=True)
        return summary

    index_dirty = False

    if include_embed and embed_fmt != "keep_fp8":
        d1 = pack_dir / "dense-00001.safetensors"
        old_bytes = d1.stat().st_size
        tmap, meta = read_st_raw(d1)
        if "model.llm.embed.weight" in tmap:
            dt, sh, raw = tmap.pop("model.llm.embed.weight")
            if dt == "F8_E4M3":
                sdt, ssh, sraw = tmap.pop("model.llm.embed.weight_scale_inv")
                w_emb = _dequant_fp8_tensor_f32(raw, sh, sdt, sraw, ssh)
            elif dt == "BF16":
                w_emb = _bf16_raw_to_f32(raw, sh)
            else:
                raise ValueError(f"Unsupported source embed dtype for V2 re-encode: {dt}")
            if embed_fmt == "exl3_k4_mcg":
                tr, svh, suh, _, sqnr = encode_exl3_embed_k4_mcg(
                    w_emb, codebook="mcg", use_viterbi_gpu=use_viterbi_gpu
                )
                tmap["model.llm.embed.trellis"] = ("I16", list(tr.shape), tr.tobytes())
                tmap["model.llm.embed.svh"] = ("F16", list(svh.shape), svh.tobytes())
                tmap["model.llm.embed.suh"] = ("F16", list(suh.shape), suh.tobytes())
                tmap["model.llm.embed.mcg"] = ("I32", [], struct.pack("<i", 0))
                summary["embed_sqnr_db"] = round(sqnr, 2)
            elif embed_fmt == "nvfp4_4over6":
                c_u8, s_u8, g_f32, _, sqnr = encode_nvfp4_fouroversix(w_emb)
                tmap["model.llm.embed.weight"] = ("U8", list(c_u8.shape), c_u8.tobytes())
                tmap["model.llm.embed.weight_scale"] = ("F8_E4M3", list(s_u8.shape), s_u8.tobytes())
                tmap["model.llm.embed.weight_scale_2"] = ("F32", [1], struct.pack("<f", g_f32))
                summary["embed_sqnr_db"] = round(sqnr, 2)
            else:
                raise ValueError(f"Unknown embed_fmt: {embed_fmt}")
            _, new_bytes = write_st_raw(d1, tmap, metadata=meta or {"format": "pt"})
            summary["dense_00001_old_bytes"] = old_bytes
            summary["dense_00001_new_bytes"] = new_bytes
            summary["embed_bytes_saved"] = old_bytes - new_bytes
            index_dirty = True

    if include_vision and (pack_dir / "dense-00002.safetensors").exists():
        d2 = pack_dir / "dense-00002.safetensors"
        old_bytes = d2.stat().st_size
        tmap, meta = read_st_raw(d2)
        out_t: dict[str, tuple[str, list[int], bytes]] = {}
        skip_keys: set[str] = set()
        vis_sqnrs: list[float] = []
        for k, (dt, sh, raw) in sorted(tmap.items()):
            if k in skip_keys:
                continue
            if is_v2_vision_nvfp4_key(k, sh) and dt in ("F8_E4M3", "BF16"):
                if dt == "F8_E4M3":
                    s_k = k[:-7] + ".weight_scale_inv"
                    sdt, ssh, sraw = tmap[s_k]
                    skip_keys.add(s_k)
                    w = _dequant_fp8_tensor_f32(raw, sh, sdt, sraw, ssh)
                else:
                    w = _bf16_raw_to_f32(raw, sh)
                c_u8, s_u8, g_f32, _, sqnr = encode_nvfp4_fouroversix(w)
                prefix = k[:-7]
                out_t[k] = ("U8", list(c_u8.shape), c_u8.tobytes())
                out_t[f"{prefix}.weight_scale"] = ("F8_E4M3", list(s_u8.shape), s_u8.tobytes())
                out_t[f"{prefix}.weight_scale_2"] = ("F32", [1], struct.pack("<f", g_f32))
                vis_sqnrs.append(sqnr)
            else:
                out_t[k] = (dt, sh, raw)
        for sk in skip_keys:
            out_t.pop(sk, None)
        _, new_bytes = write_st_raw(d2, out_t, metadata=meta or {"format": "pt"})
        summary["vision_nvfp4_tensors"] = len(vis_sqnrs)
        summary["vision_min_sqnr_db"] = round(min(vis_sqnrs), 2) if vis_sqnrs else None
        summary["dense_00002_old_bytes"] = old_bytes
        summary["dense_00002_new_bytes"] = new_bytes
        summary["vision_bytes_saved"] = old_bytes - new_bytes
        index_dirty = True

    if index_dirty and (pack_dir / "model.safetensors.index.json").exists():
        rebuild_pack_index(pack_dir)

    df2_p = pack_dir / "dflash2" / "model.safetensors"
    df2_cfg_p = pack_dir / "dflash2" / "config.json"
    if not df2_p.exists() and (pack_dir / "model.safetensors").exists():
        df2_p = pack_dir / "model.safetensors"
        df2_cfg_p = pack_dir / "config.json"
    if include_dflash2 and df2_p.exists():
        old_bytes = df2_p.stat().st_size
        tmap, meta = read_st_raw(df2_p)
        conv_sqnrs: list[float] = []
        cb_sqnrs: list[float] = []
        for cb_key in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            if cb_key in tmap and tmap[cb_key][0] == "BF16":
                _, sh, raw = tmap.pop(cb_key)
                w = _bf16_raw_to_f32(raw, sh)
                if df2_cb_fmt == "fp8_1x128_f16":
                    q_u8, sc_f16, _, sqnr = encode_fp8_1x128_f16(w)
                    tmap[cb_key] = ("F8_E4M3", list(q_u8.shape), q_u8.tobytes())
                    tmap[f"{cb_key}_scale_inv"] = ("F16", list(sc_f16.shape), sc_f16.tobytes())
                else:
                    c_u8, s_u8, g_f32, _, sqnr = encode_nvfp4_fouroversix(w)
                    tmap[cb_key] = ("U8", list(c_u8.shape), c_u8.tobytes())
                    tmap[f"{cb_key}_scale"] = ("F8_E4M3", list(s_u8.shape), s_u8.tobytes())
                    tmap[f"{cb_key}_scale_2"] = ("F32", [1], struct.pack("<f", g_f32))
                cb_sqnrs.append(sqnr)
        if df2_quant_conv:
            for k in sorted(list(tmap.keys())):
                if k.endswith(".attention_conv.kernel_projection.weight") or k.endswith(
                    ".mlp_conv.kernel_projection.weight"
                ):
                    dt, sh, raw = tmap[k]
                    if dt == "BF16":
                        w = _bf16_raw_to_f32(raw, sh)
                        c_u8, s_u8, g_f32, _, sqnr = encode_nvfp4_fouroversix(w)
                        prefix = k[:-7]
                        tmap[k] = ("U8", list(c_u8.shape), c_u8.tobytes())
                        tmap[f"{prefix}.weight_scale"] = ("F8_E4M3", list(s_u8.shape), s_u8.tobytes())
                        tmap[f"{prefix}.weight_scale_2"] = ("F32", [1], struct.pack("<f", g_f32))
                        conv_sqnrs.append(sqnr)
        _, new_bytes = write_st_raw(df2_p, tmap, metadata=meta or {"format": "pt"})
        if df2_cfg_p.is_file():
            dcfg = json.loads(df2_cfg_p.read_text(encoding="utf-8"))
            dcfg["quantization_config"] = {
                "format": "nvfp4_v2_zero_bw",
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "group_size": 16,
                "quantized_nvfp4_modules": 47 if df2_quant_conv else 37,
                "quantized_conv_modules": 10 if df2_quant_conv else 0,
                "conv_format": "nvfp4_4over6" if df2_quant_conv else "bf16",
                "codebook_format": df2_cb_fmt,
            }
            df2_cfg_p.write_text(json.dumps(dcfg, indent=2) + "\n", encoding="utf-8")
        summary["df2_cb_sqnr_db"] = [round(x, 2) for x in cb_sqnrs]
        summary["df2_conv_nvfp4_tensors"] = len(conv_sqnrs)
        summary["df2_conv_min_sqnr_db"] = round(min(conv_sqnrs), 2) if conv_sqnrs else None
        summary["df2_old_bytes"] = old_bytes
        summary["df2_new_bytes"] = new_bytes
        summary["df2_bytes_saved"] = old_bytes - new_bytes

    print(f"[zero-bw-reencode] DONE {json.dumps(summary)}", flush=True)
    return summary


def emit_contract_fixtures(out_dir: Path) -> dict[str, Any]:
    """Emit deterministic Python-to-Zig bit-exact contract test fixtures for V2 schemas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)
    receipt: dict[str, Any] = {"out_dir": str(out_dir), "fixtures": {}}

    w_emb = rng.standard_normal((32, 256)).astype(np.float32)
    w_emb /= np.sqrt(np.mean(w_emb ** 2, axis=1, keepdims=True))
    tr_i16, svh_f16, suh_f16, deq_exl3, sqnr_exl3 = encode_exl3_embed_k4_mcg(w_emb, codebook="mcg")
    write_st_raw(
        out_dir / "v2_embed_exl3_k4_mcg.safetensors",
        {
            "model.llm.embed.trellis": ("I16", list(tr_i16.shape), tr_i16.tobytes()),
            "model.llm.embed.svh": ("F16", list(svh_f16.shape), svh_f16.tobytes()),
            "model.llm.embed.suh": ("F16", list(suh_f16.shape), suh_f16.tobytes()),
            "model.llm.embed.mcg": ("I32", [], struct.pack("<i", 0)),
        },
    )
    (out_dir / "v2_embed_exl3_k4_mcg.ref.f32").write_bytes(np.ascontiguousarray(deq_exl3, dtype=np.float32).tobytes())
    receipt["fixtures"]["embed_exl3_k4_mcg"] = {"shape": [32, 256], "sqnr_db": round(sqnr_exl3, 2)}

    c_u8, s_u8, g_f32, deq_nv4, sqnr_nv4 = encode_nvfp4_fouroversix(w_emb)
    write_st_raw(
        out_dir / "v2_embed_nvfp4.safetensors",
        {
            "model.llm.embed.weight": ("U8", list(c_u8.shape), c_u8.tobytes()),
            "model.llm.embed.weight_scale": ("F8_E4M3", list(s_u8.shape), s_u8.tobytes()),
            "model.llm.embed.weight_scale_2": ("F32", [1], struct.pack("<f", g_f32)),
        },
    )
    (out_dir / "v2_embed_nvfp4.ref.f32").write_bytes(np.ascontiguousarray(deq_nv4, dtype=np.float32).tobytes())
    receipt["fixtures"]["embed_nvfp4"] = {"shape": [32, 256], "sqnr_db": round(sqnr_nv4, 2)}

    w_vis = (rng.standard_normal((16, 64)) * 0.05).astype(np.float32)
    vc_u8, vs_u8, vg_f32, _, vsqnr = encode_nvfp4_fouroversix(w_vis)
    vdeq_bf16 = dequant_nvfp4_strip_bf16_u16(vc_u8, vs_u8, vg_f32)
    write_st_raw(
        out_dir / "v2_vision_nvfp4.safetensors",
        {
            "model.visual.backbone.layers.0.mlp.c_fc.weight": ("U8", list(vc_u8.shape), vc_u8.tobytes()),
            "model.visual.backbone.layers.0.mlp.c_fc.weight_scale": ("F8_E4M3", list(vs_u8.shape), vs_u8.tobytes()),
            "model.visual.backbone.layers.0.mlp.c_fc.weight_scale_2": ("F32", [1], struct.pack("<f", vg_f32)),
        },
    )
    (out_dir / "v2_vision_nvfp4.ref.bf16").write_bytes(np.ascontiguousarray(vdeq_bf16).tobytes())
    receipt["fixtures"]["vision_nvfp4"] = {"shape": [16, 64], "sqnr_db": round(vsqnr, 2)}

    w_pred = (rng.standard_normal((16, 256)) * 0.2).astype(np.float32)
    w_succ = (rng.standard_normal((16, 256)) * 0.2).astype(np.float32)
    pn_u8, pns_u8, png_f32, pdeq_nv4, psqnr_nv4 = encode_nvfp4_fouroversix(w_pred)
    sn_u8, sns_u8, sng_f32, _, ssqnr_nv4 = encode_nvfp4_fouroversix(w_succ)
    write_st_raw(
        out_dir / "v2_dflash2_nv4cb.safetensors",
        {
            "candidate_selector.predecessor_codebook": ("U8", list(pn_u8.shape), pn_u8.tobytes()),
            "candidate_selector.predecessor_codebook_scale": ("F8_E4M3", list(pns_u8.shape), pns_u8.tobytes()),
            "candidate_selector.predecessor_codebook_scale_2": ("F32", [1], struct.pack("<f", png_f32)),
            "candidate_selector.successor_codebook": ("U8", list(sn_u8.shape), sn_u8.tobytes()),
            "candidate_selector.successor_codebook_scale": ("F8_E4M3", list(sns_u8.shape), sns_u8.tobytes()),
            "candidate_selector.successor_codebook_scale_2": ("F32", [1], struct.pack("<f", sng_f32)),
        },
    )
    (out_dir / "v2_dflash2_pred_nv4.ref.f32").write_bytes(np.ascontiguousarray(pdeq_nv4, dtype=np.float32).tobytes())
    receipt["fixtures"]["dflash2_nv4cb"] = {"pred_sqnr_db": round(psqnr_nv4, 2), "succ_sqnr_db": round(ssqnr_nv4, 2)}

    (out_dir / "contract_fixtures_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_self_test() -> dict[str, Any]:
    """Verify exact encode/decode parity and SQNR floors on CPU."""
    rng = np.random.default_rng(42)

    w_vis = (rng.standard_normal((64, 128)) * 0.08).astype(np.float32)
    c_u8, s_u8, g_f32, deq_nv4, sqnr_nv4 = encode_nvfp4_fouroversix(w_vis)
    chk_nv4 = decode_nvfp4_matrix_f32(c_u8, s_u8, g_f32)
    assert np.array_equal(deq_nv4, chk_nv4), "NVFP4-4/6 decode mismatch"
    assert not np.any((s_u8 & 0x7F) == 0x7F), "NVFP4-4/6 emitted E4M3FN NaN scale"
    assert sqnr_nv4 >= 20.0, f"NVFP4-4/6 SQNR too low: {sqnr_nv4:.2f} dB"

    w_emb = rng.standard_normal((32, 256)).astype(np.float32)
    w_emb /= np.sqrt(np.mean(w_emb ** 2, axis=1, keepdims=True))
    tr_i16, svh_f16, suh_f16, deq_exl3, sqnr_exl3 = encode_exl3_embed_k4_mcg(w_emb, codebook="mcg")
    chk_exl3 = decode_exl3_embed_matrix_f32(tr_i16, svh_f16, suh_f16, codebook="mcg")
    max_rt_err = float(np.max(np.abs(deq_exl3 - chk_exl3)))
    assert max_rt_err < 1e-5, f"EXL3-K4 embed round-trip err {max_rt_err}"
    assert sqnr_exl3 >= 9.0, f"EXL3-K4 embed CPU greedy SQNR too low: {sqnr_exl3:.2f} dB"

    res = {
        "nvfp4_4over6_sqnr_db": round(sqnr_nv4, 2),
        "exl3_k4_embed_cpu_sqnr_db": round(sqnr_exl3, 2),
        "exl3_k4_embed_roundtrip_err": max_rt_err,
    }
    print("V2_ZERO_BW_SELF_TEST_OK", json.dumps(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", default="", help="Stage 2 pack directory to re-encode in place")
    ap.add_argument("--embed-fmt", default="exl3_k4_mcg", choices=("exl3_k4_mcg", "nvfp4_4over6", "keep_fp8"))
    ap.add_argument("--df2-cb-fmt", default="nvfp4_4over6", choices=("nvfp4_4over6", "fp8_1x128_f16"))
    ap.add_argument("--df2-quant-conv", action="store_true", help="Also quantize DFlash2 conv projections (default: keep BF16)")
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-dflash2", action="store_true")
    ap.add_argument("--use-viterbi-gpu", action="store_true", help="Use ponyexl3 Metal Viterbi search for EXL3-K4 embed")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit-fixtures", default="", help="Write cross-language contract fixtures to this directory")
    ap.add_argument("--self-test", action="store_true", help="Run CPU round-trip self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.emit_fixtures:
        rec = emit_contract_fixtures(Path(args.emit_fixtures))
        print("EMITTED_FIXTURES", json.dumps(rec))
        return
    if not args.pack_dir:
        ap.error("--pack-dir is required unless --self-test or --emit-fixtures is set")

    apply_zero_bw_reencode(
        Path(args.pack_dir),
        embed_fmt=args.embed_fmt,
        df2_cb_fmt=args.df2_cb_fmt,
        df2_quant_conv=args.df2_quant_conv,
        include_embed=not args.skip_embed,
        include_vision=not args.skip_vision,
        include_dflash2=not args.skip_dflash2,
        use_viterbi_gpu=args.use_viterbi_gpu,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
