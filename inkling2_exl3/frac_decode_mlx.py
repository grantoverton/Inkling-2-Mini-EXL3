"""Vectorized fractional-K EXL3 trellis decode - MLX/Metal fast path.

Frac unpack in NumPy across all tiles at once, then ponyexl3's Metal
codebook decode + perm. Validated: bit-exact vs ref on integer K,
rel_rms=0.214 vs BF16 on SAGE K2.5 tensor.
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx

from ponyexl3.mlx.metal_kernels import decode_codewords_mlx
from ponyexl3.mlx.perm import kernel_order_to_row_major_mlx
from ponyexl3.ref.codebook import codebook_mode_from_flags


def _cumulative_ends(halves: int, n: int = 256, phase: int = 0) -> np.ndarray:
    twos = np.full(n, halves, dtype=np.int64)
    if halves & 1:
        idx = np.arange(n)
        bump = (idx & 1) == (1 - phase)
        twos = twos + np.where(bump, 1, -1)
    return np.cumsum(twos) // 2


def unpack_trellis_tiles_frac_np(packed: np.ndarray, K: float) -> np.ndarray:
    """(T, packed) uint16 -> (T, 256) uint16 codewords. packed = 16*K."""
    packed = np.ascontiguousarray(packed, dtype=np.uint16)
    T, p = packed.shape
    expected = int(round(16 * K))
    assert p == expected, f"packed {p} != {expected} for K={K}"
    halves = int(round(2 * K))
    total_bits = 128 * halves
    words = packed.view(np.uint32)          # (T, 8K) uint32
    assert words.shape[1] * 32 == total_bits
    # bits MSB-first within each uint32 word (validated vs ref)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    bits = ((words[:, :, None] >> shifts[None, None, :]) & 1).reshape(T, total_bits)
    ends = _cumulative_ends(halves)         # (256,) int
    idx = (ends[:, None] - 16 + np.arange(16)[None, :]) % total_bits  # (256,16)
    win = bits[:, idx]                      # (T,256,16) uint8
    codewords = (win.astype(np.uint32) << np.arange(15, -1, -1, dtype=np.uint32)[None, None, :]).sum(-1)
    return codewords.astype(np.uint16)


def decode_packed_trellis_frac_mlx(trellis: np.ndarray, K: float, cb) -> np.ndarray:
    """Full inner weight matrix (in_features, out_features) fp16 via Metal."""
    trellis = np.ascontiguousarray(trellis, dtype=np.uint16)
    in_tiles, out_tiles, _ = trellis.shape
    flat = trellis.reshape(in_tiles * out_tiles, -1)
    codewords = unpack_trellis_tiles_frac_np(flat, K)          # (T,256) u16
    kernel_vals = decode_codewords_mlx(mx.array(codewords.reshape(-1)), cb)
    kernel_vals = np.asarray(kernel_vals).reshape(in_tiles * out_tiles, 256)
    tiles = kernel_order_to_row_major_mlx(mx.array(kernel_vals))
    tiles = np.asarray(tiles).reshape(in_tiles, out_tiles, 16, 16)
    return tiles.transpose(0, 2, 1, 3).reshape(in_tiles * 16, out_tiles * 16)


def reconstruct_public_fast_frac(trellis, suh, svh, K, *, mul1=True):
    """Frac-K twin of reconstruct_oracle_public_fast: inner via Metal, outer via ref."""
    from ponyexl3.ref.hadamard import preapply_had_left, preapply_had_right
    from ponyexl3.ref.signs import unpack_signs_or_pass

    cb = codebook_mode_from_flags(mul1=mul1)
    inner = decode_packed_trellis_frac_mlx(trellis, K, cb).astype(np.float16)
    w = inner.astype(np.float32)
    suh_u = unpack_signs_or_pass(suh)
    svh_u = unpack_signs_or_pass(svh)
    if suh_u is not None:
        w = preapply_had_left(w)
        w *= suh_u.reshape(-1, 1).astype(np.float32)
    if svh_u is not None:
        w = preapply_had_right(w)
        w *= svh_u.reshape(1, -1).astype(np.float32)
    return w.astype(np.float16)
