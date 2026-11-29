#!/usr/bin/env python3
"""Bake Design B Stage 2 pack (CPU-only):
- EXL3 2.50 bpw all-mcg expert shards (hardlink/clone/copy from --exl3-pack)
- Dense weights from --bf16-model:
    * model.llm.embed.weight -> 1x128 row-wise FP8 E4M3FN + F32 weight_scale_inv [vocab, hidden/128]
    * 24x6 LLM attn + model.llm.unembed + 140 visual linears -> 128x128 Block-FP8 E4M3FN + F32 weight_scale_inv
    * norms, biases, routers, convs, patch_embedding, position_embedding -> untouched BF16/FP32
    * mtp.safetensors DROPPED, mtp_config removed from config.json
- Bundled dflash2/ from --dflash2-src:
    * All 37 div128 linear weights -> standard ModelOpt NVFP4:
        <prefix>.weight         U8      [N, K/2]  (low nibble = even col 2c, high nibble = odd col 2c+1)
        <prefix>.weight_scale   F8_E4M3 [N, K/16] (per-16-element local scale)
        <prefix>.weight_scale_2 F32     [1]       (global scale max_abs / (6.0 * 448.0))
    * 10 *_conv.kernel_projection.weight + codebooks + norms + base_kernels -> untouched BF16
    * dflash2/config.json updated with clean NVFP4 quantization_config
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

BLOCK = 128
NVFP4_GROUP = 16
FP8_E4M3_MAX = 448.0
NVFP4_E2M1_MAX = 6.0
SCALE_MIN = 1e-12
NVFP4_GLOBAL_MIN = 1e-30
STRIP_ROWS = 4096


ATTN_RE = re.compile(
    r"^model\.llm\.layers\.\d+\.attn\.(wq_du|wk_dv|wv_dv|wr_du|gate_attn|wo_ud)\.weight$"
)

DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}

# Exact OCP FP8 E4M3FN decode table matching core/quant/fp8.zig:e4m3
E4M3_F64 = np.zeros(256, dtype=np.float64)
for _b in range(256):
    if (_b & 0x7F) == 0x7F:
        E4M3_F64[_b] = np.nan
    else:
        _sign = -1.0 if (_b & 0x80) else 1.0
        _e = (_b >> 3) & 0xF
        _m = _b & 7
        _v = (_m / 8.0) * (2.0 ** -6) if _e == 0 else (1.0 + _m / 8.0) * (2.0 ** (_e - 7))
        E4M3_F64[_b] = _sign * _v
E4M3_F32 = E4M3_F64.astype(np.float32)

# Exact E2M1 nibble decode table matching core/quant/nvfp4.zig:e2m1
_E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E2M1_F64 = np.concatenate([_E2M1_MAG, -_E2M1_MAG])
E2M1_F32 = E2M1_F64.astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header, 8 + header_len


def read_safetensors_raw(
    path: Path,
    skip_predicate=None,
) -> dict[str, tuple[str, list[int], bytes]]:
    """Read safetensors preserving exact raw bytes, dtype tag, and shape for selected tensors."""
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if skip_predicate is not None and skip_predicate(name):
                continue
            dtype = entry["dtype"]
            shape = list(entry["shape"])
            start, end = entry["data_offsets"]
            expected = DTYPE_SIZES[dtype]
            for d in shape:
                expected *= d
            assert end - start == expected, f"{path}:{name} byte len mismatch: {end - start} vs {expected}"
            f.seek(data_start + start)
            raw = f.read(end - start)
            assert len(raw) == expected
            out[name] = (dtype, shape, raw)
    return out


def write_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Atomically write a standard safetensors file and validate with safetensors.safe_open."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata

    ordered_names = sorted(tensors.keys())
    offset = 0
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        expected = DTYPE_SIZES[dtype]
        for d in shape:
            expected *= d
        assert len(raw) == expected, f"{name}: len(raw)={len(raw)} != expected={expected}"
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for name in ordered_names:
            f.write(tensors[name][2])
    tmp_path.replace(path)

    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as sf:
        keys = list(sf.keys())
        assert len(keys) == len(ordered_names), f"safe_open count mismatch on {path}"
    return len(ordered_names), offset


def safetensors_keys(path: Path) -> tuple[list[str], int]:
    hdr, _ = read_safetensors_header(path)
    keys = [k for k in hdr.keys() if k != "__metadata__"]
    data_bytes = sum(
        v["data_offsets"][1] - v["data_offsets"][0]
        for k, v in hdr.items()
        if k != "__metadata__"
    )
    return keys, data_bytes


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Exact CPU vectorized IEEE/OCP FP8 E4M3FN round-to-nearest-even (saturates at +-448, never NaN)."""
    x32 = np.asarray(x, dtype=np.float32)
    assert np.all(np.isfinite(x32)), "non-finite value passed to f32_to_e4m3fn"
    u = x32.view(np.uint32)
    sign = ((u >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    ax = np.minimum(np.abs(x32), np.float32(FP8_E4M3_MAX))
    au = ax.view(np.uint32)

    is_sub = au < np.uint32(0x3C800000)  # < 2^-6
    # Normal: e32 >= 121 -> e8 = e32 - 120, round 23-bit mantissa to 3 bits (ties to even)
    au_norm = np.where(is_sub, np.uint32(0x3C800000), au)
    lsb = (au_norm >> np.uint32(20)) & np.uint32(1)
    norm_code = ((au_norm - np.uint32(120 << 23) + np.uint32(0x7FFFF) + lsb) >> np.uint32(20)).astype(np.uint8)
    # Subnormal: exact multiples of 2^-9, ties to even via rint; 8*2^-9 == 0x08 (2^-6)
    sub_code = np.rint(np.where(is_sub, ax, np.float32(0.0)) * np.float32(512.0)).astype(np.uint8)

    mag = np.where(is_sub, sub_code, norm_code)
    mag = np.minimum(mag, np.uint8(0x7E))
    out = np.where(mag == 0, np.uint8(0), sign | mag)
    return out


def f32_to_e2m1(x: np.ndarray) -> np.ndarray:
    """Exact CPU vectorized E2M1 4-bit round-to-nearest-even matching core/quant/nvfp4.zig:e2m1."""
    x32 = np.asarray(x, dtype=np.float32)
    ax = np.abs(x32)
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag += (ax > np.float32(0.25))
    mag += (ax >= np.float32(0.75))
    mag += (ax > np.float32(1.25))
    mag += (ax >= np.float32(1.75))
    mag += (ax > np.float32(2.5))
    mag += (ax >= np.float32(3.5))
    mag += (ax > np.float32(5.0))
    sign = (np.signbit(x32).astype(np.uint8) << np.uint8(3))
    return np.where(mag == 0, np.uint8(0), sign | mag)


def quantize_fp8_e4m3(
    raw_bf16: bytes,
    shape: list[int],
    row_block: int,
    compute_error: bool = False,
) -> tuple[bytes, list[int], bytes, list[int], dict[str, Any] | None]:
    """Quantize 2D BF16 [N, K] into FP8 E4M3FN [N, K] + F32 weight_scale_inv.

    row_block=128 -> 128x128 Block-FP8 ([ceil(N/128), ceil(K/128)])
    row_block=1   -> 1x128 Row-wise FP8 ([N, ceil(K/128)])
    """
    assert len(shape) == 2 and row_block in (1, BLOCK)
    n, k = shape
    nb = (n + row_block - 1) // row_block
    kb = (k + BLOCK - 1) // BLOCK
    pad_k = kb * BLOCK - k

    q_out = np.empty((n, k), dtype=np.uint8)
    s_out = np.empty((nb, kb), dtype="<f4")

    max_abs_err = 0.0
    peak_val = 0.0
    sum_sq_err = 0.0
    sum_sq_orig = 0.0

    u16_all = np.frombuffer(raw_bf16, dtype="<u2").reshape(n, k)
    strip = STRIP_ROWS if row_block == 1 else (STRIP_ROWS // BLOCK) * BLOCK

    for r0 in range(0, n, strip):
        r1 = min(n, r0 + strip)
        rows = r1 - r0
        x = (u16_all[r0:r1].astype(np.uint32) << np.uint32(16)).view(np.float32)

        rb_strip = (rows + row_block - 1) // row_block
        pad_n = rb_strip * row_block - rows
        if pad_n > 0 or pad_k > 0:
            x_pad = np.pad(x, ((0, pad_n), (0, pad_k)), mode="constant", constant_values=0.0)
        else:
            x_pad = x

        if row_block == 1:
            blocks = x_pad.reshape(rows, kb, BLOCK)
            amax = np.max(np.abs(blocks), axis=2)
            scale_inv = np.maximum(amax / np.float32(FP8_E4M3_MAX), np.float32(SCALE_MIN)).astype(np.float32)
            scaled = blocks / scale_inv[:, :, None]
            q_strip = f32_to_e4m3fn(scaled).reshape(rows, kb * BLOCK)[:, :k]
            s_out[r0:r1, :] = scale_inv
            if compute_error:
                dq_pad = E4M3_F32[f32_to_e4m3fn(scaled)] * scale_inv[:, :, None]
                dq = dq_pad.reshape(rows, kb * BLOCK)[:, :k]
        else:
            blocks = x_pad.reshape(rb_strip, BLOCK, kb, BLOCK)
            amax = np.max(np.abs(blocks), axis=(1, 3))
            scale_inv = np.maximum(amax / np.float32(FP8_E4M3_MAX), np.float32(SCALE_MIN)).astype(np.float32)
            scaled = blocks / scale_inv[:, None, :, None]
            q_pad = f32_to_e4m3fn(scaled)
            q_strip = q_pad.reshape(rb_strip * BLOCK, kb * BLOCK)[:rows, :k]
            sb0 = r0 // BLOCK
            s_out[sb0 : sb0 + rb_strip, :] = scale_inv
            if compute_error:
                dq = (E4M3_F32[q_pad] * scale_inv[:, None, :, None]).reshape(rb_strip * BLOCK, kb * BLOCK)[:rows, :k]

        q_out[r0:r1, :] = q_strip

        if compute_error:
            diff = dq.astype(np.float64) - x.astype(np.float64)
            max_abs_err = max(max_abs_err, float(np.max(np.abs(diff))))
            peak_val = max(peak_val, float(np.max(np.abs(x))))
            sum_sq_err += float(np.sum(diff * diff))
            sum_sq_orig += float(np.sum(x.astype(np.float64) ** 2))

    assert not np.any((q_out & 0x7F) == 0x7F), "NaN code produced in E4M3FN quantization"
    assert np.all(np.isfinite(s_out)) and np.all(s_out > 0.0), "Non-finite or non-positive scale_inv"

    err_stats: dict[str, Any] | None = None
    if compute_error:
        numel = n * k
        rms_f = float(np.sqrt(sum_sq_err / numel))
        orig_rms_f = float(np.sqrt(sum_sq_orig / numel))
        err_stats = {
            "shape": [n, k],
            "row_block": row_block,
            "scale_shape": [nb, kb],
            "max_abs": max_abs_err,
            "peak": peak_val,
            "rel": max_abs_err / max(peak_val, 1e-12),
            "rms": rms_f,
            "orig_rms": orig_rms_f,
            "rel_rms": rms_f / max(orig_rms_f, 1e-12),
        }
        assert err_stats["rel"] < 0.05, f"excessive relative max err: {err_stats}"
        assert err_stats["rel_rms"] < 0.035, f"excessive relative rms err: {err_stats}"

    return q_out.tobytes(), [n, k], s_out.tobytes(), [nb, kb], err_stats


def quantize_nvfp4(
    raw_bf16: bytes,
    shape: list[int],
    compute_error: bool = True,
) -> tuple[bytes, list[int], bytes, list[int], bytes, list[int], dict[str, Any] | None]:
    """Quantize 2D BF16 [N, K] into standard ModelOpt NVFP4:
      - weight:         U8      [N, K/2]  (even col low nibble, odd col high nibble)
      - weight_scale:   F8_E4M3 [N, K/16] (per-16-element local scale)
      - weight_scale_2: F32     [1]       (global scale max_abs / (6.0 * 448.0))
    Matches core/quant/nvfp4.zig: val = e2m1(nib) * e4m3(scale) * weight_scale_2.
    """
    assert len(shape) == 2
    n, k = shape
    assert n > 0 and k > 0 and k % NVFP4_GROUP == 0, f"bad NVFP4 shape {shape}"
    ng = k // NVFP4_GROUP

    w_f32 = bf16_bytes_to_f32(raw_bf16, shape)
    amax_global = float(np.max(np.abs(w_f32)))
    if amax_global > 0.0:
        global_scale = np.float32(max(amax_global / (NVFP4_E2M1_MAX * FP8_E4M3_MAX), NVFP4_GLOBAL_MIN))
    else:
        global_scale = np.float32(1.0)

    blocks = w_f32.reshape(n, ng, NVFP4_GROUP)
    block_amax = np.max(np.abs(blocks), axis=2)
    denom_global = np.float32(NVFP4_E2M1_MAX) * global_scale
    local_raw = block_amax / denom_global
    scale_u8 = f32_to_e4m3fn(local_raw)
    assert not np.any((scale_u8 & 0x7F) == 0x7F), "NaN in NVFP4 weight_scale"
    assert not np.any((scale_u8 & 0x80) != 0), "negative byte in NVFP4 weight_scale"

    # Quantize E2M1 against actual dequantized E4M3 * global scale (matching decoder)
    scale_eff = (E4M3_F64[scale_u8] * float(global_scale)).astype(np.float32)
    inv_scale = np.where(scale_eff > np.float32(0.0), np.float32(1.0) / scale_eff, np.float32(0.0))
    scaled = blocks * inv_scale[:, :, None]
    nibs = f32_to_e2m1(scaled).reshape(n, k)
    packed = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
    packed = np.ascontiguousarray(packed)
    scale_u8 = np.ascontiguousarray(scale_u8)
    global_arr = np.array([global_scale], dtype="<f4")

    err_stats: dict[str, Any] | None = None
    if compute_error:
        # Exact core/quant/nvfp4.zig fp64 dequant reference: e2m1(nib) * e4m3(scale) * global
        low = packed & np.uint8(0x0F)
        high = packed >> np.uint8(4)
        nibs_unpacked = np.empty((n, k), dtype=np.uint8)
        nibs_unpacked[:, 0::2] = low
        nibs_unpacked[:, 1::2] = high
        dq = (
            E2M1_F64[nibs_unpacked].reshape(n, ng, NVFP4_GROUP)
            * E4M3_F64[scale_u8][:, :, None]
            * float(global_scale)
        ).reshape(n, k)
        w64 = w_f32.astype(np.float64)
        diff = dq - w64
        max_abs_f = float(np.max(np.abs(diff)))
        peak_f = float(np.max(np.abs(w64)))
        rms_f = float(np.sqrt(np.mean(diff * diff)))
        orig_rms_f = float(np.sqrt(np.mean(w64 * w64)))
        underflow_blocks = int(np.sum((block_amax > 0.0) & (scale_u8 == 0)))
        err_stats = {
            "shape": [n, k],
            "packed_shape": [n, k // 2],
            "scale_shape": [n, ng],
            "global_scale": float(global_scale),
            "max_abs": max_abs_f,
            "peak": peak_f,
            "rel_max": max_abs_f / max(peak_f, 1e-12),
            "rms": rms_f,
            "orig_rms": orig_rms_f,
            "rel_rms": rms_f / max(orig_rms_f, 1e-12),
            "underflow_blocks": underflow_blocks,
        }

    return (
        packed.tobytes(),
        [n, k // 2],
        scale_u8.tobytes(),
        [n, ng],
        global_arr.tobytes(),
        [1],
        err_stats,
    )


def should_quantize_trunk(name: str, dtype: str, shape: list[int]) -> int:
    """Returns FP8 row_block (1 for 1x128 embed, 128 for 128x128 dense, 0 to keep untouched)."""
    if len(shape) != 2 or dtype != "BF16":
        return 0
    if name == "model.llm.embed.weight":
        return 1
    if name == "model.llm.unembed.weight":
        return BLOCK
    if ATTN_RE.match(name):
        return BLOCK
    if name == "model.visual.backbone.embeddings.patch_embedding.weight":
        return 0
    if name.startswith("model.visual.") and name.endswith(".weight") and shape[0] >= BLOCK and shape[1] >= BLOCK:
        return BLOCK
    return 0


def should_spot_check_trunk(name: str) -> bool:
    if name in (
        "model.llm.embed.weight",
        "model.llm.unembed.weight",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    ):
        return True
    return ".layers.0." in name or ".layers.17." in name


def should_quantize_dflash2(name: str, dtype: str, shape: list[int]) -> bool:
    if len(shape) != 2 or dtype != "BF16" or not name.endswith(".weight"):
        return False
    return shape[0] % BLOCK == 0 and shape[1] % BLOCK == 0


def is_expert_tensor(name: str) -> bool:
    return ".mlp.experts." in name


def link_or_copy_file(src: Path, dst: Path, mode: str = "hardlink") -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if mode in ("hardlink", "clone"):
        try:
            subprocess.check_call(["/bin/cp", "-c", str(src), str(dst)])
            return
        except (OSError, subprocess.CalledProcessError):
            pass
    shutil.copy2(src, dst)


def dir_file_bytes(root: Path, recursive: bool = True) -> int:
    total = 0
    it = root.rglob("*") if recursive else root.iterdir()
    for p in it:
        if p.is_file():
            total += p.stat().st_size
    return total


def load_bf16_dense_tensors(bf16_model: Path) -> dict[str, tuple[str, list[int], bytes]]:
    """Read all non-expert dense tensors directly from --bf16-model."""
    idx_path = bf16_model / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text())
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        shard_names = sorted(
            p.name for p in bf16_model.glob("*.safetensors") if p.name != "mtp.safetensors"
        )
    assert shard_names, f"no model safetensors shards found in {bf16_model}"

    all_dense: dict[str, tuple[str, list[int], bytes]] = {}
    for shard in shard_names:
        if shard == "mtp.safetensors":
            continue
        print(f"loading BF16 dense tensors from {bf16_model / shard}...", flush=True)
        d = read_safetensors_raw(bf16_model / shard, skip_predicate=is_expert_tensor)
        for k in d:
            assert k not in all_dense, f"duplicate dense key {k}"
        all_dense.update(d)
    return all_dense


def bake_dflash2_nvfp4(
    dflash2_src: Path,
    df2_dir: Path,
    vocab_path: Path | None = None,
) -> dict[str, Any]:
    """Quantize DFlash2 37 div128 linears to ModelOpt NVFP4 and write model.safetensors + config.json."""
    t0 = time.time()
    r2_model_src = dflash2_src / "model.safetensors"
    r2_cfg_src = dflash2_src / "config.json"
    assert r2_model_src.is_file(), f"missing DFlash2 model: {r2_model_src}"
    assert r2_cfg_src.is_file(), f"missing DFlash2 config: {r2_cfg_src}"

    df2_dir.mkdir(parents=True, exist_ok=True)
    r2_src_sha = sha256_file(r2_model_src)
    src_r2_bytes = r2_model_src.stat().st_size
    print(f"loading DFlash2 source {r2_model_src} (sha256={r2_src_sha[:16]}...)...", flush=True)

    r2_raw = read_safetensors_raw(r2_model_src)
    r2_out: dict[str, tuple[str, list[int], bytes]] = {}

    bf16_replaced = 0
    nvfp4_weight_bytes = 0
    nvfp4_scale_bytes = 0
    nvfp4_scale2_bytes = 0
    kept_bf16_bytes = 0
    quant_names: list[str] = []
    kept_names: list[str] = []
    per_tensor_err: dict[str, dict[str, Any]] = {}
    total_sq_err = 0.0
    total_sq_orig = 0.0
    total_params = 0
    global_max_abs = 0.0
    total_underflow_blocks = 0

    for name in sorted(r2_raw.keys()):
        dtype, shape, raw = r2_raw[name]
        if should_quantize_dflash2(name, dtype, shape):
            w_raw, w_shape, s_raw, s_shape, g_raw, g_shape, err = quantize_nvfp4(raw, shape, compute_error=True)
            prefix = name[: -len(".weight")]
            r2_out[prefix + ".weight"] = ("U8", w_shape, w_raw)
            r2_out[prefix + ".weight_scale"] = ("F8_E4M3", s_shape, s_raw)
            r2_out[prefix + ".weight_scale_2"] = ("F32", g_shape, g_raw)
            bf16_replaced += len(raw)
            nvfp4_weight_bytes += len(w_raw)
            nvfp4_scale_bytes += len(s_raw)
            nvfp4_scale2_bytes += len(g_raw)
            quant_names.append(name)
            assert err is not None
            per_tensor_err[name] = err
            numel = shape[0] * shape[1]
            total_params += numel
            total_sq_err += (err["rms"] ** 2) * numel
            total_sq_orig += (err["orig_rms"] ** 2) * numel
            global_max_abs = max(global_max_abs, err["max_abs"])
            total_underflow_blocks += err["underflow_blocks"]
        else:
            r2_out[name] = (dtype, shape, raw)
            kept_names.append(name)
            kept_bf16_bytes += len(raw)

    assert len(quant_names) == 37, f"expected 37 DFlash2 div128 linears, got {len(quant_names)}"
    conv_kept = [k for k in kept_names if k.endswith("_conv.kernel_projection.weight")]
    assert len(conv_kept) == 10, f"expected 10 kept conv projections, got {len(conv_kept)}"

    out_model = df2_dir / "model.safetensors"
    r2_cnt, r2_data = write_safetensors_raw(out_model, r2_out, metadata={"format": "pt"})
    del r2_raw, r2_out

    cfg = json.loads(r2_cfg_src.read_text())
    cfg["quantization_config"] = {
        "format": "nvfp4",
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": NVFP4_GROUP,
        "weight_dtype": "U8",
        "scale_dtype": "F8_E4M3",
        "global_scale_dtype": "F32",
        "quantized_modules": len(quant_names),
        "exclude_modules": [
            "*.attention_conv.kernel_projection",
            "*.mlp_conv.kernel_projection",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ],
    }
    out_cfg = df2_dir / "config.json"
    out_cfg.write_text(json.dumps(cfg, indent=2) + "\n")

    vocab_info: dict[str, Any] | None = None
    src_vocab = vocab_path
    if src_vocab is None:
        if (dflash2_src / "df2-vocab-32k.u32").is_file():
            src_vocab = dflash2_src / "df2-vocab-32k.u32"
    if src_vocab is not None and src_vocab.is_file():
        dst_vocab = df2_dir / "df2-vocab-32k.u32"
        shutil.copy2(src_vocab, dst_vocab)
        vocab_info = {
            "file": "dflash2/df2-vocab-32k.u32",
            "bytes": dst_vocab.stat().st_size,
            "sha256": sha256_file(dst_vocab),
        }

    nvfp4_total = nvfp4_weight_bytes + nvfp4_scale_bytes + nvfp4_scale2_bytes
    agg_rms = float(np.sqrt(total_sq_err / total_params))
    agg_orig_rms = float(np.sqrt(total_sq_orig / total_params))
    agg_rel_rms = agg_rms / max(agg_orig_rms, 1e-12)
    dst_bytes = out_model.stat().st_size
    dst_sha = sha256_file(out_model)
    cfg_sha = sha256_file(out_cfg)

    print(
        f"dflash2 NVFP4 quantized {len(quant_names)} linears (kept {len(kept_names)} BF16 = {kept_bf16_bytes/1e6:.2f} MB): "
        f"{bf16_replaced/1e6:.2f} MB BF16 -> {nvfp4_total/1e6:.2f} MB NVFP4 "
        f"(codes={nvfp4_weight_bytes/1e6:.2f} MB, scales={nvfp4_scale_bytes/1e6:.2f} MB, "
        f"total file={dst_bytes/1e6:.2f} MB / {dst_bytes/(1024**2):.2f} MiB, "
        f"agg_rms={agg_rms:.6f}, agg_rel_rms={agg_rel_rms:.4%}, elapsed={time.time()-t0:.2f}s)",
        flush=True,
    )

    return {
        "source_dir": str(dflash2_src),
        "source_model_safetensors_sha256": r2_src_sha,
        "source_model_safetensors_bytes": src_r2_bytes,
        "format": "nvfp4",
        "group_size": NVFP4_GROUP,
        "quantized_modules": len(quant_names),
        "kept_bf16_tensors": len(kept_names),
        "bf16_bytes_replaced": bf16_replaced,
        "nvfp4_weight_bytes_written": nvfp4_weight_bytes,
        "nvfp4_scale_bytes_written": nvfp4_scale_bytes,
        "nvfp4_scale2_bytes_written": nvfp4_scale2_bytes,
        "nvfp4_total_bytes_written": nvfp4_total,
        "kept_bf16_bytes": kept_bf16_bytes,
        "bytes_saved": bf16_replaced - nvfp4_total,
        "model_safetensors_bytes": dst_bytes,
        "model_safetensors_tensor_count": r2_cnt,
        "model_safetensors_data_bytes": r2_data,
        "model_safetensors_sha256": dst_sha,
        "config_bytes": out_cfg.stat().st_size,
        "config_sha256": cfg_sha,
        "vocab": vocab_info,
        "aggregate_error": {
            "total_params": total_params,
            "rms": agg_rms,
            "orig_rms": agg_orig_rms,
            "rel_rms": agg_rel_rms,
            "max_abs": global_max_abs,
            "underflow_blocks": total_underflow_blocks,
        },
        "quantized_module_names": quant_names,
        "kept_tensor_names": kept_names,
        "per_tensor_error": per_tensor_err,
    }


def run_self_test() -> None:
    """Verify exact CPU E4M3FN, 1x128 row-wise FP8, 128x128 Block-FP8, and ModelOpt NVFP4 parity."""
    # 1. E4M3FN round-trip across all 254 finite codes + ties-to-even + saturation
    finite_codes = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
    vals = E4M3_F32[finite_codes]
    rt = f32_to_e4m3fn(vals)
    # 0x80 (-0.0) canonicalizes to 0x00 (+0.0)
    expected = np.where((finite_codes & 0x7F) == 0, np.uint8(0), finite_codes)
    assert np.array_equal(rt, expected), "E4M3FN round-trip mismatch"
    assert E4M3_F64[f32_to_e4m3fn(np.array([1.0625], dtype=np.float32))[0]] == 1.0
    assert E4M3_F64[f32_to_e4m3fn(np.array([1.1875], dtype=np.float32))[0]] == 1.25
    assert E4M3_F64[f32_to_e4m3fn(np.array([7.5 * (2.0 ** -9)], dtype=np.float32))[0]] == 2.0 ** -6
    assert E4M3_F64[f32_to_e4m3fn(np.array([6.5 * (2.0 ** -9)], dtype=np.float32))[0]] == 6.0 * (2.0 ** -9)
    assert E4M3_F64[f32_to_e4m3fn(np.array([-1e6, 1e6], dtype=np.float32))].tolist() == [-448.0, 448.0]

    # 2. E2M1 round-trip + ties-to-even
    all_nibs = np.arange(16, dtype=np.uint8)
    rt_nibs = f32_to_e2m1(E2M1_F32[all_nibs])
    exp_nibs = np.where((all_nibs & 7) == 0, np.uint8(0), all_nibs)
    assert np.array_equal(rt_nibs, exp_nibs), "E2M1 round-trip mismatch"
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    assert E2M1_F64[f32_to_e2m1(ties)].tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]

    # 3. 1x128 row-wise FP8 isolates an outlier row completely from adjacent normal rows
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((128, 256)) * 0.02).astype(np.float32)
    w[0, 0] = 12.44  # Stage 1 embed outlier scenario
    u16 = (w.view(np.uint32) >> 16).astype("<u2")
    _, _, s1_raw, s1_shape, e1 = quantize_fp8_e4m3(u16.tobytes(), [128, 256], row_block=1, compute_error=True)
    assert s1_shape == [128, 2]
    s1 = np.frombuffer(s1_raw, dtype="<f4").reshape(128, 2)
    assert s1[0, 0] > 0.02 and s1[1, 0] < 0.001, f"outlier leaked across rows: {s1[0,0]} vs {s1[1,0]}"
    assert e1 is not None and e1["rel_rms"] < 0.025

    # 4. NVFP4 round-trip & nibble ordering check
    w4 = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
    u16_4 = (w4.view(np.uint32) >> 16).astype("<u2")
    p_raw, p_sh, sc_raw, sc_sh, g_raw, g_sh, e4 = quantize_nvfp4(u16_4.tobytes(), [32, 64], compute_error=True)
    assert p_sh == [32, 32] and sc_sh == [32, 4] and g_sh == [1]
    assert e4 is not None and e4["rel_rms"] < 0.12
    print("SELF_TEST_OK", json.dumps({"rowwise_rel_rms": round(e1["rel_rms"], 5), "nvfp4_rel_rms": round(e4["rel_rms"], 5)}), flush=True)


def bake_full(args: argparse.Namespace) -> None:
    t0 = time.time()
    exl3_pack = Path(args.exl3_pack)
    bf16_model = Path(args.bf16_model)
    dflash2_src = Path(args.dflash2_src)
    out_dir = Path(args.out_dir)

    assert exl3_pack.is_dir(), f"missing --exl3-pack: {exl3_pack}"
    assert bf16_model.is_dir(), f"missing --bf16-model: {bf16_model}"
    assert dflash2_src.is_dir(), f"missing --dflash2-src: {dflash2_src}"
    for i in range(24):
        p = exl3_pack / f"exl3-layer-{i:02d}.safetensors"
        assert p.is_file(), f"missing EXL3 shard: {p}"

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"destination already exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load untouched BF16 dense tensors directly from --bf16-model
    all_dense = load_bf16_dense_tensors(bf16_model)

    llm_out: dict[str, tuple[str, list[int], bytes]] = {}
    vis_out: dict[str, tuple[str, list[int], bytes]] = {}

    bf16_replaced_bytes = 0
    fp8_weight_bytes = 0
    scale_inv_bytes = 0
    embed_scale_bytes = 0
    llm_quant_names: list[str] = []
    vis_quant_names: list[str] = []
    kept_names: list[str] = []
    trunk_spot_err: dict[str, dict[str, Any]] = {}

    for name in sorted(all_dense.keys()):
        dtype, shape, raw = all_dense[name]
        is_visual = name.startswith("model.visual.")
        target = vis_out if is_visual else llm_out
        row_block = should_quantize_trunk(name, dtype, shape)
        if row_block > 0:
            spot = should_spot_check_trunk(name)
            q_raw, q_shape, s_raw, s_shape, err = quantize_fp8_e4m3(
                raw, shape, row_block=row_block, compute_error=spot
            )
            prefix = name[: -len(".weight")]
            target[prefix + ".weight"] = ("F8_E4M3", q_shape, q_raw)
            target[prefix + ".weight_scale_inv"] = ("F32", s_shape, s_raw)
            bf16_replaced_bytes += len(raw)
            fp8_weight_bytes += len(q_raw)
            scale_inv_bytes += len(s_raw)
            if row_block == 1:
                embed_scale_bytes += len(s_raw)
            if is_visual:
                vis_quant_names.append(name)
            else:
                llm_quant_names.append(name)
            if err is not None:
                trunk_spot_err[name] = err
        else:
            target[name] = (dtype, shape, raw)
            kept_names.append(name)

    assert len(llm_quant_names) == 146, f"expected 146 LLM quantized modules, got {len(llm_quant_names)}"
    assert len(vis_quant_names) == 140, f"expected 140 visual quantized modules, got {len(vis_quant_names)}"
    assert llm_out["model.llm.embed.weight"][0] == "F8_E4M3"
    assert llm_out["model.llm.embed.weight_scale_inv"][0] == "F32"
    assert llm_out["model.llm.embed.weight_scale_inv"][1] == [201024, 18], (
        f"embed scale must be [201024, 18], got {llm_out['model.llm.embed.weight_scale_inv'][1]}"
    )
    assert vis_out["model.visual.backbone.embeddings.patch_embedding.weight"][0] == "BF16"
    assert vis_out["model.visual.backbone.embeddings.position_embedding"][0] == "BF16"
    for i in range(24):
        assert llm_out[f"model.llm.layers.{i}.mlp.gate.weight"][0] == "BF16"
        assert llm_out[f"model.llm.layers.{i}.attn.attn_sink_proj.weight"][0] == "BF16"

    fp8_total_written = fp8_weight_bytes + scale_inv_bytes
    print(
        f"trunk quantized {len(llm_quant_names)} LLM (embed 1x128 + 145 128x128) + {len(vis_quant_names)} visual: "
        f"{bf16_replaced_bytes/1e9:.4f} GB BF16 -> {fp8_total_written/1e9:.4f} GB FP8 "
        f"(scales={scale_inv_bytes/1e6:.3f} MB, embed_1x128={embed_scale_bytes/1e6:.3f} MB)",
        flush=True,
    )

    print("writing dense-00001.safetensors (model.llm.*)...", flush=True)
    d1_cnt, d1_data = write_safetensors_raw(out_dir / "dense-00001.safetensors", llm_out, metadata={"format": "pt"})
    print("writing dense-00002.safetensors (model.visual.*)...", flush=True)
    d2_cnt, d2_data = write_safetensors_raw(out_dir / "dense-00002.safetensors", vis_out, metadata={"format": "pt"})
    del all_dense, llm_out, vis_out

    # 2. Hardlink/clone/copy all 24 exl3-layer-00..23.safetensors from --exl3-pack
    exl3_bytes = 0
    for i in range(24):
        fname = f"exl3-layer-{i:02d}.safetensors"
        src_p = exl3_pack / fname
        dst_p = out_dir / fname
        if dst_p.exists():
            dst_p.unlink()
        link_or_copy_file(src_p, dst_p, mode=args.link_mode)
        exl3_bytes += dst_p.stat().st_size

    # 3. Copy non-weight assets from --exl3-pack (fallback --bf16-model); NEVER copy mtp.safetensors
    skip_files = {
        "dense-00001.safetensors",
        "dense-00002.safetensors",
        "model.safetensors.index.json",
        "checkpoint.json",
        "config.json",
        "mtp.safetensors",
        "model-00001-of-00001.safetensors",
        ".cache",
        ".gitattributes",
        "dflash2",
    }
    copied_assets: set[str] = set()
    for base in (exl3_pack, bf16_model):
        for fn in sorted(os.listdir(base)):
            if fn in skip_files or fn in copied_assets or fn.startswith("exl3-layer-") or fn.endswith(".safetensors"):
                continue
            src_p = base / fn
            dst_p = out_dir / fn
            if dst_p.exists():
                continue
            if src_p.is_dir():
                shutil.copytree(src_p, dst_p)
            else:
                link_or_copy_file(src_p, dst_p, mode="copy")
            copied_assets.add(fn)

    assert not (out_dir / "mtp.safetensors").exists(), "mtp.safetensors must not exist in output"

    # 4. Write config.json with mtp_config removed
    cfg_src = exl3_pack / "config.json" if (exl3_pack / "config.json").is_file() else bf16_model / "config.json"
    cfg = json.loads(cfg_src.read_text())
    cfg.pop("mtp_config", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # 5. Bake ModelOpt NVFP4 DFlash2 into out_dir/dflash2/
    vocab_arg = Path(args.dflash2_vocab) if args.dflash2_vocab else None
    df2_info = bake_dflash2_nvfp4(dflash2_src, out_dir / "dflash2", vocab_path=vocab_arg)

    # 6. Rebuild model.safetensors.index.json strictly for dense-00001, dense-00002, and exl3-layer-00..23
    indexed_shards = [
        "dense-00001.safetensors",
        "dense-00002.safetensors",
        *[f"exl3-layer-{i:02d}.safetensors" for i in range(24)],
    ]
    weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    for shard in indexed_shards:
        keys, data_bytes = safetensors_keys(out_dir / shard)
        total_tensor_bytes += data_bytes
        for k in keys:
            assert k not in weight_map, f"duplicate indexed key {k}"
            weight_map[k] = shard
    new_idx = {"metadata": {"total_size": total_tensor_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    # 7. Update checkpoint.json
    d1_sha = sha256_file(out_dir / "dense-00001.safetensors")
    d2_sha = sha256_file(out_dir / "dense-00002.safetensors")
    ckpt_src = exl3_pack / "checkpoint.json"
    ckpt = json.loads(ckpt_src.read_text()) if ckpt_src.is_file() else {"format": "inkling2-mini-exl3-v1", "status": "complete"}
    ckpt["tensor_count"] = len(weight_map)
    asset_files = [a for a in ckpt.get("asset_files", []) if a != "mtp.safetensors"]
    if "dflash2/" not in asset_files:
        asset_files.append("dflash2/")
    ckpt["asset_files"] = asset_files
    ckpt["mtp_dropped"] = True
    ckpt["dense_quantization"] = {
        "format": "block-fp8-e4m3",
        "weight_dtype": "F8_E4M3",
        "block_size": [BLOCK, BLOCK],
        "embed_block_size": [1, BLOCK],
        "scale_dtype": "f32",
        "scale_tensor_suffix": "weight_scale_inv",
        "quantized_modules": len(llm_quant_names) + len(vis_quant_names),
        "llm_quantized_modules": len(llm_quant_names),
        "visual_quantized_modules": len(vis_quant_names),
        "bf16_bytes_replaced": bf16_replaced_bytes,
        "fp8_weight_bytes_written": fp8_weight_bytes,
        "scale_inv_bytes_written": scale_inv_bytes,
        "embed_scale_inv_bytes": embed_scale_bytes,
        "fp8_total_bytes_written": fp8_total_written,
        "bytes_saved": bf16_replaced_bytes - fp8_total_written,
    }
    if isinstance(ckpt.get("provenance"), dict) and isinstance(ckpt["provenance"].get("converter"), dict):
        ckpt["provenance"]["converter"]["repo"] = "https://github.com/grantoverton/Inkling-2-Mini-EXL3"
    ckpt["dflash2"] = {
        "subdir": "dflash2",
        "source_dir": args.dflash2_label,
        "source_model_safetensors_sha256": df2_info["source_model_safetensors_sha256"],
        "quantization": {
            "format": "nvfp4",
            "quant_method": "modelopt",
            "group_size": NVFP4_GROUP,
            "weight_dtype": "U8",
            "scale_dtype": "F8_E4M3",
            "global_scale_dtype": "F32",
            "quantized_modules": df2_info["quantized_modules"],
            "kept_bf16_tensors": df2_info["kept_bf16_tensors"],
            "bf16_bytes_replaced": df2_info["bf16_bytes_replaced"],
            "nvfp4_total_bytes_written": df2_info["nvfp4_total_bytes_written"],
            "bytes_saved": df2_info["bytes_saved"],
            "aggregate_error": df2_info["aggregate_error"],
        },
        "model_safetensors_bytes": df2_info["model_safetensors_bytes"],
        "model_safetensors_sha256": df2_info["model_safetensors_sha256"],
        "config_sha256": df2_info["config_sha256"],
        "vocab": df2_info["vocab"],
    }
    (out_dir / "checkpoint.json").write_text(json.dumps(ckpt, indent=2) + "\n")

    dst_trunk_st = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    dst_allin_st = dst_trunk_st + df2_info["model_safetensors_bytes"]
    dst_allin_all_files = dir_file_bytes(out_dir, recursive=True)

    manifest = {
        "design": "Design B Stage 2: EXL3 all-mcg + 128x128 Block-FP8 dense + 1x128 row-wise FP8 embed + ModelOpt NVFP4 DFlash2 (mtp dropped)",
        "exl3_pack": str(exl3_pack),
        "bf16_model": str(bf16_model),
        "dflash2_src": str(dflash2_src),
        "out_dir": str(out_dir),
        "elapsed_s": round(time.time() - t0, 2),
        "sizes_bytes": {
            "dense_00001": (out_dir / "dense-00001.safetensors").stat().st_size,
            "dense_00002": (out_dir / "dense-00002.safetensors").stat().st_size,
            "exl3_safetensors": exl3_bytes,
            "trunk_safetensors": dst_trunk_st,
            "dflash2_safetensors": df2_info["model_safetensors_bytes"],
            "allin_safetensors": dst_allin_st,
            "allin_all_files": dst_allin_all_files,
        },
        "sizes_gib": {
            "trunk_safetensors": round(dst_trunk_st / (1024 ** 3), 4),
            "dflash2_safetensors": round(df2_info["model_safetensors_bytes"] / (1024 ** 3), 4),
            "allin_safetensors": round(dst_allin_st / (1024 ** 3), 4),
            "allin_all_files": round(dst_allin_all_files / (1024 ** 3), 4),
        },
        "shards": {
            "dense-00001.safetensors": {"bytes": (out_dir / "dense-00001.safetensors").stat().st_size, "tensors": d1_cnt, "data_bytes": d1_data, "sha256": d1_sha},
            "dense-00002.safetensors": {"bytes": (out_dir / "dense-00002.safetensors").stat().st_size, "tensors": d2_cnt, "data_bytes": d2_data, "sha256": d2_sha},
        },
        "index_tensor_count": len(weight_map),
        "trunk_spot_dequant_err": trunk_spot_err,
        "dflash2": df2_info,
    }
    manifest_path = Path(args.manifest_out) if args.manifest_out else (out_dir / "bake-stage2-manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("BAKE_STAGE2_DONE", manifest_path, json.dumps(manifest["sizes_gib"]), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bake Design B Stage 2 pack (CPU-only)")
    p.add_argument("--exl3-pack", type=str, help="EXL3 pack directory containing exl3-layer-00..23.safetensors")
    p.add_argument("--bf16-model", type=str, help="BF16 Inkling-2-Mini model directory")
    p.add_argument("--dflash2-src", type=str, help="Source BF16 DFlash2 checkpoint directory")
    p.add_argument("--out-dir", type=str, help="Output directory")
    p.add_argument("--dflash2-vocab", type=str, default=None, help="Optional df2-vocab-32k.u32 path")
    p.add_argument("--dflash2-label", type=str, default="incoai/Inkling-2-Mini-DFlash2 (fine-tuned r3)",
                   help="Human-readable drafter provenance label written to checkpoint.json")
    p.add_argument("--manifest-out", type=str, default=None, help="Optional output path for manifest JSON")
    p.add_argument("--link-mode", choices=("hardlink", "clone", "copy"), default="hardlink")
    p.add_argument("--dflash2-only", action="store_true", help="Bake NVFP4 DFlash2 weights only into --out-dir")
    p.add_argument("--overwrite", action="store_true", help="Allow writing into an existing non-empty --out-dir")
    p.add_argument("--self-test", action="store_true", help="Run built-in CPU quantization parity self-tests")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        if not args.out_dir:
            return
    if args.dflash2_only:
        assert args.dflash2_src and args.out_dir, "--dflash2-only requires --dflash2-src and --out-dir"
        out_dir = Path(args.out_dir)
        if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
            raise SystemExit(f"destination already exists and is non-empty: {out_dir}")
        vocab_arg = Path(args.dflash2_vocab) if args.dflash2_vocab else None
        info = bake_dflash2_nvfp4(Path(args.dflash2_src), out_dir, vocab_path=vocab_arg)
        manifest_path = Path(args.manifest_out) if args.manifest_out else (out_dir / "dflash2-nvfp4-manifest.json")
        manifest_path.write_text(json.dumps(info, indent=2) + "\n")
        print("BAKE_DFLASH2_ONLY_DONE", manifest_path, flush=True)
        return
    assert args.exl3_pack and args.bf16_model and args.dflash2_src and args.out_dir, (
        "full bake requires --exl3-pack --bf16-model --dflash2-src --out-dir"
    )
    bake_full(args)


if __name__ == "__main__":
    main()
