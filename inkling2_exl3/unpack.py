"""Exact unpack of Inkling-2-Mini packed expert weights to float32.

Canonical matrices per expert, all float32, shape [out, in]:
  gate [1152, 2304] = even rows of w13, up [1152, 2304] = odd rows,
  down [2304, 1152] = w2.
Layers 0-19: NVFP4 (E2M1 nibbles, E4M3 scales /16, per-expert amax and a
per-layer outer_scale_denominator). Layers 20-23: MXFP8 (E4M3 values,
UE8M0 scales /32).
"""

import json
import struct
from pathlib import Path

import numpy as np

SHARD = "model-00001-of-00001.safetensors"
_NVFP4_E2M1_MAX = 6.0
_NVFP4_E4M3_MAX = 448.0
_MODES = {(4, 16): "nvfp4", (4, 32): "mxfp4", (8, 32): "mxfp8"}
IN_FEATURES = {"w13": 2304, "w2": 1152}
OUT_FEATURES = {"w13": 2304, "w2": 2304}

# --- fp8/fp4 value tables, from the OCP format definitions -----------------

def _e4m3_table():
    t = np.empty(256, np.float32)
    for i in range(256):
        s, e, m = (i >> 7) & 1, (i >> 3) & 0xF, i & 0x7
        if e == 0:
            v = (m / 8.0) * 2.0**-6
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[i] = -v if s else v
    t[0x7F] = np.nan
    t[0xFF] = np.nan
    return t


def _ue8m0_table():
    with np.errstate(over="ignore"):
        return np.exp2(np.arange(-127, 129, dtype=np.float64)).astype(np.float32)


def _e2m1_table():
    t = np.empty(16, np.float32)
    for i in range(16):
        s, e, m = (i >> 3) & 1, (i >> 1) & 0x3, i & 1
        if e == 0:
            v = m * 0.5
        else:
            v = (1.0 + m / 2.0) * 2.0 ** (e - 1)
        t[i] = -v if s else v
    return t


_E4M3 = _e4m3_table()
_UE8M0 = _ue8m0_table()
_E2M1 = _e2m1_table()

# --- raw checkpoint reading -------------------------------------------------

_HEADER_CACHE = {}


def _header(path):
    key = str(path)
    if key not in _HEADER_CACHE:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            h = json.loads(f.read(n))
        _HEADER_CACHE[key] = {
            k: (v["dtype"], v["shape"], tuple(v["data_offsets"]), n + 8)
            for k, v in h.items()
            if k != "__metadata__"
        }
    return _HEADER_CACHE[key]


def read_raw(model_dir, name, shard=SHARD):
    """Return (dtype_str, shape, raw bytes) for one checkpoint tensor."""
    path = Path(model_dir) / shard
    dtype, shape, (o0, o1), base = _header(path)[name]
    with open(path, "rb") as f:
        f.seek(base + o0)
        data = f.read(o1 - o0)
    return dtype, shape, data


def expert_raw(model_dir, layer, which):
    """Raw payloads for experts.{which}_weight{,_scale,_amax,_outer_scale_denominator}."""
    p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    out = {}
    for suffix in ("", "_scale", "_amax", "_outer_scale_denominator"):
        try:
            out[suffix] = read_raw(model_dir, p + suffix)
        except KeyError:
            out[suffix] = None
    return out


# --- decoder A: the runtime path (MLX dequantize on sanitize's tensors) -----

def _global_scale_np(amax_bytes, denom_bytes):
    amax = np.frombuffer(amax_bytes, np.float32)
    denom = np.frombuffer(denom_bytes, np.float32)[0]
    return (amax.astype(np.float32) * np.float32(_NVFP4_E2M1_MAX * _NVFP4_E4M3_MAX / denom)).astype(
        np.float32
    )


def dequant_runtime(raw, in_features):
    """[E, out, in] float32, as the mlx-lm runtime's QuantizedSwitchLinear.

    raw = expert_raw(...) dict; mirrors checkpoint.py::sanitize lines ~96-139.
    """
    import mlx.core as mx

    _, w_shape, w_bytes = raw[""]
    _, s_shape, s_bytes = raw["_scale"]
    w = mx.array(np.frombuffer(w_bytes, np.uint8).reshape(w_shape)).view(mx.uint32)
    s = mx.array(np.frombuffer(s_bytes, np.uint8).reshape(s_shape))
    group = in_features // s.shape[-1]
    bits = w.shape[-1] * 32 // in_features
    gs = None
    if raw["_amax"] is not None and raw["_outer_scale_denominator"] is not None:
        gs = mx.array(_global_scale_np(raw["_amax"][2], raw["_outer_scale_denominator"][2]))
    if gs is None:
        out = mx.dequantize(
            w, s, None, group_size=group, bits=bits,
            mode=_MODES[(bits, group)], dtype=mx.float32,
        )
        return np.array(out).astype(np.float32)
    rows = [
        mx.dequantize(
            w[e], s[e], None, group_size=group, bits=bits,
            mode=_MODES[(bits, group)], global_scale=gs[e], dtype=mx.float32,
        )
        for e in range(w.shape[0])
    ]
    return np.array(mx.stack(rows)).astype(np.float32)


# --- decoder B: independent NumPy decode from the format definition ---------

def dequant_numpy(raw, in_features):
    """[E, out, in] float32, pure NumPy from the packed checkpoint bytes."""
    w_dtype, w_shape, w_bytes = raw[""]
    s_dtype, s_shape, s_bytes = raw["_scale"]
    group = in_features // s_shape[-1]
    if w_dtype == "U8" and s_dtype == "F8_E4M3" and group == 16:
        w = np.frombuffer(w_bytes, np.uint8).reshape(w_shape)
        # Little-endian nibble order: even element = low nibble, odd = high.
        nib = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(w_shape[0], w_shape[1], w_shape[2] * 2)
        q = _E2M1[nib]
        gs = _global_scale_np(raw["_amax"][2], raw["_outer_scale_denominator"][2])
        # Kernel order (verified bit-identical vs mx.dequantize): the per-block
        # E4M3 scale is first multiplied by global_scale / (E2M1_MAX*E4M3_MAX),
        # then each nibble value multiplies the combined scale.
        gdiv = (gs / np.float32(_NVFP4_E2M1_MAX * _NVFP4_E4M3_MAX)).astype(np.float32)
        sc = _E4M3[np.frombuffer(s_bytes, np.uint8).reshape(s_shape)]
        sc = sc * gdiv[:, None, None]
        return q * np.repeat(sc, group, axis=-1)
    if w_dtype == "F8_E4M3" and s_dtype == "U8" and group == 32:
        q = _E4M3[np.frombuffer(w_bytes, np.uint8).reshape(w_shape)]
        sc = np.repeat(_UE8M0[np.frombuffer(s_bytes, np.uint8).reshape(s_shape)], group, axis=-1)
        return q * sc
    raise ValueError(f"unrecognized packed layout: {w_dtype}/{s_dtype}/group{group}")


# --- public helpers ----------------------------------------------------------

def unpack_expert(model_dir, layer, which, decoder=dequant_numpy):
    """[128, out, in] float32 for which in {"w13", "w2"}."""
    return decoder(expert_raw(model_dir, layer, which), IN_FEATURES[which])


def unpack_layer(model_dir, layer, decoder=dequant_numpy):
    """Canonical float32 expert matrices: {gate,up,down} each [128, out, in]."""
    w13 = unpack_expert(model_dir, layer, "w13", decoder)
    w2 = unpack_expert(model_dir, layer, "w2", decoder)
    return {
        "gate": np.ascontiguousarray(w13[:, 0::2]),
        "up": np.ascontiguousarray(w13[:, 1::2]),
        "down": w2,
    }
