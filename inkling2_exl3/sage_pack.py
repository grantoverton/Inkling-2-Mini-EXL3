"""SAGE/REXL3 fractional-K EXL3 pack loader + fast decode for KL eval.

Reads HF-standard shards (model.safetensors.index.json + model-*.safetensors),
builds EXL3Layer per expert projection, decodes via ponyexl3's Metal path
(integer K) or the vectorized frac-K path (half-integer K, mul1 codebook).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
from safetensors import safe_open

from ponyexl3.ref.layer import EXL3Layer
from ponyexl3.convert.hessian import reconstruct_oracle_public_fast

_PACK_PREFIX = "model.llm.layers.{L}.mlp.experts.{e}.{p}"
_PROJ_CANON = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_PROJ_SHAPE = {"gate": (128, 1152, 2304), "up": (128, 1152, 2304), "down": (128, 2304, 1152)}


class SagePack:
    def __init__(self, pack_path: str):
        self.pack_path = pack_path
        idx_path = os.path.join(pack_path, "model.safetensors.index.json")
        with open(idx_path) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._shards: dict[str, safe_open] = {}

    def tensor(self, key: str) -> np.ndarray:
        fn = self.weight_map[key]
        if fn not in self._shards:
            self._shards[fn] = safe_open(os.path.join(self.pack_path, fn), framework="np")
        return self._shards[fn].get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.weight_map


@lru_cache(maxsize=4)
def _pack(pack_path: str) -> SagePack:
    return SagePack(pack_path)


def _decode_layer_trellis(trellis: np.ndarray, suh, svh, K: float) -> np.ndarray:
    """Public weight matrix (in_features, out_features) fp16."""
    trellis = np.ascontiguousarray(trellis, dtype=np.uint16)
    if float(K).is_integer():
        lay = EXL3Layer(
            key="x", in_features=trellis.shape[0] * 16,
            out_features=trellis.shape[1] * 16, k=int(K),
            trellis=trellis, suh=suh, svh=svh, mcg=False, mul1=True,
        )
        return np.asarray(reconstruct_oracle_public_fast(lay))
    from inkling2_exl3.frac_decode_mlx import reconstruct_public_fast_frac
    return reconstruct_public_fast_frac(trellis, suh, svh, float(K), mul1=True)


def sage_layer_matrices(pack_path: str, layer: int) -> dict[str, np.ndarray]:
    """Decode one SAGE pack layer -> {gate,up,down} [128,out,in] float32."""
    pack = _pack(pack_path)
    m = {c: np.empty(s, dtype=np.float32) for c, s in _PROJ_SHAPE.items()}
    for proj, canon in _PROJ_CANON.items():
        for e in range(128):
            base = _PACK_PREFIX.format(L=layer, e=e, p=proj)
            trellis = pack.tensor(base + ".trellis")
            K = trellis.shape[2] / 16
            if float(K).is_integer():
                K = int(K)
            pub = _decode_layer_trellis(
                trellis, pack.tensor(base + ".suh"), pack.tensor(base + ".svh"), K,
            ).astype(np.float32)
            m[canon][e] = np.ascontiguousarray(pub.T)
    return m
