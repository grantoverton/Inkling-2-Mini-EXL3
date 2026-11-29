"""Unit checks for convert_inkling2 math (CPU ok; ponyexl3 optional)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inkling2_exl3 import convert_inkling2 as C

_HAS_PONYEXL3 = importlib.util.find_spec("ponyexl3") is not None
_REQUIRES_PONY = pytest.mark.skipif(not _HAS_PONYEXL3, reason="requires optional [apple] extra (ponyexl3)")


@_REQUIRES_PONY
def test_inner_hessian():
    from ponyexl3.ref.hadamard import had_r_128

    rng = np.random.default_rng(0)
    n, d = 512, 256  # small: 2 hadamard blocks
    X = rng.standard_normal((n, d)).astype(np.float32)
    suh = (rng.standard_normal(d) * 0.5 + 1.0).astype(np.float32)
    X_inner = had_r_128(X, pre_scale=suh).astype(np.float32)
    H_direct = (X_inner.T @ X_inner / n).astype(np.float32)
    H_pub = (X.T @ X / n).astype(np.float32)
    H_mine = C.inner_hessian(H_pub, suh)
    err = np.abs(H_direct - H_mine).max()
    rel = err / (np.abs(H_direct).max() + 1e-9)
    print(f"inner_hessian: max_abs_err={err:.3e} rel={rel:.3e}")
    assert rel < 1e-4, "inner_hessian mismatch"


def test_stack_public():
    rng = np.random.default_rng(1)
    E, out, inn = 4, 6, 8  # tiny non-16 dims are fine for layout check only
    mats = rng.standard_normal((E, out, inn)).astype(np.float32)
    w = C.stack_public(mats)
    assert w.shape == (inn, E * out), w.shape
    for e in range(E):
        blk = w[:, e * out : (e + 1) * out]
        assert np.allclose(blk, mats[e].T), f"expert {e} block mismatch"
    print("stack_public: OK")


@_REQUIRES_PONY
def test_expert_tensor_shapes():
    rng = np.random.default_rng(2)
    inn, out = 2304, 1152
    packed = rng.integers(0, 65535, size=(inn // 16, 128 * (out // 16), 64),
                          dtype=np.uint16)
    suh = rng.standard_normal(inn).astype(np.float32)
    svh = rng.standard_normal(128 * out).astype(np.float32)
    # uniform-K path: one K group covering all 128 experts
    names = list(C.expert_tensors_for_projection(
        0, "gate_proj", {4: packed}, {4: list(range(128))}, suh, svh))
    assert len(names) == 128 * 4
    d = dict(names)
    k0 = "model.llm.layers.0.mlp.experts.0.gate_proj"
    assert d[f"{k0}.trellis"].shape == (144, 72, 64)
    assert d[f"{k0}.trellis"].dtype == np.int16
    assert d[f"{k0}.suh"].shape == (2304,) and d[f"{k0}.suh"].dtype == np.float16
    assert d[f"{k0}.svh"].shape == (1152,) and d[f"{k0}.svh"].dtype == np.float16
    assert d[f"{k0}.mcg"].dtype == np.int32 and d[f"{k0}.mcg"].shape == ()
    assert int(d[f"{k0}.mcg"].view(np.uint32)) == 0xCBAC1FED
    # expert 127 slice check
    k127 = "model.llm.layers.0.mlp.experts.127.gate_proj"
    assert np.array_equal(d[f"{k127}.svh"], svh[127 * out : 128 * out].astype(np.float16))
    print("expert_tensor_shapes: OK")

    # down_proj dims
    packed_d = rng.integers(0, 65535, size=(72, 128 * 144, 64), dtype=np.uint16)
    suh_d = rng.standard_normal(1152).astype(np.float32)
    svh_d = rng.standard_normal(128 * 2304).astype(np.float32)
    names_d = list(C.expert_tensors_for_projection(
        3, "down_proj", {4: packed_d}, {4: list(range(128))}, suh_d, svh_d))
    d_d = dict(names_d)
    kd = "model.llm.layers.3.mlp.experts.5.down_proj"
    assert d_d[f"{kd}.trellis"].shape == (72, 144, 64)
    assert d_d[f"{kd}.suh"].shape == (1152,)
    assert d_d[f"{kd}.svh"].shape == (2304,)
    print("down_proj shapes: OK")

    # mixed-K path: even experts K=4 (packed_size 64), odd experts K=3 (48)
    rng = np.random.default_rng(3)
    p4 = rng.integers(0, 65535, size=(144, 64 * 72, 64), dtype=np.uint16)
    p3 = rng.integers(0, 65535, size=(144, 64 * 72, 48), dtype=np.uint16)
    ks = C.expert_k_schedule("4,3")
    groups = C.k_expert_groups(ks)
    names_m = list(C.expert_tensors_for_projection(
        0, "gate_proj", {4: p4, 3: p3}, groups, suh, svh))
    d_m = dict(names_m)
    assert len(names_m) == 128 * 4
    e0 = "model.llm.layers.0.mlp.experts.0.gate_proj"
    e1 = "model.llm.layers.0.mlp.experts.1.gate_proj"
    assert d_m[f"{e0}.trellis"].shape == (144, 72, 64)   # K=4 expert
    assert d_m[f"{e1}.trellis"].shape == (144, 72, 48)   # K=3 expert
    # spot-check trellis contents land in the right expert slot:
    # expert 2 is K=4 at group position 1 -> packed cols [72:144]
    assert np.array_equal(
        d_m[f"{e0}.trellis"], p4[:, 0:72, :].astype(np.int16))
    e2 = "model.llm.layers.0.mlp.experts.2.gate_proj"
    assert np.array_equal(
        d_m[f"{e2}.trellis"], p4[:, 72:144, :].astype(np.int16))
    e3 = "model.llm.layers.0.mlp.experts.3.gate_proj"
    assert np.array_equal(
        d_m[f"{e3}.trellis"], p3[:, 72:144, :].astype(np.int16))
    print("mixed-K shapes+routing: OK")

    # fractional-K path: K=2.5 -> mul1 codebook marker, packed_size 40
    p25 = rng.integers(0, 65535, size=(144, 64 * 72, 40), dtype=np.uint16)
    ks_f = C.expert_k_schedule("4,2.5")
    groups_f = C.k_expert_groups(ks_f)
    names_f = list(C.expert_tensors_for_projection(
        0, "gate_proj", {4: p4, 2.5: p25}, groups_f, suh, svh))
    d_f = dict(names_f)
    assert len(names_f) == 128 * 4  # trellis+suh+svh+marker per expert
    ef0 = "model.llm.layers.0.mlp.experts.0.gate_proj"
    ef1 = "model.llm.layers.0.mlp.experts.1.gate_proj"
    assert d_f[f"{ef0}.trellis"].shape == (144, 72, 64)    # K=4 int -> mcg
    assert f"{ef0}.mcg" in d_f and f"{ef0}.mul1" not in d_f
    assert d_f[f"{ef1}.trellis"].shape == (144, 72, 40)    # K=2.5 -> mul1
    assert f"{ef1}.mul1" in d_f and f"{ef1}.mcg" not in d_f
    assert int(d_f[f"{ef1}.mul1"].view(np.uint32)) == 0x83DCD12D
    print("frac-K shapes+markers: OK")


@_REQUIRES_PONY
def test_k_helpers():
    assert C.norm_k(2.5) == 2.5 and C.norm_k(4.0) == 4
    assert C.is_frac_k(2.5) and not C.is_frac_k(4)
    assert C.cb_marker_for_k(2.5) == (".mul1", 0x83DCD12D)
    assert C.cb_marker_for_k(4) == (".mcg", 0xCBAC1FED)
    # k-map resolution precedence
    m = {"17:gate_proj": C.uniform_expert_ks(3.5),
         "17:*": C.uniform_expert_ks(3),
         "*": C.uniform_expert_ks(4)}
    assert C.proj_expert_ks(17, "gate_proj", k_map=m)[0] == 3.5
    assert C.proj_expert_ks(17, "up_proj", k_map=m)[0] == 3
    assert C.proj_expert_ks(0, "down_proj", k_map=m)[0] == 4
    # k_map wins over --k-cycle when both are given
    assert C.proj_expert_ks(0, "down_proj", k_map=m,
                            expert_ks=[2.5] * 128)[0] == 4
    # ...but a k_map that doesn't cover this (layer,proj) falls through
    m2 = {"5:down_proj": C.uniform_expert_ks(3.5)}
    assert C.proj_expert_ks(0, "down_proj", k_map=m2,
                            expert_ks=[2.5] * 128)[0] == 2.5
    print("k helpers: OK")


def test_mcg_i32():
    v = C._i32_scalar(C.MCG_MULT)
    assert v.dtype == np.int32 and v.shape == ()
    assert int(v.view(np.uint32)) == 0xCBAC1FED
    print("mcg i32: OK")


if __name__ == "__main__":
    test_inner_hessian()
    test_stack_public()
    test_expert_tensor_shapes()
    test_k_helpers()
    test_mcg_i32()
    print("ALL UNIT TESTS PASSED")
