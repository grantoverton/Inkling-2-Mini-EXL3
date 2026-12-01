"""CPU unit tests for Stage 2 Design B FP8/NVFP4 quantization, suh mean hoist,
bit allocation invariants, and Float64 Teacher-Forced KL scoring."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load_script(name: str):
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fp8_and_nvfp4_self_test():
    baker = _load_script("07_bake_design_b.py")
    baker.run_self_test()


def test_block_fp8_128x128_roundtrip():
    baker = _load_script("07_bake_design_b.py")
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((256, 384)) * 0.08).astype(np.float32)
    u16 = (w.view(np.uint32) >> 16).astype("<u2")
    q_raw, q_sh, s_raw, s_sh, err = baker.quantize_fp8_e4m3(
        u16.tobytes(), [256, 384], row_block=128, compute_error=True
    )
    assert q_sh == [256, 384]
    assert s_sh == [2, 3]
    q_u8 = np.frombuffer(q_raw, dtype=np.uint8)
    assert not np.any((q_u8 & 0x7F) == 0x7F), "E4M3FN NaN byte emitted"
    assert err is not None and err["rel_rms"] < 0.04


def test_suh_mean_hoist_restores_exact_equality():
    patcher = _load_script("06_patch_healed_and_hoist_suh.py")
    rng = np.random.default_rng(123)
    layer_t: dict[str, tuple[str, list[int], bytes]] = {}
    hidden = 64
    for e in range(128):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            v = (1.0 + rng.normal(0.0, 0.01, size=(hidden,))).astype(np.float16)
            layer_t[f"model.llm.layers.5.mlp.experts.{e}.{proj}.suh"] = ("F16", [hidden], v.tobytes())

    orig_down_0 = layer_t["model.llm.layers.5.mlp.experts.0.down_proj.suh"][2]
    orig_down_1 = layer_t["model.llm.layers.5.mlp.experts.1.down_proj.suh"][2]
    stats = patcher.apply_suh_mean_hoist(layer_t, layer_idx=5)
    assert "gate_proj" in stats and "up_proj" in stats

    # All 128 gate_proj.suh must now be byte-identical, and all 128 up_proj.suh byte-identical
    g0 = layer_t["model.llm.layers.5.mlp.experts.0.gate_proj.suh"][2]
    u0 = layer_t["model.llm.layers.5.mlp.experts.0.up_proj.suh"][2]
    for e in range(128):
        assert layer_t[f"model.llm.layers.5.mlp.experts.{e}.gate_proj.suh"][2] == g0
        assert layer_t[f"model.llm.layers.5.mlp.experts.{e}.up_proj.suh"][2] == u0
    # down_proj.suh remains per-expert and untouched
    assert layer_t["model.llm.layers.5.mlp.experts.0.down_proj.suh"][2] == orig_down_0
    assert layer_t["model.llm.layers.5.mlp.experts.1.down_proj.suh"][2] == orig_down_1
    assert orig_down_0 != orig_down_1


def test_shipped_allocation_invariants():
    alloc_path = REPO_ROOT / "configs" / "alloc-mcg-2.50bpw-perproj.json"
    doc = json.loads(alloc_path.read_text())
    assert doc["codebook"] == "mcg"
    assert doc["single_codebook_const_cb_compatible"] is True
    assert doc["odd_halves_units_count"] == 0
    assert doc["fast_decode_k_units_count"] == 72
    assert doc["expert_k_histogram"] == {"2": 4864, "3": 4352}
    assert abs(doc["estimated_bpw"] - 2.493068) < 1e-4

    # Verify analytic allocator also stays 100% single-codebook mcg within budget
    alloc_mod = _load_script("04_sensitivity_alloc.py")
    gen = alloc_mod.build_allocation(alloc_mod.default_units(), codebook="mcg", target_bpw=2.50)
    assert gen["codebook"] == "mcg"
    assert gen["odd_halves_units_count"] == 0
    assert gen["estimated_bpw"] <= 2.50 + 1e-6


def test_float64_kl_scorer_controls():
    scorer = _load_script("09_eval_float64_kl.py")
    rng = np.random.default_rng(0)
    seq_len, vocab = 32, 128
    logits = rng.standard_normal((seq_len, vocab)).astype(np.float32) * 2.0
    ids = rng.integers(0, vocab, size=(seq_len,), dtype=np.int64)

    # Control 1: identical logits -> exact KL = 0, top1 = 1.0, top5 = 1.0
    same_id, sh_id = {}, {}
    same_id = {"kl": [], "tv": [], "top1": [], "top5": []}
    sh_id = {"nll_teacher": [], "nll_student": [], "teacher_correct": [], "student_correct": []}
    scorer.accumulate_pair(logits, logits, ids, vocab, same_id, sh_id, chunk=16)
    res_id = scorer.finalize(same_id, sh_id)
    assert res_id is not None
    assert res_id["kl_mean"] == 0.0
    assert res_id["top1_agreement"] == 1.0
    assert res_id["top5_agreement"] == 1.0
    assert abs(res_id["nll_delta"]) < 1e-12

    # Control 2: noisy student logits -> strictly positive KL
    noisy = logits + rng.standard_normal((seq_len, vocab)).astype(np.float32) * 0.5
    same_n = {"kl": [], "tv": [], "top1": [], "top5": []}
    sh_n = {"nll_teacher": [], "nll_student": [], "teacher_correct": [], "student_correct": []}
    scorer.accumulate_pair(logits, noisy, ids, vocab, same_n, sh_n, chunk=16)
    res_n = scorer.finalize(same_n, sh_n)
    assert res_n is not None
    assert res_n["kl_mean"] > 0.05
    assert res_n["student_ppl"] > 0.0


def test_v2_zero_bw_encoders_and_allocation():
    v2 = _load_script("07b_bake_v2_zero_bw.py")
    res = v2.run_self_test()
    assert res["nvfp4_4over6_sqnr_db"] >= 20.0
    assert res["exl3_k4_embed_roundtrip_err"] < 1e-5

    v2_alloc_path = REPO_ROOT / "configs" / "alloc-mcg-2.67bpw-v2-perproj.json"
    doc = json.loads(v2_alloc_path.read_text())
    assert doc["codebook"] == "mcg"
    assert doc["single_codebook_const_cb_compatible"] is True
    assert doc["odd_halves_units_count"] == 0
    assert doc["fast_decode_k_units_count"] == 72
    assert doc["expert_k_histogram"] == {"2": 3328, "3": 5888}
    assert abs(doc["realized_mean_k"] - 2.638889) < 1e-4
    assert abs(doc["estimated_bpw"] - 2.659734) < 1e-4
    for layer in range(24):
        assert doc["units"][f"{layer:02d}:down_proj"]["uniform_k"] == 3


if __name__ == "__main__":
    test_fp8_and_nvfp4_self_test()
    test_block_fp8_128x128_roundtrip()
    test_suh_mean_hoist_restores_exact_equality()
    test_shipped_allocation_invariants()
    test_float64_kl_scorer_controls()
    test_v2_zero_bw_encoders_and_allocation()
    print("ALL_UNIT_TESTS_PASSED")
