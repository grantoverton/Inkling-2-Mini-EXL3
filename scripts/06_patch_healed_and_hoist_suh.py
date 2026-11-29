#!/usr/bin/env python3
"""Patch a Stage 2 Design B pack with KL-healed dense weights and EXL3 suh/svh scales,
optionally applying per-layer mean regularization to gate_proj.suh & up_proj.suh so
24/24 layers share identical input rotation scales (enabling TensorFold rotate hoist).

Why per-layer suh mean hoist matters:
  During unconstrained KL distillation, each expert's suh vector drifts independently,
  disabling TensorFold's shared input Hadamard rotation hoist (TF_EXL3_ROT_HOIST=1),
  which expects all 128 experts in a layer's gate_proj (and separately up_proj) to share
  an identical FP16 suh vector. Averaging the 128 healed gate_proj.suh vectors and the
  128 healed up_proj.suh vectors per layer restores 24/24 shared rotation hoist while
  keeping down_proj.suh per-expert (fused inside SwiGLU+rot) and improving 6-domain KL.

Usage:
    python scripts/06_patch_healed_and_hoist_suh.py \
        --base-pack ./work/packs/stage2-preheal \
        --healed-dense ./work/healing/best_healed_dense.safetensors \
        --healed-scales ./work/healing/best_healed_exl3_scales.safetensors \
        --hoist-suh-mean \
        --out-pack ./work/packs/stage2-healed-hoist
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


def _load_baker():
    baker_path = Path(__file__).resolve().parent / "07_bake_design_b.py"
    spec = importlib.util.spec_from_file_location("bake_design_b", baker_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_suh_mean_hoist(
    layer_tensors: dict[str, tuple[str, list[int], bytes]],
    layer_idx: int,
    projections: tuple[str, ...] = ("gate_proj", "up_proj"),
) -> dict[str, float]:
    """Average suh across all 128 experts per (layer, projection) in FP32 and cast to FP16."""
    stats: dict[str, float] = {}
    for proj in projections:
        keys = [f"model.llm.layers.{layer_idx}.mlp.experts.{e}.{proj}.suh" for e in range(128)]
        arrs = [np.frombuffer(layer_tensors[k][2], dtype=np.float16).astype(np.float32) for k in keys]
        stacked = np.stack(arrs, axis=0)  # [128, hidden]
        mean_f32 = stacked.mean(axis=0)
        mean_f16 = mean_f32.astype(np.float16)
        assert np.all(np.isfinite(mean_f16)), f"non-finite mean suh at L{layer_idx}.{proj}"
        max_dev = float(np.max(np.abs(stacked - mean_f16.astype(np.float32)[None, :])))
        raw_bytes = mean_f16.tobytes()
        shape = list(mean_f16.shape)
        for k in keys:
            layer_tensors[k] = ("F16", shape, raw_bytes)
        stats[proj] = max_dev
    return stats


def patch_pack(
    base_pack: Path,
    healed_dense: Path,
    healed_scales: Path,
    out_pack: Path,
    *,
    hoist_suh_mean: bool = True,
    link_mode: str = "hardlink",
    healing_stage: str = "v5-step30",
) -> None:
    baker = _load_baker()
    t0 = time.time()
    out_pack.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Reading healed dense from {healed_dense}...", flush=True)
    dense_raw = baker.read_safetensors_raw(healed_dense)
    base_d1_hdr, _ = baker.read_safetensors_header(base_pack / "dense-00001.safetensors")
    base_d1_hdr.pop("__metadata__", None)
    base_nonscale = {k: v for k, v in base_d1_hdr.items() if not k.endswith("_scale_inv")}
    assert set(dense_raw.keys()) == set(base_nonscale.keys()), "healed dense key mismatch vs dense-00001"

    llm_out: dict[str, tuple[str, list[int], bytes]] = {}
    q_count = 0
    for name in sorted(dense_raw.keys()):
        dtype, shape, raw = dense_raw[name]
        row_block = baker.should_quantize_trunk(name, dtype, shape)
        if row_block > 0:
            assert base_d1_hdr[name]["dtype"] == "F8_E4M3", f"unexpected FP8 target {name}"
            q_raw, q_shape, s_raw, s_shape, _ = baker.quantize_fp8_e4m3(
                raw, shape, row_block=row_block, compute_error=False
            )
            llm_out[name] = ("F8_E4M3", q_shape, q_raw)
            s_name = name[:-7] + ".weight_scale_inv" if name.endswith(".weight") else name + "_scale_inv"
            assert s_name in base_d1_hdr, f"unexpected scale name {s_name}"
            assert list(s_shape) == list(base_d1_hdr[s_name]["shape"]), f"scale shape mismatch {s_name}"
            llm_out[s_name] = ("F32", s_shape, s_raw)
            q_count += 1
        else:
            assert dtype == base_d1_hdr[name]["dtype"], f"dtype mismatch {name}: {dtype} vs {base_d1_hdr[name]}"
            assert list(shape) == list(base_d1_hdr[name]["shape"]), f"shape mismatch {name}"
            llm_out[name] = (dtype, shape, raw)

    assert q_count == 146, f"expected 146 FP8 LLM tensors, got {q_count}"
    assert set(llm_out.keys()) == set(base_d1_hdr.keys()), "dense-00001 output key mismatch"
    cnt, nbytes = baker.write_safetensors_raw(
        out_pack / "dense-00001.safetensors", llm_out, metadata={"format": "pt"}
    )
    print(f"      wrote dense-00001.safetensors ({cnt} tensors, {nbytes / 1e9:.3f} GB) in {time.time() - t0:.1f}s", flush=True)
    del dense_raw, llm_out

    print(f"[2/4] Reading healed EXL3 scales from {healed_scales}...", flush=True)
    scales_raw = baker.read_safetensors_raw(healed_scales)
    assert len(scales_raw) == 18432, f"expected 18432 EXL3 scales, got {len(scales_raw)}"

    print(f"[3/4] Patching exl3-layer-00..23.safetensors (hoist_suh_mean={hoist_suh_mean})...", flush=True)
    patched_total = 0
    changed_elems = 0
    total_elems = 0
    max_abs_diff = 0.0
    max_hoist_dev = 0.0
    t1 = time.time()
    for i in range(24):
        fname = f"exl3-layer-{i:02d}.safetensors"
        layer_t = baker.read_safetensors_raw(base_pack / fname)
        p_layer = 0
        for k in list(layer_t.keys()):
            if k.endswith(".suh") or k.endswith(".svh"):
                assert k in scales_raw, f"missing healed scale {k}"
                h_dt, h_sh, h_raw = scales_raw[k]
                b_dt, b_sh, b_raw = layer_t[k]
                assert h_dt == b_dt == "F16", f"scale dtype mismatch {k}: {h_dt} vs {b_dt}"
                assert h_sh == b_sh, f"scale shape mismatch {k}: {h_sh} vs {b_sh}"
                ha = np.frombuffer(h_raw, dtype=np.float16)
                ba = np.frombuffer(b_raw, dtype=np.float16)
                assert np.all(np.isfinite(ha)), f"non-finite healed scale {k}"
                diff = np.abs(ha.astype(np.float32) - ba.astype(np.float32))
                changed_elems += int(np.count_nonzero(ha.view(np.uint16) != ba.view(np.uint16)))
                total_elems += int(ha.size)
                max_abs_diff = max(max_abs_diff, float(diff.max()))
                layer_t[k] = (h_dt, h_sh, h_raw)
                p_layer += 1
        assert p_layer == 768, f"layer {i}: expected 768 scales patched, got {p_layer}"
        if hoist_suh_mean:
            h_stats = apply_suh_mean_hoist(layer_t, i)
            max_hoist_dev = max(max_hoist_dev, max(h_stats.values()))
        patched_total += p_layer
        baker.write_safetensors_raw(out_pack / fname, layer_t, metadata={"format": "pt"})
        del layer_t
    print(
        f"      patched {patched_total} EXL3 scale tensors ({changed_elems}/{total_elems} = "
        f"{100.0 * changed_elems / total_elems:.2f}% FP16 elements moved, max_abs_diff={max_abs_diff:.5f}, "
        f"max_hoist_dev={max_hoist_dev:.5f}) in {time.time() - t1:.1f}s",
        flush=True,
    )

    print("[4/4] Linking untouched shards and updating checkpoint.json...", flush=True)
    for fn in sorted(os.listdir(base_pack)):
        if fn in ("dense-00001.safetensors", "checkpoint.json") or fn.startswith("exl3-layer-"):
            continue
        src = base_pack / fn
        dst = out_pack / fn
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            baker.link_or_copy_file(src, dst, mode=link_mode)

    ckpt_p = base_pack / "checkpoint.json"
    if ckpt_p.is_file():
        ckpt = json.loads(ckpt_p.read_text())
        ckpt["healing"] = {
            "stage": healing_stage,
            "method": (
                "Dense Block-FP8 STE QAT + EXL3 scale SFT with KL distillation to BF16 teacher "
                "(zero-overlap calibration, EXL3 trellis codes frozen)"
            ),
            "suh_shared_hoist": (
                "24/24 layers shared gate_proj.suh & up_proj.suh (mean-regularized)"
                if hoist_suh_mean
                else "per-expert (unhoisted)"
            ),
        }
        (out_pack / "checkpoint.json").write_text(json.dumps(ckpt, indent=2) + "\n")

    print(f"PATCH_PACK_DONE out={out_pack} elapsed={time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-pack", required=True, help="Input baked Stage 2 Design B pack directory")
    ap.add_argument("--healed-dense", required=True, help="Healed dense weights .safetensors")
    ap.add_argument("--healed-scales", required=True, help="Healed EXL3 suh/svh scales .safetensors")
    ap.add_argument("--out-pack", required=True, help="Output healed pack directory")
    ap.add_argument("--hoist-suh-mean", action="store_true", default=True,
                    help="Average gate_proj.suh & up_proj.suh across all 128 experts per layer (default: enabled)")
    ap.add_argument("--no-hoist-suh-mean", dest="hoist_suh_mean", action="store_false",
                    help="Keep per-expert healed suh vectors (disables rotate hoist)")
    ap.add_argument("--link-mode", choices=("hardlink", "clone", "copy"), default="hardlink")
    ap.add_argument("--healing-stage", default="v5-step30")
    args = ap.parse_args()

    patch_pack(
        Path(args.base_pack),
        Path(args.healed_dense),
        Path(args.healed_scales),
        Path(args.out_pack),
        hoist_suh_mean=args.hoist_suh_mean,
        link_mode=args.link_mode,
        healing_stage=args.healing_stage,
    )


if __name__ == "__main__":
    main()
