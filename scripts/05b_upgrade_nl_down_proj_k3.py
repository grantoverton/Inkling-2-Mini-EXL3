#!/usr/bin/env python3
"""Upgrade a V1 2.50 bpw EXL3 pack to the V2 2.67 bpw expert schedule.

Re-quantizes ONLY the 12 non-looped down_proj expert units (L00..05 and L18..23,
1,536 matrices total) from K=2 to K=3 single-codebook mcg using matching loop-aware
Hessians, and splices them onto the existing V1 layer shards while preserving all
gate_proj and up_proj matrices and 24/24 shared rotation scales (suh).

Looped layers L06..17 are hardlinked unchanged, and quantization_config.json is
updated to reflect 5,888 K=3 + 3,328 K=2 all-mcg expert modules (2.6389 nominal
trellis bpw / 2.67 bpw effective).

Usage:
    python scripts/05b_upgrade_nl_down_proj_k3.py \
        --model-dir ./work/Inkling-2-Mini \
        --base-2p50-pack ./work/packs/inkling2-exl3-v1-raw \
        --hessians ./work/hessians/inkling2-layerwise.npz \
        --out-exl3-dir ./work/packs/inkling2-exl3-v2-raw
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NON_LOOPED_LAYERS = (0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23)


def update_quantization_config_for_nl_k3(src_pack: Path, out_exl3_dir: Path) -> float:
    """Copy non-layer metadata and update quantization_config.json for K=3 NL down_proj."""
    for fn in sorted(os.listdir(src_pack)):
        if (
            fn.startswith("exl3-layer-")
            or fn.startswith("dense-")
            or fn in ("SHA256SUMS", "model.safetensors.index.json")
        ):
            continue
        src, dst = src_pack / fn, out_exl3_dir / fn
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    qcfg_p = out_exl3_dir / "quantization_config.json"
    qcfg = json.loads(qcfg_p.read_text(encoding="utf-8"))
    storage = qcfg["tensor_storage"]
    updated = 0
    for layer in NON_LOOPED_LAYERS:
        for expert in range(128):
            key = f"model.llm.layers.{layer}.mlp.experts.{expert}.down_proj"
            info = storage[key]
            info["bits_per_weight"] = 3.0
            info["mcg_multiplier"] = 0xCBAC1FED
            info.pop("mul1_multiplier", None)
            tr_k = f"{key}.trellis"
            info["stored_tensors"][tr_k] = {
                "dtype": "I16",
                "shape": [72, 144, 48],
                "n_bytes": 72 * 144 * 48 * 2,
            }
            updated += 1
    bpws = [float(v["bits_per_weight"]) for v in storage.values() if v.get("quant_format") == "exl3"]
    avg_bpw = round(sum(bpws) / max(1, len(bpws)), 4)
    qcfg["bits"] = avg_bpw
    qcfg["bits_per_weight"] = avg_bpw
    qcfg_p.write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")
    print(f"[quantization_config] Updated {updated} NL down_proj entries to K=3 mcg (nominal bpw={avg_bpw})", flush=True)
    return avg_bpw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Official BF16 Inkling-2-Mini checkpoint directory")
    ap.add_argument("--base-2p50-pack", required=True, help="Existing V1 2.50 bpw all-mcg EXL3 pack directory")
    ap.add_argument("--hessians", required=True, help="Loop-aware Hessian .npz from 03_capture_hessians.py")
    ap.add_argument("--out-exl3-dir", required=True, help="Output V2 2.67 bpw EXL3 pack directory")
    ap.add_argument("--buf-size-rows", type=int, default=256)
    ap.add_argument("--feedback-rows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from safetensors.numpy import load_file, save_file
    import inkling2_exl3.convert_inkling2 as conv
    from inkling2_exl3.hessians import load_hessians

    conv.CODEBOOK = "mcg"
    out = Path(args.out_exl3_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base_2p50_pack)
    hess, _meta = load_hessians(args.hessians)
    canon, inn, out_dim, hname = conv.PROJS["down_proj"]
    ks = [3] * conv.N_EXPERTS

    for layer in range(24):
        fname = f"exl3-layer-{layer:02d}.safetensors"
        dst = out / fname
        if layer not in NON_LOOPED_LAYERS:
            if dst.exists():
                dst.unlink()
            os.link(base / fname, dst)
            continue
        if dst.exists() and dst.stat().st_size > 290_000_000:
            print(f"[v2-nl-down] L{layer:02d} already quantized ({dst.stat().st_size} B), skipping.", flush=True)
            continue
        t0 = time.time()
        mats = conv.canonical_layer(args.model_dir, layer)
        public_w = conv.stack_public(mats[canon])
        assert public_w.shape == (inn, conv.N_EXPERTS * out_dim), public_w.shape
        prep = conv.prepare_projection(
            hess[layer][hname],
            public_w,
            seed=args.seed,
            g_scale=True,
            g_scale_ks=[3],
            sigma_reg=conv.SIGMA_REG,
        )
        packed_by_k, groups, _ = conv.quantize_projection(
            prep,
            buf_size_rows=args.buf_size_rows,
            feedback_rows=args.feedback_rows,
            compute_proxy=False,
            expert_ks=ks,
        )
        dp_tensors = dict(
            conv.expert_tensors_for_projection(layer, "down_proj", packed_by_k, groups, prep["suh"], prep["svh"])
        )
        layer_t = load_file(str(base / fname))
        layer_t.update(dp_tensors)
        tmp = dst.with_suffix(".tmp.safetensors")
        save_file(layer_t, str(tmp), metadata={"format": "pt"})
        tmp.replace(dst)
        print(
            f"[v2-nl-down] L{layer:02d} down_proj K=3 mcg done in {time.time() - t0:.1f}s "
            f"({dst.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )

    if (base / "quantization_config.json").is_file():
        update_quantization_config_for_nl_k3(base, out)


if __name__ == "__main__":
    main()
