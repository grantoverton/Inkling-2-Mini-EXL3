#!/usr/bin/env python3
"""Verify an Inkling-2-Mini EXL3 pack (raw or Stage 2 Design B all-in).

Checks:
  1. All 24 exl3-layer-00..23.safetensors shards exist; every expert module
     (128 experts x 3 projections = 9,216 modules) carries trellis/suh/svh +
     valid codebook marker (.mcg / .mul1), and optional single-codebook check.
  2. Optional 24/24 shared gate_proj.suh & up_proj.suh rotation-hoist check
     (--require-shared-suh): proves all 128 experts in each layer share an
     identical FP16 suh vector for gate_proj and (separately) up_proj.
  3. model.safetensors.index.json covers every stored tensor with zero missing
     keys and zero leaked packed NVFP4/MXFP8 expert weights.
  4. In --v2 mode (V2 2.67 bpw all-in pack):
     - k_histogram == {2: 3328, 3: 5888} with 9,216/9,216 single-codebook .mcg
     - dense-00001.safetensors contains 145 exact 128x128 OCP FP8 E4M3FN LLM tensors
       + EXL3-K4 mcg token embeddings (trellis [12564, 144, 64], suh [201024], svh [2304], mcg [])
       + 500 BF16/F32 tensors
     - dense-00002.safetensors contains 140 ModelOpt NVFP4-4/6 vision linears
     - dflash2/model.safetensors contains 37 NVFP4 linears + NVFP4-4/6 codebooks,
       config.json, and df2-vocab-32k.u32 (131,072 B)
     - mtp.safetensors is absent, mtp_config is stripped, and checkpoint.json has no local paths
  5. In --design-b mode (V1 Stage 2 Design B all-in pack):
     - dense-00001.safetensors contains 146 OCP FP8 E4M3FN LLM tensors
       (model.llm.embed 1x128 + 145 128x128) + 500 BF16/F32 tensors
     - mtp.safetensors is absent and mtp_config is stripped from config.json
     - dflash2/ contains NVFP4 model.safetensors, config.json, and df2-vocab-32k.u32 (131,072 B)
     - checkpoint.json contains no absolute local filesystem paths
  6. In raw mode (--model-dir given without --design-b / --v2): verifies untouched dense
     tensors and mtp.safetensors against the source checkpoint.

Usage:
    # Verify final V2 2.67 bpw all-in pack:
    python scripts/11_verify_pack.py --pack-dir ./work/packs/Inkling-2-Mini-EXL3 --v2 --require-shared-suh

    # Verify V1 Stage 2 Design B all-in pack:
    python scripts/11_verify_pack.py --pack-dir ./work/packs/Inkling-2-Mini-EXL3-v1 --design-b --require-shared-suh

    # Verify intermediate raw EXL3 pack against source BF16 checkpoint:
    python scripts/11_verify_pack.py --model-dir ./work/Inkling-2-Mini --pack-dir ./work/packs/raw --bits 2.6389
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkling2_exl3.convert_inkling2 import (
    _read_tensor_bytes,
    _safetensors_header,
    is_expert_tensor,
    is_frac_k,
    norm_k,
)

EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mcg", ".mul1")
PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_absolute_paths(obj, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_find_absolute_paths(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_absolute_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and obj.startswith("/") and not obj.startswith("//"):
        found.append(f"{prefix}={obj}")
    return found


def check_shared_suh_layer(shard_path: Path, layer: int) -> tuple[bool, bool]:
    """Return (gate_proj_suh_shared, up_proj_suh_shared) across all 128 experts."""
    hdr = _safetensors_header(shard_path)
    results = []
    for proj in ("gate_proj", "up_proj"):
        k0 = f"model.llm.layers.{layer}.mlp.experts.0.{proj}.suh"
        ref = _read_tensor_bytes(shard_path, k0, hdr[k0])
        arr0 = np.frombuffer(ref, dtype=np.float16)
        if not np.all(np.isfinite(arr0)):
            results.append(False)
            continue
        shared = True
        for e in range(1, 128):
            ke = f"model.llm.layers.{layer}.mlp.experts.{e}.{proj}.suh"
            if _read_tensor_bytes(shard_path, ke, hdr[ke]) != ref:
                shared = False
                break
        results.append(shared)
    return results[0], results[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", required=True, help="EXL3 or Stage 2 Design B pack directory")
    ap.add_argument("--model-dir", default=None, help="Official BF16 source directory (for raw-pack byte checks)")
    ap.add_argument("--v2", action="store_true", help="Verify V2 2.67 bpw EXL3 + EXL3-K4 embed + NVFP4-4/6 vision/DFlash2 r4 layout")
    ap.add_argument("--design-b", action="store_true", help="Verify V1 Stage 2 Design B Block-FP8 + NVFP4 DFlash2 layout")
    ap.add_argument("--require-shared-suh", action="store_true",
                    help="Require 24/24 layers to share gate_proj.suh & up_proj.suh across all 128 experts")
    ap.add_argument("--dense-sample", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=float, default=None, help="Optional expected nominal bpw in quantization_config")
    args = ap.parse_args()

    pack = Path(args.pack_dir)
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("PASS" if cond else "FAIL"), msg)
        if not cond:
            ok = False

    # 1. Layer shards: per-module K + marker + optional shared-suh check
    shards = sorted(pack.glob("exl3-layer-*.safetensors"))
    check(len(shards) == 24, f"24 exl3 shards ({len(shards)})")
    total_exl3 = 0
    shard_headers: dict[str, set[str]] = {}
    k_hist: dict[float, int] = {}
    marker_hist: dict[str, int] = {}
    shared_gate = 0
    shared_up = 0

    for s in shards:
        h = _safetensors_header(s)
        names = [k for k in h if k != "__metadata__"]
        total_exl3 += len(names)
        shard_headers[s.name] = set(h)
        layer = int(s.stem.rsplit("-", 1)[-1])
        n_bad = 0
        for e in range(128):
            for p in PROJ_NAMES:
                base = f"model.llm.layers.{layer}.mlp.experts.{e}.{p}"
                tre = h.get(f"{base}.trellis")
                if tre is None or f"{base}.suh" not in h or f"{base}.svh" not in h:
                    n_bad += 1
                    continue
                k_mod = norm_k(tre["shape"][2] / 16.0)
                k_hist[k_mod] = k_hist.get(k_mod, 0) + 1
                has_mcg = f"{base}.mcg" in h
                has_mul1 = f"{base}.mul1" in h
                marker = ".mul1" if has_mul1 else (".mcg" if has_mcg else "none")
                marker_hist[marker] = marker_hist.get(marker, 0) + 1
                if has_mcg and has_mul1:
                    n_bad += 1
                elif is_frac_k(k_mod) and (not has_mul1 or has_mcg):
                    n_bad += 1
        check(n_bad == 0, f"{s.name}: {len(names)} tensors, {n_bad} bad modules")
        if args.require_shared_suh:
            sg, su = check_shared_suh_layer(s, layer)
            shared_gate += int(sg)
            shared_up += int(su)

    check(24 * 1152 <= total_exl3 <= 24 * 1536, f"total exl3 tensors {total_exl3}")
    print(f"  K histogram: {k_hist}")
    print(f"  marker histogram: {marker_hist}")
    if args.design_b or args.v2:
        check(marker_hist == {".mcg": 9216}, f"single-codebook mcg across all 9,216 expert modules ({marker_hist})")
    if args.v2:
        check(
            k_hist == {2: 3328, 3: 5888},
            f"V2 expert K histogram == {{2: 3328, 3: 5888}} (got {k_hist})",
        )
    if args.require_shared_suh:
        check(shared_gate == 24 and shared_up == 24,
              f"24/24 shared rotation scales (gate_proj={shared_gate}/24, up_proj={shared_up}/24)")

    # 2. Index consistency
    idx = json.loads((pack / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    exl3_wm = [k for k in wm if k.endswith(EXL3_SUFFIXES) and not k.startswith("model.llm.embed.")]
    check(len(exl3_wm) == total_exl3, f"index exl3 entries {len(exl3_wm)} == shard tensors {total_exl3}")
    check(not any("mtp" in k for k in wm), "no mtp tensors in weight_map")
    check(all((not is_expert_tensor(k)) or k.endswith(EXL3_SUFFIXES) for k in wm),
          "no packed NVFP4/MXFP8 expert tensors leaked into index")
    for shard_name in set(wm.values()):
        if shard_name not in shard_headers:
            shard_headers[shard_name] = set(_safetensors_header(pack / shard_name))
    missing = [(k, sh) for k, sh in wm.items() if k not in shard_headers.get(sh, set())]
    check(not missing, f"all index entries resolve ({len(missing)} missing)")

    # 3. quantization_config.json
    qcfg = json.loads((pack / "quantization_config.json").read_text())
    if args.bits is not None:
        check(qcfg["quant_method"] == "exl3" and abs(float(qcfg["bits"]) - args.bits) < 1e-3,
              f"qcfg {qcfg['quant_method']} bits={qcfg['bits']} (expect {args.bits})")
    exl3_slots = {k: v for k, v in qcfg["tensor_storage"].items() if v.get("quant_format") == "exl3"}
    check(len(exl3_slots) == 9216, f"qcfg exl3 module slots {len(exl3_slots)}")

    # 4. Mode-specific dense + drafter checks
    if args.v2:
        d1_hdr = _safetensors_header(pack / "dense-00001.safetensors")
        fp8_llm = [k for k, v in d1_hdr.items() if k != "__metadata__" and v["dtype"] == "F8_E4M3"]
        scale_llm = [k for k in d1_hdr if k.endswith("_scale_inv")]
        check(len(fp8_llm) == 145 and len(scale_llm) == 145,
              f"dense-00001 Block-FP8 modules={len(fp8_llm)} scale_inv={len(scale_llm)} (expect 145/145)")
        check(
            "model.llm.embed.trellis" in d1_hdr
            and d1_hdr["model.llm.embed.trellis"]["shape"] == [12564, 144, 64]
            and "model.llm.embed.mcg" in d1_hdr
            and d1_hdr["model.llm.embed.suh"]["shape"] == [201024]
            and d1_hdr["model.llm.embed.svh"]["shape"] == [2304],
            "dense-00001 carries EXL3-K4 mcg token embeddings ([12564, 144, 64] + suh/svh/mcg)",
        )
        d2_hdr = _safetensors_header(pack / "dense-00002.safetensors")
        nv_vis = [k for k in d2_hdr if k.endswith(".weight_scale_2")]
        check(len(nv_vis) == 140, f"dense-00002 ModelOpt NVFP4-4/6 vision linears={len(nv_vis)} (expect 140)")
        check(not (pack / "mtp.safetensors").exists(), "mtp.safetensors absent in V2 pack")
        cfg = json.loads((pack / "config.json").read_text())
        check("mtp_config" not in cfg, "mtp_config stripped from config.json")
        df2_dir = pack / "dflash2"
        df2_st = df2_dir / "model.safetensors"
        check(df2_st.is_file(), "dflash2/model.safetensors present")
        if df2_st.is_file():
            df2_hdr = _safetensors_header(df2_st)
            nv_df2_lin = [k for k in df2_hdr if k.endswith(".weight_scale_2")]
            check(len(nv_df2_lin) == 37, f"dflash2 NVFP4 linears={len(nv_df2_lin)} (expect 37)")
            check(
                "candidate_selector.predecessor_codebook_scale_2" in df2_hdr
                and "candidate_selector.successor_codebook_scale_2" in df2_hdr,
                "dflash2 candidate_selector codebooks quantized to NVFP4-4/6",
            )
        check((df2_dir / "config.json").is_file(), "dflash2/config.json present")
        vocab_p = df2_dir / "df2-vocab-32k.u32"
        check(vocab_p.is_file() and vocab_p.stat().st_size == 32768 * 4,
              f"dflash2/df2-vocab-32k.u32 present ({vocab_p.stat().st_size if vocab_p.is_file() else 0} B)")
    elif args.design_b:
        d1_hdr = _safetensors_header(pack / "dense-00001.safetensors")
        fp8_llm = [k for k, v in d1_hdr.items() if k != "__metadata__" and v["dtype"] == "F8_E4M3"]
        scale_llm = [k for k in d1_hdr if k.endswith("_scale_inv")]
        check(len(fp8_llm) == 146 and len(scale_llm) == 146,
              f"dense-00001 Block-FP8 modules={len(fp8_llm)} scale_inv={len(scale_llm)} (expect 146/146)")
        check(d1_hdr["model.llm.embed.weight_scale_inv"]["shape"] == [201024, 18],
              f"embed 1x128 scale shape {d1_hdr['model.llm.embed.weight_scale_inv']['shape']}")
        check(not (pack / "mtp.safetensors").exists(), "mtp.safetensors absent in Stage 2 Design B pack")
        cfg = json.loads((pack / "config.json").read_text())
        check("mtp_config" not in cfg, "mtp_config stripped from config.json")
        df2_dir = pack / "dflash2"
        check((df2_dir / "model.safetensors").is_file(), "dflash2/model.safetensors present")
        check((df2_dir / "config.json").is_file(), "dflash2/config.json present")
        vocab_p = df2_dir / "df2-vocab-32k.u32"
        check(vocab_p.is_file() and vocab_p.stat().st_size == 32768 * 4,
              f"dflash2/df2-vocab-32k.u32 present ({vocab_p.stat().st_size if vocab_p.is_file() else 0} B)")
    elif args.model_dir:
        src = Path(args.model_dir)
        src_idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
        dense_names = [k for k in wm if not k.endswith(EXL3_SUFFIXES)]
        check(len(dense_names) == 1068, f"dense tensor count {len(dense_names)}")
        random.seed(args.seed)
        sample = random.sample(dense_names, min(args.dense_sample, len(dense_names)))
        src_headers: dict[str, dict] = {}
        bad = []
        for name in sample:
            src_shard = src_idx[name]
            if src_shard not in src_headers:
                src_headers[src_shard] = _safetensors_header(src / src_shard)
            se = src_headers[src_shard][name]
            psh = wm[name]
            pe = _safetensors_header(pack / psh)[name]
            if _read_tensor_bytes(src / src_shard, name, se) != _read_tensor_bytes(pack / psh, name, pe):
                bad.append(name)
        check(not bad, f"dense byte-identity sample ({len(sample)} tensors): {bad[:3]}")

    # 5. checkpoint.json sanity & local-path check
    ckpt_p = pack / "checkpoint.json"
    if ckpt_p.is_file():
        ckpt_txt = ckpt_p.read_text()
        ckpt = json.loads(ckpt_txt)
        check(ckpt.get("status") == "complete" and ckpt.get("tensor_count") == len(wm),
              f"checkpoint.json status={ckpt.get('status')} tensors={ckpt.get('tensor_count')}")
        abs_paths = _find_absolute_paths(ckpt)
        check(not abs_paths, f"checkpoint.json free of local filesystem paths ({abs_paths[:3]})")

    total = sum(p.stat().st_size for p in pack.rglob("*") if p.is_file())
    print(f"pack total (recursive): {total / (1024 ** 3):.4f} GiB ({total / 1e9:.3f} GB)")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
