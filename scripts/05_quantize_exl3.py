#!/usr/bin/env python3
"""End-to-end EXL3 MoE expert quantization wrapper for Inkling-2-Mini.

Runs the three convert_inkling2 stages in order:
  1. quantize-all: quantize all 24 layers (9,216 expert matrices) using --k-map and --codebook
  2. copy-dense:   copy non-expert dense weights into dense-00001/dense-00002 shards
  3. finalize:     write model.safetensors.index.json, quantization_config.json, config.json, checkpoint.json

Usage:
    python scripts/05_quantize_exl3.py \
        --model-dir ./work/Inkling-2-Mini \
        --hessians ./work/hessians/inkling2-layerwise.npz \
        --k-map configs/alloc-mcg-2.50bpw-perproj.json \
        --codebook mcg \
        --pack-dir ./work/packs/inkling2-exl3-mcg-2p50bpw-raw
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTER = REPO_ROOT / "inkling2_exl3" / "convert_inkling2.py"


def run_step(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Official BF16 Inkling-2-Mini checkpoint directory")
    ap.add_argument("--hessians", required=True, help="Layerwise Hessian .npz from 03_capture_hessians.py")
    ap.add_argument("--pack-dir", required=True, help="Output raw EXL3 pack directory")
    ap.add_argument("--k-map", default=str(REPO_ROOT / "configs" / "alloc-mcg-2.50bpw-perproj.json"),
                    help="Per-(layer, projection) bit allocation JSON")
    ap.add_argument("--codebook", choices=("mcg", "mul1"), default="mcg")
    ap.add_argument("--receipt-dir", default=None, help="Optional directory for per-layer conversion receipts")
    ap.add_argument("--skip-copy-dense", action="store_true", help="Skip copy-dense/finalize if baking immediately")
    args = ap.parse_args()

    q_cmd = [
        sys.executable, str(CONVERTER), "quantize-all",
        "--model-dir", args.model_dir,
        "--pack-dir", args.pack_dir,
        "--hessians", args.hessians,
        "--codebook", args.codebook,
        "--k-map", args.k_map,
    ]
    if args.receipt_dir:
        q_cmd += ["--receipt-dir", args.receipt_dir]
    run_step(q_cmd)

    if not args.skip_copy_dense:
        run_step([
            sys.executable, str(CONVERTER), "copy-dense",
            "--model-dir", args.model_dir,
            "--pack-dir", args.pack_dir,
        ])
        run_step([
            sys.executable, str(CONVERTER), "finalize",
            "--model-dir", args.model_dir,
            "--pack-dir", args.pack_dir,
        ])


if __name__ == "__main__":
    main()
