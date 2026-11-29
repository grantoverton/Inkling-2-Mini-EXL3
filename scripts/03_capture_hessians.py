#!/usr/bin/env python3
"""Capture loop-visit-aware activation Hessians for Inkling-2-Mini.

Layers 6-17 run 3 passes per token in Inkling-2-Mini's looped architecture;
this script accumulates X^T X across all 48 visits so looped core layers
receive curvature weighting proportional to their runtime usage.

Usage:
    python scripts/03_capture_hessians.py \
        --model-dir ./work/Inkling-2-Mini \
        --data ./work/data/calib \
        --out ./work/hessians/inkling2-layerwise.npz \
        [--max-rows N] [--checkpoint-every 25] [--no-resume]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkling2_exl3 import hessians


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Official BF16 Inkling-2-Mini checkpoint directory")
    ap.add_argument("--data", required=True, help="Calibration split directory (built by 01_build_data.py)")
    ap.add_argument("--out", required=True, help="Output .npz path for layerwise Hessians")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    hessians.run_capture(
        args.model_dir,
        args.data,
        args.out,
        max_rows=args.max_rows,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
