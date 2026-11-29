#!/usr/bin/env python3
"""Generate single-codebook per-(layer, projection) EXL3 bit allocations for Inkling-2-Mini.

CPU/numpy only. Uses an RMSNorm-invariant, loop-visit-aware damage model:

    W(L, p) = visits(L) * rel_rms_k4(p)^2 * (sse_k4_per_visit(L, p) / med_sse(p))^0.05

where:
  - visits(L) = 3 for looped core layers L06..L17, 1 for outer layers L00..L05 and L18..L23
  - rel_rms_k4(p) = symmetric K=4 proxy relative RMS (gate/up: 0.0437, down_proj: 0.0663 -> 2.30x squared weight)
  - tie-break exponent 0.05 orders layers within identical (visits, proj) tiers using
    measured K=4 Hessian damage without over-starving outer layers
  - R(K, codebook) = (rms_probe(K, codebook) / rms_probe(4.0, mcg))^2

Passing --codebook mcg produces a 100% single-codebook integer-K schedule (K in {2, 3, 4})
with uniform K inside every (layer, projection) unit so TensorFold's register-resident
codebook decode and fast integer-K kernels activate across all 72 expert units.

Usage:
    python scripts/04_sensitivity_alloc.py \
        --target-bpw 2.50 \
        --codebook mcg \
        --out ./work/alloc-mcg-2.50bpw-perproj.json \
        [--sensitivity-map ./work/sensitivity-map.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

PROJS = ["gate_proj", "up_proj", "down_proj"]
N_LAYERS = 24
N_EXPERTS = 128
N_UNITS = N_LAYERS * len(PROJS)  # 72
WEIGHTS_PER_EXPERT = 2304 * 1152  # 2,654,208
OVERHEAD_BYTES_PER_EXPERT = 6912 + 4  # suh (F16) + svh (F16) + 4B codebook marker
OVERHEAD_BPW = (OVERHEAD_BYTES_PER_EXPERT * 8) / WEIGHTS_PER_EXPERT  # 0.02084539...

# Exact per-unit trellis bytes per 1.0 K: 128 experts * (144*72 tiles) * 16 * 2B = 42,467,328 B
TRELLIS_BYTES_PER_UNIT_K = N_EXPERTS * (2304 // 16) * (1152 // 16) * 16 * 2
EXL3_OVERHEAD_DATA_BYTES = N_UNITS * N_EXPERTS * OVERHEAD_BYTES_PER_EXPERT  # 63,737,856 B
SHARD_HDR_BYTES = {"mcg": 4_203_320, "mul1": 4_212_536}

# Measured relative RMS per codebook/bit-width from direct EXL3 trellis encode probes
RMS_MUL1 = {
    1.5: 0.273897676,
    2.0: 0.189118186,
    2.5: 0.133466161,
    3.0: 0.095095178,
    3.5: 0.068449993,
    4.0: 0.050237890,
    5.0: 0.029090919,
}
RMS_MCG = {
    2.0: 0.175804755,
    3.0: 0.086211940,
    4.0: 0.043572285,
}
MCG4 = RMS_MCG[4.0]
R_MUL1 = {k: (v / MCG4) ** 2 for k, v in RMS_MUL1.items()}
R_MCG = {k: (v / MCG4) ** 2 for k, v in RMS_MCG.items()}

REL_RMS_SYM = {"gate_proj": 0.0437, "up_proj": 0.0437, "down_proj": 0.0663}
ALPHA_TIEBREAK = 0.05


def k_display(k: float) -> int | float:
    return int(k) if float(k).is_integer() else float(k)


def default_units() -> list[dict]:
    """Fallback analytic unit descriptors when no empirical --sensitivity-map JSON is provided."""
    units = []
    for layer in range(N_LAYERS):
        visits = 3 if 6 <= layer <= 17 else 1
        for proj in PROJS:
            # Slight deterministic depth preference inside core layers (deeper loop layers slightly higher)
            depth_tie = 1.0 + 0.02 * layer
            units.append({
                "layer": layer,
                "proj": proj,
                "visits": visits,
                "sse_k4_per_visit": depth_tie,
                "s_k4_damage": float(visits) * depth_tie,
            })
    return units


def greedy_uniform(
    weights: list[float],
    kset: list[float],
    target_bpw: float,
    r_table: dict[float, float],
) -> list[float]:
    n = len(weights)
    budget = n * (target_bpw - OVERHEAD_BPW)
    idx = [0] * n
    spent = n * kset[0]
    while True:
        best = None
        for i in range(n):
            j = idx[i]
            if j + 1 >= len(kset):
                continue
            c = kset[j + 1] - kset[j]
            if spent + c <= budget + 1e-9:
                gain = weights[i] * (r_table[kset[j]] - r_table[kset[j + 1]]) / c
                if best is None or gain > best[0]:
                    best = (gain, c, i, j + 1)
        if best is None:
            break
        _, c, i, j2 = best
        idx[i] = j2
        spent += c
    return [kset[j] for j in idx]


def build_allocation(
    units: list[dict],
    *,
    codebook: str,
    target_bpw: float,
) -> dict:
    if codebook == "mcg":
        kset = [2.0, 3.0, 4.0]
        r_table = R_MCG
    elif codebook == "mul1":
        kset = [2.0, 2.5, 3.0, 3.5, 4.0]
        r_table = R_MUL1
    else:
        raise ValueError(f"unsupported codebook: {codebook}")

    med_sse = {p: float(np.median([u["sse_k4_per_visit"] for u in units if u["proj"] == p])) for p in PROJS}
    w_list = [
        float(u["visits"])
        * (REL_RMS_SYM[u["proj"]] ** 2)
        * ((float(u["sse_k4_per_visit"]) / med_sse[u["proj"]]) ** ALPHA_TIEBREAK)
        for u in units
    ]

    ks = greedy_uniform(w_list, kset, target_bpw, r_table)
    realized_mean_k = sum(ks) / N_UNITS
    realized_bpw = realized_mean_k + OVERHEAD_BPW
    exl3_data_bytes = int(round(TRELLIS_BYTES_PER_UNIT_K * sum(ks))) + EXL3_OVERHEAD_DATA_BYTES
    exl3_shards_bytes = exl3_data_bytes + SHARD_HDR_BYTES[codebook]
    d_rmsnorm = sum(w * r_table[k] for w, k in zip(w_list, ks))

    unit_hist: dict[str, int] = {}
    expert_hist: dict[str, int] = {}
    by_proj_k: dict[str, list[float]] = {p: [] for p in PROJS}
    units_ent: dict[str, dict] = {}
    odd_halves_units = 0

    for u, w, k in zip(units, w_list, ks):
        kk = k_display(k)
        if not float(k).is_integer():
            odd_halves_units += 1
        unit_hist[str(kk)] = unit_hist.get(str(kk), 0) + 1
        expert_hist[str(kk)] = expert_hist.get(str(kk), 0) + N_EXPERTS
        by_proj_k[u["proj"]].append(k)
        units_ent[f"{u['layer']:02d}:{u['proj']}"] = {
            "uniform_k": kk,
            "halves": int(round(2 * k)),
            "codebook": codebook,
            "k_counts": {str(kk): N_EXPERTS},
            "expert_k": [kk] * N_EXPERTS,
            "visits": int(u["visits"]),
            "rmsnorm_weight": round(w, 6),
            "modeled_damage_rmsnorm": round(w * r_table[k], 5),
        }

    return {
        "format": "inkling2-exl3-singlecb-allocation-v1",
        "generator": "scripts/04_sensitivity_alloc.py",
        "target_bpw": target_bpw,
        "realized_mean_k": round(realized_mean_k, 6),
        "estimated_bpw": round(realized_bpw, 6),
        "codebook": codebook,
        "single_codebook_const_cb_compatible": True,
        "tf_ink_units_codebook_id": 2 if codebook == "mul1" else 1,
        "uniform_k_per_unit_per_halves_compatible": True,
        "odd_halves_units_count": odd_halves_units,
        "fast_decode_k_units_count": N_UNITS - odd_halves_units,
        "k_set": kset,
        "codebook_rule": (
            f"100% single-codebook ({codebook}) across all 9,216 expert modules; "
            f"pass --codebook {codebook} to scripts/05_quantize_exl3.py"
        ),
        "damage_model": {
            "name": "RMSNorm-invariant visits * rel_rms_k4(proj)^2 (tie-break alpha=0.05)",
            "modeled_damage_rmsnorm": round(d_rmsnorm, 5),
            "r_table": {str(k_display(k)): round(r_table[k], 4) for k in kset},
        },
        "size_bytes": {
            "exl3_data_bytes": exl3_data_bytes,
            "exl3_shards_est_bytes": exl3_shards_bytes,
            "exl3_shards_gb": round(exl3_shards_bytes / 1e9, 4),
        },
        "mean_k_by_proj": {p: round(float(np.mean(v)), 4) for p, v in by_proj_k.items()},
        "unit_k_histogram": unit_hist,
        "expert_k_histogram": expert_hist,
        "units": units_ent,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensitivity-map", default=None, help="Optional sensitivity-map JSON with sensitivity_units[]")
    ap.add_argument("--target-bpw", type=float, default=2.50, help="Target average bits per weight (default: 2.50)")
    ap.add_argument("--codebook", choices=("mcg", "mul1"), default="mcg", help="Single EXL3 codebook (default: mcg)")
    ap.add_argument("--out", required=True, help="Output allocation JSON path")
    args = ap.parse_args()

    if args.sensitivity_map:
        sm = json.loads(Path(args.sensitivity_map).read_text())
        units = sm["sensitivity_units"]
    else:
        units = default_units()

    doc = build_allocation(units, codebook=args.codebook, target_bpw=args.target_bpw)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(
        f"WROTE {out}: cb={doc['codebook']} bpw={doc['estimated_bpw']:.4f} "
        f"exl3={doc['size_bytes']['exl3_shards_gb']:.3f}GB "
        f"hist={doc['unit_k_histogram']} odd_halves={doc['odd_halves_units_count']}/72"
    )


if __name__ == "__main__":
    main()
