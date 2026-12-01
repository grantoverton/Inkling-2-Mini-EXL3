#!/usr/bin/env python3
"""Recompute bootstrap CIs and paired per-row deltas from KL receipts.

Reads kl_eval receipts (``protocol`` / ``stats`` / ``per_row``), recomputes
percentile-bootstrap 95% CIs over eval rows for overall and per-domain mean
KL and top-1 agreement straight from the stored ``per_row`` fields, and
reports paired per-row deltas between candidates measured on the same rows.

Note on PPL: receipts store only per-row ``mean_kl`` / ``top1_agreement_pct``
 -  no per-position NLL - so PPL CIs cannot be recomputed here.  Receipts
written after ``kl.aggregate`` gained ``ci95`` carry PPL intervals inside
``stats.<group>.ci95``; those are surfaced when present.

Usage:
    python3 scripts/kl_ci.py RECEIPT.json [RECEIPT.json ...] \
        [--reference RECEIPT.json] [--out report.md] [--n-boot 10000] [--seed 0]

``--reference`` restricts the paired-delta table to <each receipt> - <ref>;
omit it for the full pairwise matrix.  Pairing requires identical row sets:
same row count, same domain sequence, same data_manifest_sha256.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from inkling2_exl3 import kl


def load_receipt(path):
    d = json.loads(Path(path).read_text())
    d["_path"] = str(path)
    return d


def candidate_label(d):
    p = d.get("protocol", {})
    c = p.get("candidate", {})
    kind = c.get("kind", "?")
    if "path" in c:
        base = f"{kind}:{Path(c['path']).name}"
    else:
        extra = {k: v for k, v in c.items() if k != "kind"}
        base = kind + (":" + ",".join(f"{k}={v}" for k, v in extra.items())
                       if extra else "")
    # dtype + reference_mode disambiguate e.g. the bf16 vs fp16 controls
    return (f"{base} [{p.get('candidate_expert_dtype', '?')}/"
            f"{p.get('reference_mode', '?')}]")


def row_arrays(d):
    """per_row -> (kl[], top1_pct[], domains[]); raises on malformed input."""
    rows = d["per_row"]
    kl_v = np.array([r["mean_kl"] for r in rows], dtype=np.float64)
    t1_v = np.array([r["top1_agreement_pct"] for r in rows], dtype=np.float64)
    doms = [r["domain"] for r in rows]
    return kl_v, t1_v, doms


def check_alignment(receipts):
    """Verify all receipts scored the same rows; return list of warnings."""
    warns = []
    base = receipts[0]
    bk, _bt, bd = row_arrays(base)
    bsha = base["protocol"].get("data_manifest_sha256")
    for d in receipts[1:]:
        k, t, dm = row_arrays(d)
        sha = d["protocol"].get("data_manifest_sha256")
        name = candidate_label(d)
        if len(k) != len(bk):
            warns.append(f"{name}: row count {len(k)} != {len(bk)} - excluded from pairing")
        elif list(dm) != list(bd):
            warns.append(f"{name}: domain sequence differs - excluded from pairing")
        elif sha != bsha:
            warns.append(f"{name}: data_manifest_sha256 {sha} != {bsha} - excluded from pairing")
    return warns


def fmt_pt_ci(point, ci, nd=4):
    return f"{point:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def fmt_delta(res, nd=5):
    return f"{res['mean_delta']:+.{nd}f} [{res['ci95'][0]:+.{nd}f}, {res['ci95'][1]:+.{nd}f}]"


def sig(ci):
    return "yes" if ci[0] * ci[1] > 0 else "no"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipts", nargs="+", help="kl_eval receipt JSON paths")
    ap.add_argument("--reference", default=None,
                    help="receipt path; pair every other receipt against it")
    ap.add_argument("--out", default=None, help="markdown output path (default: stdout)")
    ap.add_argument("--n-boot", type=int, default=kl.BOOT_N)
    ap.add_argument("--seed", type=int, default=kl.BOOT_SEED)
    args = ap.parse_args()

    receipts = [load_receipt(p) for p in args.receipts]
    labels = [candidate_label(d) for d in receipts]
    warns = check_alignment(receipts)

    # group index sets for domain CIs
    data = []
    for d in receipts:
        kl_v, t1_v, doms = row_arrays(d)
        data.append({"kl": kl_v, "t1": t1_v, "doms": doms,
                     "stats": d.get("stats", {})})

    lines = []
    add = lines.append
    add("# KL receipts - bootstrap CIs and paired per-row deltas")
    add("")
    add(f"Bootstrap: percentile over eval rows, {args.n_boot} resamples, "
        f"seed {args.seed}, alpha {kl.BOOT_ALPHA}. "
        f"{len(receipts)} receipts, {len(data[0]['kl'])} rows each "
        f"({data[0]['stats'].get('overall', {}).get('tokens', '?')} tokens overall; "
        "all rows equal length, so row-mean == token-weighted mean).")
    add("")
    add("PPL intervals are only available for receipts whose `stats` carry "
        "`ci95` (written after kl.aggregate gained bootstrap CIs); older "
        "receipts show the point estimate only - per_row stores no NLL.")
    add("")
    for w in warns:
        add(f"> ⚠ {w}")
    if warns:
        add("")

    # ---- per-receipt overall table ----
    add("## Overall statistics (recomputed from per_row)")
    add("")
    add("| receipt | candidate | mean KL [95% CI] | top-1% [95% CI] | ppl_r → ppl_c |")
    add("|---|---|---|---|---|")
    max_diff = 0.0
    for d, lab, x in zip(receipts, labels, data):
        ov = x["stats"].get("overall", {})
        kl_pt, kl_ci = kl.bootstrap_mean_ci(x["kl"], n_boot=args.n_boot,
                                            seed=args.seed)
        t1_pt, t1_ci = kl.bootstrap_mean_ci(x["t1"], n_boot=args.n_boot,
                                            seed=args.seed)
        if "mean_kl_nats" in ov:
            max_diff = max(max_diff, abs(kl_pt - ov["mean_kl_nats"]))
        ppl = f"{ov.get('ppl_r', float('nan')):.3f} → {ov.get('ppl_c', float('nan')):.3f}"
        if "ci95" in ov and "ppl_c" in ov["ci95"]:
            ppl += f" [{ov['ci95']['ppl_c'][0]:.3f}, {ov['ci95']['ppl_c'][1]:.3f}]"
        add(f"| `{Path(d['_path']).name}` | {lab} | {fmt_pt_ci(kl_pt, kl_ci)} | "
            f"{fmt_pt_ci(t1_pt, t1_ci, 2)} | {ppl} |")
    add("")
    add(f"Cross-check: max |recomputed − stored| overall mean KL = {max_diff:.2e}.")
    add("")

    # ---- per-domain KL table ----
    domains = sorted({g for x in data for g in set(x["doms"])})
    add("## Per-domain mean KL [95% CI]")
    add("")
    add("| domain | n | " + " | ".join(labels) + " |")
    add("|---|---|" + "---|" * len(labels))
    for dom in domains:
        cells = []
        n = sum(1 for g in data[0]["doms"] if g == dom)
        for x in data:
            sel = [i for i, g in enumerate(x["doms"]) if g == dom]
            pt, ci = kl.bootstrap_mean_ci(x["kl"][sel], n_boot=args.n_boot,
                                          seed=args.seed)
            cells.append(fmt_pt_ci(pt, ci))
        add(f"| {dom} | {n} | " + " | ".join(cells) + " |")
    add("")

    # ---- paired deltas ----
    pairable = [i for i, x in enumerate(data)
                if len(x["kl"]) == len(data[0]["kl"])
                and x["doms"] == data[0]["doms"]]
    # additionally require same manifest sha
    bsha = receipts[0]["protocol"].get("data_manifest_sha256")
    pairable = [i for i in pairable
                if receipts[i]["protocol"].get("data_manifest_sha256") == bsha]

    ref_idx = None
    if args.reference is not None:
        ref_path = str(Path(args.reference).resolve())
        for i, d in enumerate(receipts):
            if str(Path(d["_path"]).resolve()) == ref_path:
                ref_idx = i
                break
        if ref_idx is None:
            sys.exit(f"--reference {args.reference} is not among the receipts")
        pairs = [(ref_idx, i) for i in pairable if i != ref_idx]
        title = f"paired deltas vs reference `{labels[ref_idx]}` " \
                f"(positive ΔKL = worse than reference)"
    else:
        pairs = [(i, j) for i, j in combinations(pairable, 2)]
        title = "all pairwise per-row deltas (A − B; positive ΔKL = A worse)"

    add(f"## {title}")
    add("")
    add("| pair | ΔKL mean [95% CI] | KL sig | Δtop-1% mean [95% CI] | top1 sig |")
    add("|---|---|---|---|---|")
    for i, j in pairs:
        dk = kl.paired_delta_ci(data[i]["kl"], data[j]["kl"],
                                n_boot=args.n_boot, seed=args.seed)
        dt = kl.paired_delta_ci(data[i]["t1"], data[j]["t1"],
                                n_boot=args.n_boot, seed=args.seed)
        pair = f"{labels[i]} − {labels[j]}"
        add(f"| {pair} | {fmt_delta(dk)} | {sig(dk['ci95'])} | "
            f"{fmt_delta(dt, 3)} | {sig(dt['ci95'])} |")
    add("")
    add("_sig = 95% CI excludes 0._")
    add("")

    text = "\n".join(lines)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
