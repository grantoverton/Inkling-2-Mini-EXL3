#!/usr/bin/env python3
"""Float64 Teacher-Forced KL Evaluation for Inkling-2-Mini packs.

Implements the exact full-vocabulary float64 Top-and-KLD contract
(adapted from vcruz305/Top-and-KLD score_logits.py, commit 739166b):
  - Raw logits upcast to float64 before log-softmax across all 200,058 unpadded vocab tokens
  - Same-row KL(teacher || student), TV distance, top-1 agreement, and top-5 agreement
    ("reference argmax in candidate top-5") across all L positions
  - Next-token-shifted NLL, perplexity, top-1 accuracy, and exact two-sided McNemar test
    across rows 0..L-2 against ids[1:]

Supports four candidate pack loaders on Apple Silicon (MLX):
  - design-b: EXL3 experts + baked 128x128 Block-FP8 dense/unembed + V2 EXL3-K4 mcg /
              NVFP4-4/6 or V1 1x128 FP8 token embeddings (auto-detected)
  - exl3:     EXL3 experts with BF16 dense weights
  - sage:     SAGE REXL3 pack (via inkling2_exl3.sage_pack)
  - mlx:      Standard MLX quantized checkpoint (e.g., 8-bit MLX reference)

Supports both:
  1. Standard 6-domain 48 x 2,048 evaluation (98,304 tokens)
  2. Extended 8-domain evaluation combining 6-domain + medium/long agentic JSONL rows
     (up to 229,376 tokens with optional on-disk uint16 BF16 teacher-logit caching)

Usage:
    python scripts/09_eval_float64_kl.py \
        --reference ./work/Inkling-2-Mini \
        --candidate ./work/packs/Inkling-2-Mini-EXL3 \
        --candidate-kind design-b \
        --data ./work/data/eval \
        --student-id Inkling-2-Mini-EXL3 \
        --out ./work/results/eval-std6-float64.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCORE_SCHEMA = "top_and_kld.score_shifted_f64.v1"
UPSTREAM_COMMIT = "739166b61cedbdfd67b2ccf0c59504748f27293d"
_KL_NEG_TOL = -1e-12
BLOCK = 128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header, 8 + header_len


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    s = np.log(np.exp(x - m).sum(axis=axis, keepdims=True)) + m
    if not keepdims:
        s = np.squeeze(s, axis=axis)
    return s


def score_chunk(
    t: np.ndarray,
    s: np.ndarray,
    ids_next: np.ndarray,
    v_scored: int,
    last_row: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    t = np.asarray(t, dtype=np.float64)[:, :v_scored]
    s = np.asarray(s, dtype=np.float64)[:, :v_scored]
    if not (np.isfinite(t).all() and np.isfinite(s).all()):
        raise ValueError("non-finite logits in scored columns")
    lp = t - logsumexp(t, axis=-1, keepdims=True)
    ls = s - logsumexp(s, axis=-1, keepdims=True)
    p, q = np.exp(lp), np.exp(ls)
    kl_vec = (p * (lp - ls)).sum(-1)
    if np.any(kl_vec < _KL_NEG_TOL):
        raise ValueError(f"negative KL below tolerance: min={float(kl_vec.min()):.3e}")
    kl_vec = np.clip(kl_vec, 0.0, None)
    tv = 0.5 * np.abs(p - q).sum(-1)
    t_arg = t.argmax(-1)
    s_arg = s.argmax(-1)
    top1 = (t_arg == s_arg).astype(np.float64)
    k = min(5, v_scored)
    s_topk = np.argpartition(-s, kth=k - 1, axis=-1)[:, :k]
    top5 = (s_topk == t_arg[:, None]).any(-1).astype(np.float64)
    same = {"kl": kl_vec, "tv": tv, "top1": top1, "top5": top5}

    n = t.shape[0]
    n_shift = n if not last_row else n - 1
    shifted: dict[str, np.ndarray] = {}
    if n_shift > 0:
        nxt = np.asarray(ids_next[:n_shift], dtype=np.int64)
        if np.any((nxt < 0) | (nxt >= v_scored)):
            raise ValueError("target token ID outside [0, vocab_scored)")
        rows = np.arange(n_shift)
        shifted = {
            "nll_teacher": -lp[rows, nxt],
            "nll_student": -ls[rows, nxt],
            "teacher_correct": (t_arg[:n_shift] == nxt).astype(np.float64),
            "student_correct": (s_arg[:n_shift] == nxt).astype(np.float64),
        }
    return same, shifted


def mcnemar_exact(teacher_correct: np.ndarray, student_correct: np.ndarray) -> dict[str, Any]:
    t = teacher_correct.astype(bool)
    s = student_correct.astype(bool)
    teacher_only = int((t & ~s).sum())
    student_only = int((~t & s).sum())
    discordant = teacher_only + student_only
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(teacher_only, student_only)
        log_terms = []
        log_nchoose = 0.0
        for i in range(k + 1):
            if i:
                log_nchoose += math.log(discordant - i + 1) - math.log(i)
            log_terms.append(log_nchoose - discordant * math.log(2.0))
        peak = max(log_terms)
        p_value = min(1.0, 2.0 * math.exp(peak) * sum(math.exp(v - peak) for v in log_terms))
    return {
        "discordant": discordant,
        "teacher_only": teacher_only,
        "student_only": student_only,
        "p_value_exact_two_sided": p_value,
    }


def finalize(same: dict[str, list[np.ndarray]], shifted: dict[str, list[np.ndarray]]) -> dict[str, Any] | None:
    if not same.get("kl"):
        return None
    s = {k: np.concatenate(v) for k, v in same.items()}
    sh = {k: np.concatenate(v) for k, v in shifted.items() if v}
    kl_sorted = np.sort(s["kl"])
    out: dict[str, Any] = {
        "tokens": int(kl_sorted.size),
        "kl_mean": float(kl_sorted.mean()),
        "kl_p50": float(np.quantile(kl_sorted, 0.50, method="linear")),
        "kl_p95": float(np.quantile(kl_sorted, 0.95, method="linear")),
        "kl_p99": float(np.quantile(kl_sorted, 0.99, method="linear")),
        "tv_mean": float(s["tv"].mean()),
        "top1_agreement": float(s["top1"].mean()),
        "top5_agreement": float(s["top5"].mean()),
    }
    nll_tokens = int(sh["nll_teacher"].size) if "nll_teacher" in sh else 0
    out["nll_tokens"] = nll_tokens
    if nll_tokens:
        nll_t = float(sh["nll_teacher"].mean())
        nll_s = float(sh["nll_student"].mean())
        out.update({
            "teacher_nll": nll_t,
            "student_nll": nll_s,
            "nll_delta": nll_s - nll_t,
            "teacher_ppl": math.exp(nll_t),
            "student_ppl": math.exp(nll_s),
            "teacher_top1_accuracy": float(sh["teacher_correct"].mean()),
            "student_top1_accuracy": float(sh["student_correct"].mean()),
            "mcnemar": mcnemar_exact(sh["teacher_correct"], sh["student_correct"]),
        })
    return out


def accumulate_pair(
    lt: np.ndarray,
    ls: np.ndarray,
    ids: np.ndarray,
    v_scored: int,
    same: dict[str, list[np.ndarray]],
    shifted: dict[str, list[np.ndarray]],
    chunk: int = 128,
) -> dict[str, Any]:
    rows = lt.shape[0]
    for lo in range(0, rows, chunk):
        hi = min(rows, lo + chunk)
        last = hi == rows
        nxt = ids[lo + 1 : hi + 1] if lo + 1 < len(ids) else np.zeros(0, dtype=np.int64)
        sm, sh = score_chunk(lt[lo:hi], ls[lo:hi], nxt, v_scored, last_row=last)
        for k, v in sm.items():
            same[k].append(v)
        for k, v in sh.items():
            shifted[k].append(v)
    n_chunks = (rows + chunk - 1) // chunk
    row_same = {k: np.concatenate(same[k][-n_chunks:]) for k in ("kl", "tv", "top1", "top5")}
    return {
        "n_same_row": int(row_same["kl"].size),
        "kl_mean": float(row_same["kl"].mean()),
        "kl_p99": float(np.quantile(row_same["kl"], 0.99, method="linear")),
        "top1_agreement": float(row_same["top1"].mean()),
        "top5_agreement": float(row_same["top5"].mean()),
    }


def load_eval_rows(data_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load evaluation rows from either a split directory (manifest.json + *.jsonl) or a single JSONL file."""
    if data_path.is_file():
        rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
        return {"rows_sha256": sha256_file(data_path), "n_rows": len(rows)}, rows
    manifest_p = data_path / "manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.is_file() else {}
    rows: list[dict[str, Any]] = []
    rows_jsonl = data_path / "rows.jsonl"
    if rows_jsonl.is_file():
        rows = [json.loads(line) for line in rows_jsonl.read_text().splitlines() if line.strip()]
    else:
        for p in sorted(data_path.glob("*.jsonl")):
            for line in p.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return manifest, rows


def dequant_block_fp8_mlx(q_u8: np.ndarray, scale_inv_f32: np.ndarray):
    import mlx.core as mx

    assert q_u8.ndim == 2 and q_u8.dtype == np.uint8
    assert scale_inv_f32.ndim == 2 and scale_inv_f32.dtype == np.float32
    n, k = q_u8.shape
    nb = (n + BLOCK - 1) // BLOCK
    kb = (k + BLOCK - 1) // BLOCK
    assert not np.any((q_u8 & 0x7F) == 0x7F), "NaN E4M3FN code in weight tensor"
    assert np.all(np.isfinite(scale_inv_f32)) and np.all(scale_inv_f32 > 0.0), "Invalid scale_inv"

    f = mx.from_fp8(mx.array(q_u8, dtype=mx.uint8), dtype=mx.float32)
    pad_k = kb * BLOCK - k
    s = mx.array(scale_inv_f32, dtype=mx.float32)
    if scale_inv_f32.shape == (n, kb):
        if pad_k > 0:
            f = mx.pad(f, [(0, 0), (0, pad_k)], constant_values=0.0)
        dq = (f.reshape(n, kb, BLOCK) * s[:, :, None]).reshape(n, kb * BLOCK)[:, :k]
        return dq.astype(mx.bfloat16)
    assert scale_inv_f32.shape == (nb, kb), (scale_inv_f32.shape, (nb, kb), (n, kb))
    pad_n = nb * BLOCK - n
    if pad_n > 0 or pad_k > 0:
        f = mx.pad(f, [(0, pad_n), (0, pad_k)], constant_values=0.0)
    dq = (f.reshape(nb, BLOCK, kb, BLOCK) * s[:, None, :, None]).reshape(nb * BLOCK, kb * BLOCK)[:n, :k]
    return dq.astype(mx.bfloat16)


def _load_v2_embed_decoders():
    import importlib.util

    p = Path(__file__).resolve().parent / "07b_bake_v2_zero_bw.py"
    spec = importlib.util.spec_from_file_location("bake_v2_zero_bw", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decode_exl3_embed_matrix_f32, mod.decode_nvfp4_matrix_f32


def load_all_llm_dense_onto_candidate(model_c, pack_dir: Path) -> dict[str, Any]:
    """Load all LLM dense tensors from dense-00001.safetensors (V1 FP8 embed or V2 EXL3-K4 / NVFP4 embed)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    dense_path = pack_dir / "dense-00001.safetensors"
    dense_sha = sha256_file(dense_path)
    header, data_start = read_safetensors_header(dense_path)

    embed_mode = "fp8"
    if "model.llm.embed.trellis" in header:
        embed_mode = "exl3"
    elif "model.llm.embed.weight" in header and header["model.llm.embed.weight"]["dtype"] == "U8":
        embed_mode = "nvfp4"
    elif "model.llm.embed.weight" in header and header["model.llm.embed.weight"]["dtype"] == "BF16":
        embed_mode = "bf16"

    raw_weights: dict[str, Any] = {}
    fp8_count = 0
    nonfp8_count = 0
    with dense_path.open("rb") as f:
        if embed_mode in ("exl3", "nvfp4"):
            decode_exl3_embed, decode_nvfp4 = _load_v2_embed_decoders()
            if embed_mode == "exl3":
                def _read_np(k: str, dtype: str) -> np.ndarray:
                    m = header[k]
                    f.seek(data_start + m["data_offsets"][0])
                    return np.frombuffer(
                        f.read(m["data_offsets"][1] - m["data_offsets"][0]), dtype=dtype
                    ).reshape(m["shape"])

                tr = _read_np("model.llm.embed.trellis", "<i2")
                svh = _read_np("model.llm.embed.svh", "<f2")
                suh = _read_np("model.llm.embed.suh", "<f2")
                cb = "mul1" if "model.llm.embed.mul1" in header else ("mcg" if "model.llm.embed.mcg" in header else "default")
                emb_f32 = decode_exl3_embed(tr, svh, suh, codebook=cb)
            else:
                def _read_np(k: str, dtype: str) -> np.ndarray:
                    m = header[k]
                    f.seek(data_start + m["data_offsets"][0])
                    return np.frombuffer(
                        f.read(m["data_offsets"][1] - m["data_offsets"][0]), dtype=dtype
                    ).reshape(m["shape"])

                c_u8 = _read_np("model.llm.embed.weight", np.uint8)
                s_u8 = _read_np("model.llm.embed.weight_scale", np.uint8)
                g_f32 = float(_read_np("model.llm.embed.weight_scale_2", "<f4").reshape(-1)[0])
                emb_f32 = decode_nvfp4(c_u8, s_u8, g_f32)
            emb_arr = mx.array(emb_f32, dtype=mx.bfloat16)
            mx.eval(emb_arr)
            raw_weights["model.llm.embed.weight"] = emb_arr
            del emb_f32

        for key, meta in header.items():
            if key == "__metadata__" or key.endswith("_scale_inv"):
                continue
            if embed_mode in ("exl3", "nvfp4") and key.startswith("model.llm.embed."):
                continue
            dt = meta["dtype"]
            sh = meta["shape"]
            s0, s1 = meta["data_offsets"]
            f.seek(data_start + s0)
            buf = f.read(s1 - s0)
            if dt == "F8_E4M3":
                s_key = key[:-7] + ".weight_scale_inv" if key.endswith(".weight") else key + "_scale_inv"
                sm = header[s_key]
                assert sm["dtype"] == "F32", (s_key, sm["dtype"])
                ss0, ss1 = sm["data_offsets"]
                f.seek(data_start + ss0)
                s_f32 = np.frombuffer(f.read(ss1 - ss0), dtype="<f4").reshape(sm["shape"])
                q_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(sh)
                arr = dequant_block_fp8_mlx(q_u8, s_f32)
                mx.eval(arr)
                raw_weights[key] = arr
                fp8_count += 1
            elif dt == "BF16":
                arr = mx.array(np.frombuffer(buf, dtype="<u2").reshape(sh)).view(mx.bfloat16)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            elif dt == "F32":
                arr = mx.array(np.frombuffer(buf, dtype="<f4").reshape(sh), dtype=mx.float32)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            elif dt == "F16":
                arr = mx.array(np.frombuffer(buf, dtype="<f2").reshape(sh), dtype=mx.float16)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            else:
                raise ValueError(f"unsupported dtype {dt} for {key}")

    sanitized = model_c.sanitize(raw_weights)
    del raw_weights
    cur_params = dict(tree_flatten(model_c.parameters()))
    for k, v in sanitized.items():
        if v.dtype != cur_params[k].dtype:
            sanitized[k] = v.astype(cur_params[k].dtype)
    model_c.load_weights(list(sanitized.items()), strict=False)
    mx.eval(model_c.parameters())
    mx.clear_cache()
    return {
        "dense_00001_sha256": dense_sha,
        "embed_mode": embed_mode,
        "fp8_modules": fp8_count,
        "non_fp8_tensors": nonfp8_count,
        "sanitized_loaded": len(sanitized),
    }


def raw_logits_chunked(model, ids: np.ndarray, prefill_chunk: int = 2048) -> np.ndarray:
    """Compute full-sequence logits via chunked prefill (matches exact KV cache progression)."""
    import mlx.core as mx

    cache = model.make_cache()
    chunks = []
    n = len(ids)
    for lo in range(0, n, prefill_chunk):
        hi = min(n, lo + prefill_chunk)
        out = model(mx.array(ids[lo:hi])[None], cache=cache)[0]
        mx.eval(out)
        chunks.append(np.array(out, dtype=np.float32))
        mx.clear_cache()
    return np.concatenate(chunks, axis=0)


def load_candidate_model(reference: str, candidate: str, kind: str, dtype_name: str):
    import mlx.core as mx
    from inkling2_exl3 import kl
    from inkling2_exl3.sage_pack import sage_layer_matrices

    dtype = getattr(mx, dtype_name)
    if kind == "mlx":
        model_c, _ = kl.load_reference(candidate)
        return model_c, {"kind": "mlx"}

    model_c, _ = kl.load_reference(reference)
    n_layers = len(model_c.model.language_model.layers)
    for i in range(n_layers):
        if kind == "sage":
            mats = sage_layer_matrices(candidate, i)
        else:
            mats = kl.layer_matrices_from_pack(candidate, i)
        kl.swap_layer(model_c, i, mats, dtype)
        del mats

    info: dict[str, Any] = {"kind": kind}
    if kind == "design-b":
        info["dense"] = load_all_llm_dense_onto_candidate(model_c, Path(candidate))
    mx.clear_cache()
    return model_c, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="Official BF16 Inkling-2-Mini directory")
    ap.add_argument("--candidate", required=True, help="Candidate pack or MLX checkpoint directory")
    ap.add_argument("--candidate-kind", choices=("design-b", "exl3", "sage", "mlx"), default="design-b")
    ap.add_argument("--data", required=True, help="Evaluation split directory or rows.jsonl")
    ap.add_argument("--student-id", required=True, help="Human-readable label for candidate in output JSON")
    ap.add_argument("--teacher-id", default="thinkingmachines/Inkling-2-Mini (BF16 MLX)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--score-chunk", type=int, default=128)
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    args = ap.parse_args()

    import mlx.core as mx
    from inkling2_exl3 import kl

    manifest, rows = load_eval_rows(Path(args.data))
    t0 = time.time()
    print(f"Loading BF16 reference from {args.reference}...", flush=True)
    model_r, _ = kl.load_reference(args.reference)
    print(f"Loading candidate ({args.candidate_kind}) from {args.candidate}...", flush=True)
    model_c, cand_info = load_candidate_model(args.reference, args.candidate, args.candidate_kind, args.dtype)

    first_ids = np.asarray(rows[0]["token_ids"][:8], dtype=np.int64)
    v_scored = int(raw_logits_chunked(model_r, first_ids, prefill_chunk=8).shape[-1])
    print(f"Scoring {len(rows)} rows over vocab_scored={v_scored} in float64...", flush=True)

    same: dict[str, list[np.ndarray]] = defaultdict(list)
    shifted: dict[str, list[np.ndarray]] = defaultdict(list)
    per_row: list[dict[str, Any]] = []
    t_eval = time.time()

    for i, row in enumerate(rows):
        ids = np.asarray(row["token_ids"], dtype=np.int64)
        if len(ids) < 2:
            continue
        lt = raw_logits_chunked(model_r, ids, prefill_chunk=args.prefill_chunk)
        ls = raw_logits_chunked(model_c, ids, prefill_chunk=args.prefill_chunk)
        L = min(lt.shape[0], ls.shape[0], len(ids))
        rec = accumulate_pair(lt[:L], ls[:L], ids[:L], v_scored, same, shifted, chunk=args.score_chunk)
        rec["domain"] = row.get("domain", "unknown")
        rec["id"] = row.get("id") or row.get("source") or i
        per_row.append(rec)
        print(
            f"row {i:02d} {str(rec['domain']):14s} tok={rec['n_same_row']:5d} "
            f"KL={rec['kl_mean']:.5f} top1={rec['top1_agreement'] * 100:.2f}% "
            f"top5={rec['top5_agreement'] * 100:.2f}%",
            flush=True,
        )
        del lt, ls
        gc.collect()
        mx.clear_cache()

    pooled = finalize(same, shifted)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_row:
        by_dom[rec["domain"]].append(rec)

    domain_stats = {}
    for d, recs in by_dom.items():
        tok_total = sum(r["n_same_row"] for r in recs)
        domain_stats[d] = {
            "rows": len(recs),
            "tokens": int(tok_total),
            "kl_mean": float(sum(r["kl_mean"] * r["n_same_row"] for r in recs) / tok_total),
            "top1_agreement": float(sum(r["top1_agreement"] * r["n_same_row"] for r in recs) / tok_total),
            "top5_agreement": float(sum(r["top5_agreement"] * r["n_same_row"] for r in recs) / tok_total),
        }

    report = {
        "schema": SCORE_SCHEMA,
        "arithmetic": "float64",
        "vocab_scored": v_scored,
        "top5_definition": "reference_argmax_in_candidate_top5",
        "scorer": {
            "name": "Float64 Teacher-Forced KL Evaluation (adapted from vcruz305/Top-and-KLD)",
            "upstream": f"https://github.com/vcruz305/Top-and-KLD/tree/{UPSTREAM_COMMIT}",
        },
        "provenance": {
            "teacher_id": args.teacher_id,
            "student_id": args.student_id,
            "candidate_kind": args.candidate_kind,
            "candidate_info": cand_info,
            "manifest_sha256": manifest.get("manifest_sha256") or manifest.get("rows_sha256"),
            "prefill_chunk": args.prefill_chunk,
            "elapsed_s": round(time.time() - t_eval, 2),
            "total_s": round(time.time() - t0, 2),
        },
        "pooled": {"all_tokens": pooled},
        "by_domain": domain_stats,
        "per_row": per_row,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print("EVAL_DONE", json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
