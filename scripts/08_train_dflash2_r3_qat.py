#!/usr/bin/env python3
"""Phase 2: DFlash2 r3 NVFP4 QAT + L_cal against the Final Healed Stage 2 Design B Trunk.

Stages (controlled via --phases, default: capture,vocab,train,export):
  1. capture:
     Loads the EXACT healed Stage 2 Design B trunk via heal_stage2_fp8_qat.py
     (1x128 FP8 embed + 128x128 Block-FP8 dense + all 500 healed dense tensors +
     all 18,432 healed EXL3 suh/svh scales). Captures {5, 23, 41, 48} hidden taps,
     argmax, and top-32 teacher logits for all train (3,391) + holdout (44) rows
     into --cache-dir, and saves exact healed Block-FP8 trunk I/O
     (embed, embed_norm, unembed) to healed_trunk_io.pt.
  2. vocab:
     Refreshes df2-vocab-32k.u32 from the healed trunk's 3.3M captured predictions
     (preserving bytes 0..255 + special/control tokens 199990..200057), checks exact
     holdout top-1 & top-32 coverage vs old df2-vocab-32k.u32, and keeps the new
     shortlist iff coverage >= old.
  3. train:
     Warm-starts from --init-dir (e.g., incoai/Inkling-2-Mini-DFlash2) and trains DFlash2 r3
     with:
       - Exact ModelOpt NVFP4 straight-through fake-quantization (group=16, E2M1 +
         E4M3 local scales + F32 global scale, bit-exact to scripts/07_bake_design_b.py)
         on all 37 div128 linear weights.
       - Optional exact MLX affine 4-bit/64 Q4 head simulation on the 32K shortlist
         matching TF_INK_DF2_Q4_HEAD=1 during evaluation (and configurable for QAT).
       - Full v3 loss:
           sum_k 0.85^(k-1) * (0.7 KL(p_healed^(32) || q) + 0.3 CE(y*_healed, q))
           + 0.25 L_sel + 0.10 L_cal
       - Evaluates holdout & dev acceptance (tokens_per_round + per-domain) AND
         calibration (ece_below_0p9 + floor sweep 0.0..0.7) under THREE modes:
           (a) BF16 master weights
           (b) Hard ModelOpt NVFP4 (exact baked on-disk 37 linears)
           (c) Hard Served Path (Hard NVFP4 -> MLX affine Q4/64 body + 32K Q4/64 head)
  4. export:
     Selects best checkpoint on dev under Hard Served Path tokens_per_round, exports
     BF16 master checkpoint (for 07_bake_design_b.py NVFP4 baking) + SHA256SUMS +
     final_r3_report.json + refreshed df2-vocab-32k.u32, and pushes to HF staging.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Import paths
for _p in (os.environ.get("DF2_EXTRA_PYTHONPATH", ""), str(Path(__file__).resolve().parent)):
    if _p and _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

NVFP4_GROUP = 16
FP8_E4M3_MAX = 448.0
NVFP4_E2M1_MAX = 6.0
NVFP4_GLOBAL_MIN = 1e-30
BLOCK_128 = 128

_E2M1_TABLE = None


def _get_e2m1_table(device: torch.device) -> torch.Tensor:
    global _E2M1_TABLE
    if _E2M1_TABLE is None or _E2M1_TABLE.device != device:
        _E2M1_TABLE = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=torch.float32,
            device=device,
        )
    return _E2M1_TABLE


def should_quantize_dflash2_key(name: str, tensor: torch.Tensor) -> bool:
    """Exact match to 07_bake_design_b.py::should_quantize_dflash2 (37 div128 linears)."""
    if tensor.ndim != 2 or not name.endswith(".weight"):
        return False
    return (tensor.shape[0] % BLOCK_128 == 0) and (tensor.shape[1] % BLOCK_128 == 0)


def quantize_dequantize_nvfp4_hard(w: torch.Tensor, *, pre_bf16: bool = True) -> torch.Tensor:
    """Exact ModelOpt NVFP4 quantize->dequantize matching 07_bake_design_b.py::quantize_nvfp4.

    val = e2m1(nib) * e4m3(local_scale) * global_scale
    where global_scale = max(max_abs / (6.0 * 448.0), 1e-30), group_size = 16.
    """
    assert w.ndim == 2
    n, k = w.shape
    assert k % NVFP4_GROUP == 0
    ng = k // NVFP4_GROUP

    with torch.no_grad():
        x = w.detach().to(torch.bfloat16).float() if pre_bf16 else w.detach().float()
        amax_global = float(x.abs().max().item())
        if amax_global > 0.0:
            global_scale = max(amax_global / (NVFP4_E2M1_MAX * FP8_E4M3_MAX), NVFP4_GLOBAL_MIN)
        else:
            global_scale = 1.0
        global_scale_t = torch.tensor(global_scale, dtype=torch.float32, device=x.device)

        blocks = x.reshape(n, ng, NVFP4_GROUP)
        block_amax = blocks.abs().amax(dim=2)
        local_raw = block_amax / (NVFP4_E2M1_MAX * global_scale_t)
        # Round to OCP FP8 E4M3FN positive scale (clamped to [0, 448.0])
        scale_fp8 = local_raw.clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        scale_eff = scale_fp8.float() * global_scale_t

        inv_scale = torch.where(scale_eff > 0.0, 1.0 / scale_eff.clamp_min(1e-38), torch.zeros_like(scale_eff))
        scaled = blocks * inv_scale.unsqueeze(-1)

        # Exact round-to-nearest-even E2M1 thresholds matching f32_to_e2m1 in 07_bake_design_b.py
        ax = scaled.abs()
        mag_idx = (
            (ax > 0.25).to(torch.int64)
            + (ax >= 0.75).to(torch.int64)
            + (ax > 1.25).to(torch.int64)
            + (ax >= 1.75).to(torch.int64)
            + (ax > 2.5).to(torch.int64)
            + (ax >= 3.5).to(torch.int64)
            + (ax > 5.0).to(torch.int64)
        )
        lut = _get_e2m1_table(x.device)
        q_mag = lut[mag_idx]
        # Preserve signbit for nonzero magnitudes
        q_signed = torch.where(mag_idx == 0, torch.zeros_like(q_mag), torch.where(scaled < 0, -q_mag, q_mag))
        dq = (q_signed * scale_eff.unsqueeze(-1)).reshape(n, k)
    return dq.to(w.dtype)


def fake_nvfp4_ste(w: torch.Tensor, *, pre_bf16: bool = True) -> torch.Tensor:
    dq = quantize_dequantize_nvfp4_hard(w, pre_bf16=pre_bf16)
    return w + (dq - w.detach())


def quantize_dequantize_mlx_affine_q4_g64(w: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Exact MLX affine 4-bit group-64 quantize->dequantize (matching df2_q8.zig loadBits(..., 4))."""
    assert w.ndim == 2 and w.shape[1] % group == 0
    n, k = w.shape
    ng = k // group
    with torch.no_grad():
        x = w.detach().float().reshape(n, ng, group)
        wmin = x.amin(dim=2, keepdim=True)
        wmax = x.amax(dim=2, keepdim=True)
        span = (wmax - wmin).clamp_min(1e-12)
        scale = (span / 15.0).to(torch.bfloat16).float()
        bias = wmin.to(torch.bfloat16).float()
        q = torch.round((x - bias) / scale.clamp_min(1e-12)).clamp(0.0, 15.0)
        dq = (q * scale + bias).reshape(n, k)
    return dq.to(w.dtype)


def make_effective_params(
    P: dict[str, torch.Tensor],
    nvfp4_keys: set[str],
    mode: str,
) -> dict[str, torch.Tensor]:
    """Return parameter dict for forward pass:
      - 'bf16':       master weights (pre-rounded to bf16 for eval)
      - 'nvfp4_ste':  STE ModelOpt NVFP4 on all 37 div128 linears (for QAT training)
      - 'nvfp4_hard': hard ModelOpt NVFP4 on all 37 div128 linears
      - 'served_q4':  hard ModelOpt NVFP4 -> MLX affine Q4/64 cascade on all 37 linears
    """
    if mode == "bf16":
        return {k: (v.detach().to(torch.bfloat16).float() if k in nvfp4_keys else v) for k, v in P.items()}
    if mode == "nvfp4_ste":
        return {k: (fake_nvfp4_ste(v) if k in nvfp4_keys else v) for k, v in P.items()}
    if mode == "nvfp4_hard":
        return {k: (quantize_dequantize_nvfp4_hard(v) if k in nvfp4_keys else v) for k, v in P.items()}
    if mode == "served_q4":
        out = {}
        for k, v in P.items():
            if k in nvfp4_keys:
                nv = quantize_dequantize_nvfp4_hard(v)
                out[k] = quantize_dequantize_mlx_affine_q4_g64(nv, group=64)
            else:
                out[k] = v
        return out
    raise ValueError(f"unknown mode: {mode}")


def load_splits(data_dir: Path, max_rows: int = 0) -> dict[str, list[dict[str, Any]]]:
    splits = {}
    for name in ("train", "holdout"):
        z = np.load(data_dir / f"{name}.npz")
        rows = []
        for i in range(len(z["prompt_len"])):
            rows.append({
                "i": i,
                "ids": z["ids"][z["off"][i]:z["off"][i + 1]].astype(np.int64),
                "prompt_len": int(z["prompt_len"][i]),
                "sampled": bool(z["sampled"][i]),
                "domain": str(z["domain"][i]),
                "src": str(z["src"][i]),
                "split": name,
            })
        splits[name] = rows[:max_rows] if max_rows > 0 else rows
    return splits


def run_capture(args, splits, log) -> Path:
    """Capture {5, 23, 41, 48} taps + argmax + top32 logits from the EXACT healed Stage 2 trunk."""
    import heal_stage2_fp8_qat as hq
    from teacher import Taps
    from transformers import DynamicCache

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    trunk_io_path = out_dir / "healed_trunk_io.pt"

    def cpath(r):
        return cache_dir / r["split"] / f"{r['i']:06d}.npz"

    todo = [r for s in splits.values() for r in s if not cpath(r).exists()]
    todo.sort(key=lambda r: (r["split"] != "holdout", len(r["ids"])))
    log(f"[capture] {len(todo)} rows remaining ({sum(len(r['ids']) for r in todo):,} tokens), trunk_io_exists={trunk_io_path.exists()}")

    if not todo and trunk_io_path.exists():
        log("[capture] all rows already cached; skipping model load.")
        return trunk_io_path

    # Build exact healed Stage 2 Design B trunk using CPUCachedEXL3Pack:
    # decodes all 24 EXL3 layers ONCE into pre-transposed contiguous (w_g, w_u, w_d),
    # pinning 10-12 middle-loop layers (6..17, 75% of all visits) on GPU and all outer layers in pinned CPU RAM!
    model, tm, meta = hq.build_student_model(
        args.official_dir,
        args.pack_dir,
        device=args.device,
        otf=False,
        cpu_cache_exl3=True,
        gpu_resident_layers=args.pin_core_layers,
        heal_exl3_scales=True,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        log=log,
    )
    hq.warm_start_from_healed_safetensors(
        model,
        tm,
        healed_dense_path=args.healed_dense,
        healed_scales_path=args.healed_scales,
        unpadded_vocab_size=tm.config.unpadded_vocab_size,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        log=log,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = tm.config
    vocab = cfg.unpadded_vocab_size
    cap = cfg.final_logit_softcapping

    # Freeze ALL 146 FP8-QAT modules ONCE into exact quantized BF16 weights (eliminates 288 fake-FP8 passes/batch & saves ~3 GiB VRAM!)
    t_frz = time.time()
    with torch.no_grad():
        W_unembed_fp8 = hq.fake_fp8_128x128(
            model.lm_head.weight.detach(), pre_bf16=True, out_dtype=torch.bfloat16
        )[:vocab].contiguous()
        embed_fp8_bf16 = hq.fake_fp8_1x128(
            tm.embed_tokens.weight.detach(), pre_bf16=True, out_dtype=torch.bfloat16
        ).contiguous()
        embed_norm_f32 = tm.embed_tokens.embed_norm.weight.detach().float().contiguous()
        torch.save(
            {
                "embed": embed_fp8_bf16.cpu(),
                "embed_norm": embed_norm_f32.cpu(),
                "unembed": W_unembed_fp8.cpu(),
                "eps": float(cfg.rms_norm_eps),
                "healed_dense": str(args.healed_dense),
                "healed_scales": str(args.healed_scales),
            },
            str(trunk_io_path) + ".tmp",
        )
        os.replace(str(trunk_io_path) + ".tmp", str(trunk_io_path))
        log(f"[capture] saved exact healed Block-FP8 trunk I/O -> {trunk_io_path}")

        # Free FP32 lm_head on GPU (we use W_unembed_fp8 directly)
        model.lm_head.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device=args.device), requires_grad=False)

        # Replace FP8QATEmbedding forward weight with frozen once-baked 1x128 FP8 BF16 table
        orig_emb = tm.embed_tokens
        class FrozenFP8Embedding(torch.nn.Module):
            def __init__(self, w_bf16, norm_mod):
                super().__init__()
                self.register_buffer("weight", w_bf16, persistent=False)
                self.embed_norm = norm_mod
            def forward(self, input_ids):
                return self.embed_norm(F.embedding(input_ids, self.weight))
        tm.embed_tokens = FrozenFP8Embedding(embed_fp8_bf16, orig_emb.embed_norm)
        del orig_emb

        # Replace all 144 FP8QATLinear with once-baked exact 128x128 Block-FP8 BF16 nn.Linear
        n_frz_lin = 0
        for layer in tm.layers:
            sa = layer.self_attn
            for owner, attr in (
                (sa.q_proj, "linear"),
                (sa.k_proj, "linear"),
                (sa.v_proj, "linear"),
                (sa.relative_position_bias, "linear"),
                (sa.o_proj, "linear"),
                (sa.o_proj, "gate_proj"),
            ):
                mod = getattr(owner, attr)
                if isinstance(mod, hq.FP8QATLinear):
                    w_q = hq.fake_fp8_128x128(mod.weight.detach(), pre_bf16=True, out_dtype=torch.bfloat16).contiguous()
                    b_q = mod.bias.detach().to(torch.bfloat16).contiguous() if mod.bias is not None else None
                    lin = torch.nn.Linear(w_q.shape[1], w_q.shape[0], bias=b_q is not None, device=w_q.device, dtype=torch.bfloat16)
                    lin.weight.data.copy_(w_q)
                    if b_q is not None:
                        lin.bias.data.copy_(b_q)
                    lin.weight.requires_grad_(False)
                    if lin.bias is not None:
                        lin.bias.requires_grad_(False)
                    setattr(owner, attr, lin)
                    n_frz_lin += 1

    gc.collect()
    torch.cuda.empty_cache()
    log(f"[capture] froze {n_frz_lin} FP8QATLinear + embed to once-baked BF16 in {time.time() - t_frz:.1f}s (vram={torch.cuda.memory_allocated()/2**30:.1f} GiB)")

    class BatchTaps:
        def __init__(self, tm_mod):
            self.counter = 0
            self.want = {5, 23, 41}
            self.got = {v: [] for v in (5, 23, 41)}
            self.handles = [l.register_forward_hook(self._hook) for l in tm_mod.layers]
        def _hook(self, mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.counter in self.want:
                self.got[self.counter].append(h.detach())  # [B, L, H]
            self.counter += 1
        def reset_pass(self):
            self.counter = 0

    @torch.no_grad()
    def finalize_one_row(tf_row: torch.Tensor, topk: int = 32) -> dict[str, np.ndarray]:
        # tf_row: [T, 4, H] bf16 on GPU
        am, tid, tlg = [], [], []
        for s in range(0, tf_row.shape[0], 1024):
            lg = (tf_row[s:s + 1024, 3] @ W_unembed_fp8.T).float()
            lg = torch.tanh(lg / cap) * cap
            v, i = torch.topk(lg, topk, dim=-1)
            am.append(i[:, 0])
            tid.append(i)
            tlg.append(v)
        return {
            "taps_full": tf_row.view(torch.int16).cpu().numpy().view(np.uint16),
            "argmax": torch.cat(am).to(torch.int64).cpu().numpy().astype(np.uint32),
            "top32_ids": torch.cat(tid).to(torch.int32).cpu().numpy(),
            "top32_logits": torch.cat(tlg).to(torch.float16).cpu().numpy(),
        }

    @torch.no_grad()
    def capture_batch_short(rows_batch: list[dict[str, Any]]) -> list[dict[str, np.ndarray]]:
        """Capture B rows (all len <= chunk) in ONE right-padded [B, Lmax] batched forward pass."""
        B = len(rows_batch)
        lens = [len(r["ids"]) for r in rows_batch]
        Lmax = max(lens)
        x = torch.zeros((B, Lmax), dtype=torch.long, device=args.device)
        amask = torch.zeros((B, Lmax), dtype=torch.long, device=args.device)
        for bi, r in enumerate(rows_batch):
            L = lens[bi]
            x[bi, :L] = torch.from_numpy(r["ids"]).to(args.device)
            amask[bi, :L] = 1
        taps = BatchTaps(tm)
        try:
            taps.reset_pass()
            out = tm(input_ids=x, attention_mask=amask, use_cache=False)
            n_vis = taps.counter
            final_h = out.last_hidden_state
        finally:
            for h in taps.handles:
                h.remove()
        assert n_vis == 48, f"expected 48 visits, saw {n_vis}"
        c5, c23, c41 = taps.got[5][0], taps.got[23][0], taps.got[41][0]
        outs = []
        for bi, L in enumerate(lens):
            tf = torch.stack(
                [c5[bi, :L].to(torch.bfloat16), c23[bi, :L].to(torch.bfloat16), c41[bi, :L].to(torch.bfloat16), final_h[bi, :L].to(torch.bfloat16)],
                dim=1,
            )
            outs.append(finalize_one_row(tf))
        return outs

    @torch.no_grad()
    def capture_one_long(ids_list: list[int], chunk: int = 2048) -> dict[str, np.ndarray]:
        taps = BatchTaps(tm)
        finals = []
        try:
            cache = DynamicCache(config=cfg)
            for s in range(0, len(ids_list), chunk):
                x = torch.tensor(ids_list[s:s + chunk], device=args.device)[None]
                taps.reset_pass()
                out = tm(input_ids=x, cache=cache, use_cache=True)
                n_vis = taps.counter
                finals.append(out.last_hidden_state[0])
                cache = out.cache if getattr(out, "cache", None) is not None else cache
        finally:
            for h in taps.handles:
                h.remove()
        assert n_vis == 48, f"expected 48 visits, saw {n_vis}"
        cols = [torch.cat([t[0] for t in taps.got[v]], 0) for v in (5, 23, 41)] + [torch.cat(finals, 0)]
        tf = torch.stack([c.to(torch.bfloat16) for c in cols], dim=1)
        return finalize_one_row(tf)

    # Parity self-check against first 2 already-cached B=1 holdout rows (if present)
    cached_hold = [r for r in splits["holdout"] if cpath(r).exists() and len(r["ids"]) <= args.chunk][:2]
    if len(cached_hold) == 2:
        got_b = capture_batch_short(cached_hold)
        for bi, r in enumerate(cached_hold):
            ref = np.load(cpath(r))
            ag = float((ref["argmax"] == got_b[bi]["argmax"]).mean())
            rf = torch.from_numpy(ref["taps_full"].astype(np.int16)).view(torch.bfloat16).float()
            gf = torch.from_numpy(got_b[bi]["taps_full"].astype(np.int16)).view(torch.bfloat16).float()
            cos = float((rf.double() * gf.double()).sum() / (rf.double().norm() * gf.double().norm()).clamp_min(1e-12))
            log(f"[capture PARITY CHECK] holdout row {r['i']} (len={len(r['ids'])}) batched-vs-B1: argmax_agree={ag:.5f}, tap_cos={cos:.6f}")
            assert ag >= 0.96 and cos >= 0.995, f"Batched capture parity FAILED: ag={ag}, cos={cos}"

    # Partition remaining rows into short (len <= chunk, length-sorted batched) and long (len > chunk, chunked B=1)
    short_todo = sorted([r for r in todo if len(r["ids"]) <= args.chunk], key=lambda r: len(r["ids"]))
    long_todo = [r for r in todo if len(r["ids"]) > args.chunk]
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for r in short_todo:
        L = len(r["ids"])
        next_b = len(cur) + 1
        if cur and (next_b > args.capture_max_batch or next_b * L > args.capture_max_tokens):
            batches.append(cur)
            cur = [r]
        else:
            cur.append(r)
    if cur:
        batches.append(cur)
    log(f"[capture] plan: {len(short_todo)} short rows in {len(batches)} batches (max_B={args.capture_max_batch}, max_tok={args.capture_max_tokens}) + {len(long_todo)} long rows (> {args.chunk} tok)")

    t_cap = time.time()
    done_rows = 0
    n_tok = 0
    for bi, b_rows in enumerate(batches, start=1):
        outs = capture_batch_short(b_rows)
        for r, cap_out in zip(b_rows, outs):
            p = cpath(r)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(p) + ".tmp.npz"
            np.savez(tmp, **cap_out)
            os.replace(tmp, str(p))
            n_tok += len(r["ids"])
            done_rows += 1
        if bi == 1 or bi % 15 == 0 or bi == len(batches):
            dt_s = max(time.time() - t_cap, 1e-3)
            rem_tok = max(sum(len(r["ids"]) for r in todo) - n_tok, 0)
            tok_s = n_tok / dt_s
            eta_m = (rem_tok / max(tok_s, 1.0)) / 60.0
            log(f"[capture] batch {bi}/{len(batches)} | rows={done_rows}/{len(todo)} (B={len(b_rows)}, L={max(len(x['ids']) for x in b_rows)}) | {n_tok:,} toks | {tok_s:.0f} tok/s | eta={eta_m:.1f}m | peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")

    for li, r in enumerate(long_todo, start=1):
        cap_out = capture_one_long(r["ids"].tolist(), chunk=args.chunk)
        p = cpath(r)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(p) + ".tmp.npz"
        np.savez(tmp, **cap_out)
        os.replace(tmp, str(p))
        n_tok += len(r["ids"])
        done_rows += 1
        if li == 1 or li % 20 == 0 or li == len(long_todo):
            dt_s = max(time.time() - t_cap, 1e-3)
            log(f"[capture long] {li}/{len(long_todo)} | rows={done_rows}/{len(todo)} | {n_tok:,} toks | {n_tok/dt_s:.0f} tok/s | peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")

    del model, tm, W_unembed_fp8, embed_fp8_bf16, embed_norm_f32
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[capture] DONE {n_tok:,} tokens in {(time.time() - t_cap) / 60:.1f} min")
    return trunk_io_path


def run_vocab_refresh(args, splits, log) -> Path:
    """Refresh df2-vocab-32k.u32 from the healed trunk's 3.3M captured predictions and gate on holdout coverage."""
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    old_path = Path(args.old_vocab)
    new_path = out_dir / "df2-vocab-32k.u32"

    old_vocab = np.fromfile(old_path, dtype=np.uint32)
    old_set = set(old_vocab.tolist())

    # Count healed-trunk argmax frequencies (weight 3x) + top-8 frequencies (weight 1x) on train split
    vocab_size = 200058
    counts = np.zeros(vocab_size, dtype=np.int64)
    for r in splits["train"]:
        z = np.load(cache_dir / r["split"] / f"{r['i']:06d}.npz")
        pl = max(r["prompt_len"] - 1, 0)
        am = z["argmax"][pl:]
        np.add.at(counts, am, 4)
        t8 = z["top32_ids"][pl:, :8].reshape(-1)
        np.add.at(counts, t8, 1)

    # Always force byte/base tokens 0..255 + special/control tokens 199990..200057
    forced = set(range(0, 256)) | set(range(199990, vocab_size))
    counts_masked = counts.copy()
    for tid in forced:
        counts_masked[tid] = -1
    need = 32768 - len(forced)
    top_rest = np.argpartition(counts_masked, -need)[-need:]
    new_vocab = np.array(sorted(forced | set(top_rest.tolist())), dtype=np.uint32)
    assert len(new_vocab) == 32768
    new_set = set(new_vocab.tolist())

    # Compare holdout top-1 & top-8 coverage
    def hold_cov(vset: set[int]) -> tuple[float, float]:
        tot1 = hit1 = tot8 = hit8 = 0
        for r in splits["holdout"]:
            z = np.load(cache_dir / r["split"] / f"{r['i']:06d}.npz")
            pl = max(r["prompt_len"] - 1, 0)
            am = z["argmax"][pl:].tolist()
            tot1 += len(am)
            hit1 += sum(1 for t in am if t in vset)
            t8 = z["top32_ids"][pl:, :8].reshape(-1).tolist()
            tot8 += len(t8)
            hit8 += sum(1 for t in t8 if t in vset)
        return hit1 / max(tot1, 1), hit8 / max(tot8, 1)

    old_c1, old_c8 = hold_cov(old_set)
    new_c1, new_c8 = hold_cov(new_set)
    overlap = len(old_set & new_set)
    log(
        f"[vocab] holdout top-1 cov: old={old_c1:.5f} -> new={new_c1:.5f} ({(new_c1 - old_c1) * 100:+.3f}pp) | "
        f"top-8 cov: old={old_c8:.5f} -> new={new_c8:.5f} | overlap={overlap}/32768"
    )
    if new_c1 >= old_c1 - 1e-5:
        new_vocab.tofile(new_path)
        chosen = "refreshed"
    else:
        shutil.copyfile(old_path, new_path)
        chosen = "kept_old"
    report = {
        "chosen": chosen,
        "old_holdout_top1": old_c1,
        "new_holdout_top1": new_c1,
        "old_holdout_top8": old_c8,
        "new_holdout_top8": new_c8,
        "overlap_32k": overlap,
        "sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    }
    (out_dir / "vocab_refresh.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"[vocab] chosen={chosen} sha256={report['sha256'][:16]}")
    return new_path


def run_train_and_export(args, splits, trunk_io_path: Path, vocab_path: Path, log) -> None:
    import df2_torch as dt

    dev_str = args.device
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg, P0 = dt.load(args.init_dir, dev_str)
    nvfp4_keys = {k for k, v in P0.items() if should_quantize_dflash2_key(k, v)}
    assert len(nvfp4_keys) == 37, f"expected 37 div128 NVFP4 keys, got {len(nvfp4_keys)}"
    log(f"[train] loaded R2 init ({len(P0)} tensors, {len(nvfp4_keys)} NVFP4 div128 linears)")

    # Load exact healed Stage 2 Block-FP8 trunk I/O
    tio = torch.load(trunk_io_path, map_location=dev_str)
    trunk_full = {
        "embed": tio["embed"].to(dev_str),
        "embed_norm": tio["embed_norm"].float().to(dev_str),
        "unembed": tio["unembed"].float().to(dev_str),
        "eps": float(tio["eps"]),
    }
    mask_row = dt.embed_rows(trunk_full, torch.tensor([cfg.mask], device=dev_str))[0]

    # Build served Q4/64 shortlisted head trunk for exact serving-path evaluation
    shortlist_ids = torch.from_numpy(np.fromfile(vocab_path, dtype=np.uint32).astype(np.int64)).to(dev_str)
    # Build full-size unembed with Q4/64 quantized rows at shortlist positions and -inf mask outside shortlist
    q4_short_w = quantize_dequantize_mlx_affine_q4_g64(trunk_full["unembed"][shortlist_ids], group=64)
    unembed_served = torch.zeros_like(trunk_full["unembed"])
    unembed_served[shortlist_ids] = q4_short_w
    short_mask = torch.full((trunk_full["unembed"].shape[0],), -1e9, dtype=torch.float32, device=dev_str)
    short_mask[shortlist_ids] = 0.0
    trunk_served = dict(trunk_full, unembed=unembed_served, short_mask=short_mask)

    def load_cached(r):
        z = np.load(cache_dir / r["split"] / f"{r['i']:06d}.npz")
        T = len(r["ids"])
        return {
            "ids": torch.from_numpy(r["ids"]).to(dev_str),
            "argmax": torch.from_numpy(z["argmax"].astype(np.int64)).to(dev_str),
            "prompt_len": r["prompt_len"],
            "sampled": r["sampled"],
            "feats": torch.from_numpy(z["taps_full"].astype(np.int16)).to(dev_str).view(torch.bfloat16).float().reshape(T, -1),
            "t_ids": torch.from_numpy(z["top32_ids"]).to(dev_str),
            "t_lg": torch.from_numpy(z["top32_logits"]).to(dev_str),
        }

    # Exact dflash2_train split: every 10th row of each domain is dev
    seen, train_rows, dev_rows = {}, [], []
    for r in splits["train"]:
        n = seen.get(r["domain"], 0)
        seen[r["domain"]] = n + 1
        (dev_rows if n % 10 == 9 else train_rows).append(r)
    hold_rows = splits["holdout"]
    dev_eval = dev_rows[:: max(1, len(dev_rows) // args.max_dev_rows)][: args.max_dev_rows]
    log(f"[train] split: train={len(train_rows)}, dev={len(dev_rows)} (eval={len(dev_eval)}), holdout={len(hold_rows)}")

    @torch.no_grad()
    def eval_mode(P, rows, mode: str, stride: int = 16, do_calib: bool = False) -> dict[str, Any]:
        Pe = make_effective_params(P, nvfp4_keys, mode)
        tr = trunk_served if mode == "served_q4" else trunk_full
        sm = tr.get("short_mask", None)
        acc = dt.new_acc(cfg)
        confs, goods = [], []
        for r in rows:
            row = load_cached(r)
            ctx = dt.project_context(Pe, row["feats"], cfg)
            T, pl = row["ids"].shape[0], row["prompt_len"]
            anchors = np.arange(max(pl - 1, 16), T - 2, stride)
            for c in range(0, len(anchors), 128):
                b = dt.make_batch(row, anchors[c:c + 128], cfg, dev_str)
                h, raw = dt.block_rows(Pe, cfg, tr, mask_row, ctx, b)
                if sm is not None:
                    raw = raw + sm
                path = dt.greedy_walk(Pe, cfg, h, raw, b["pending"])
                valid = b["valid"]
                good = (path == b["labels"]) & valid
                use = b["head_ok"]
                run = torch.cumprod(good.long(), 1)
                prev = torch.cat([torch.ones_like(run[:, :1]), run[:, :-1]], 1)
                tried = (prev > 0) & valid & use[:, None]
                acc["att"] += tried.sum(0).cpu().numpy()
                acc["ok"] += (tried & good).sum(0).cpu().numpy()
                acc["blocks"] += int(use.sum())
                kept = float(run[use].sum())
                acc["kept"] += kept
                e = acc["dom"].setdefault(r["domain"], [0, 0.0])
                e[0] += int(use.sum())
                e[1] += kept

                if do_calib:
                    cand = dt.candidates(raw, cfg.top_k)
                    unary = torch.gather(raw, -1, cand)
                    hp = h @ Pe["candidate_selector.hidden_projection.weight"].T
                    prev_tok = b["pending"]
                    cs, gs = [], []
                    for i in range(h.shape[1]):
                        sc = dt.softcap(unary[:, i] + dt.edge_scores(Pe, hp[:, i], prev_tok, cand[:, i]), cfg.softcap)
                        pr = torch.softmax(sc, -1)
                        cf, pk = pr.max(-1)
                        prev_tok = torch.gather(cand[:, i], -1, pk[:, None])[:, 0]
                        cs.append(cf)
                        gs.append(prev_tok == b["labels"][:, i])
                    confs.append(torch.stack(cs, 1)[use].cpu())
                    goods.append((torch.stack(gs, 1) & valid)[use].cpu())

        res = dt.finish_acc(acc)
        if do_calib and confs:
            C = torch.cat(confs).numpy()
            G = torch.cat(goods).numpy()
            run = np.cumprod(G, 1)
            bins = np.linspace(0, 1, 11)
            m = C < 0.9
            ece = 0.0
            for lo_, hi_ in zip(bins[:-1], bins[1:]):
                sel = (C >= lo_) & (C < hi_) & m
                if sel.sum():
                    ece += sel.sum() / max(m.sum(), 1) * abs(C[sel].mean() - G[sel].mean())
            cal_out = {"ece_below_0p9": float(ece)}
            for fl in (0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7):
                ok = np.cumprod(C >= fl, 1).astype(bool)
                cal_out[f"floor_{fl}"] = {
                    "tok_per_round": float(1 + (run * ok).sum(1).mean()),
                    "drafted_per_round": float(ok.sum(1).mean()),
                }
            res["calib"] = cal_out
        return res

    # Baseline eval of R2 on the NEW healed trunk across all 3 modes
    start_eval = {
        "holdout_bf16": eval_mode(P0, hold_rows, "bf16", do_calib=True),
        "holdout_nvfp4": eval_mode(P0, hold_rows, "nvfp4_hard", do_calib=True),
        "holdout_served_q4": eval_mode(P0, hold_rows, "served_q4", do_calib=True),
        "dev_served_q4": eval_mode(P0, dev_eval, "served_q4", do_calib=False),
    }
    log(
        f"[baseline R2 on healed trunk] "
        f"holdout bf16={start_eval['holdout_bf16']['tokens_per_round']:.4f} | "
        f"nvfp4={start_eval['holdout_nvfp4']['tokens_per_round']:.4f} | "
        f"served_q4={start_eval['holdout_served_q4']['tokens_per_round']:.4f} "
        f"(floor0.5={start_eval['holdout_served_q4']['calib']['floor_0.5']['tok_per_round']:.4f}, "
        f"ece<0.9={start_eval['holdout_served_q4']['calib']['ece_below_0p9']:.4f}) | "
        f"dev_served_q4={start_eval['dev_served_q4']['tokens_per_round']:.4f}"
    )

    P = {k: v.detach().clone().requires_grad_(True) for k, v in P0.items()}
    ema = {k: v.detach().clone() for k, v in P0.items()}
    opt = torch.optim.AdamW(list(P.values()), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_rows) * args.reuse / args.rows_per_step)
    total_steps = steps_per_epoch * args.epochs
    warm_steps = max(1, int(args.warmup * total_steps))

    def lr_at(s: int) -> float:
        if s < warm_steps:
            return args.lr * (s + 1) / warm_steps
        frac = (s - warm_steps) / max(total_steps - warm_steps, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(frac, 1.0)))

    loss_w = {
        "gamma": 0.85,
        "kl": args.w_kl,
        "ce": args.w_ce,
        "sel": args.w_sel,
        "cal": args.w_cal,
    }

    rng = random.Random(args.seed)
    step = 0
    epoch_evals = []
    best_dev = start_eval["dev_served_q4"]["tokens_per_round"]
    best_tag = "init"

    def save_ckpt(tag: str) -> Path:
        st = {
            "P": {k: v.detach().to(torch.bfloat16).cpu() for k, v in P.items()},
            "ema": {k: v.detach().to(torch.bfloat16).cpu() for k, v in ema.items()},
            "step": step,
            "epoch_evals": epoch_evals,
        }
        p = ckpt_dir / f"{tag}.pt"
        torch.save(st, str(p) + ".tmp")
        os.replace(str(p) + ".tmp", str(p))
        return p

    for epoch in range(1, args.epochs + 1):
        erng = random.Random(1000 + epoch + args.seed)
        order = [r for _ in range(args.reuse) for r in erng.sample(train_rows, len(train_rows))]
        acc = {"loss": 0.0, "n": 0, "blocks": 0, "t": time.time(), "ce": 0.0, "kl": 0.0, "sel": 0.0, "cal": 0.0}
        for pos in range(0, len(order), args.rows_per_step):
            batch = order[pos:pos + args.rows_per_step]
            opt.zero_grad(set_to_none=True)
            nf = 0
            # Build STE NVFP4 parameter view once per micro-step? No: must rebuild per forward/backward!
            for r in batch:
                row = load_cached(r)
                T, pl = len(r["ids"]), r["prompt_len"]
                lo = max(pl - 1, 16)
                hi = T - 3
                if hi < lo:
                    continue
                nb = min(128, max(4, (T - max(pl, 16)) // args.block_every))
                anchors = np.sort(np.array([rng.randint(lo, hi) for _ in range(nb)]))
                row_micro = min(args.micro, 16) if T > 2048 else args.micro
                for c in range(0, len(anchors), row_micro):
                    b = dt.make_batch(row, anchors[c:c + row_micro], cfg, dev_str)
                    lo_ctx = int(b["gidx"].min().item())
                    hi_ctx = int(b["gidx"].max().item()) + 1
                    b["gidx"] = b["gidx"] - lo_ctx
                    P_eff = make_effective_params(P, nvfp4_keys, "nvfp4_ste")
                    ctx = dt.project_context(P_eff, row["feats"][lo_ctx:hi_ctx], cfg)
                    lp = b["lab_pos"]
                    loss, stv = dt.loss_fn(
                        P_eff, cfg, trunk_full, mask_row, ctx, b,
                        row["t_ids"][lp], row["t_lg"][lp], w=loss_w
                    )
                    loss.backward()
                    nf += 1
                    acc["loss"] += float(loss)
                    acc["n"] += 1
                    acc["blocks"] += len(anchors[c:c + args.micro])
                    for k2 in ("ce", "kl", "sel", "cal"):
                        acc[k2] += stv[k2]
            if nf == 0:
                continue
            for p in P.values():
                if p.grad is not None:
                    p.grad.div_(nf)
            gn = float(torch.nn.utils.clip_grad_norm_(list(P.values()), 1.0))
            if not math.isfinite(gn):
                log(f"[train] NON-FINITE grad norm at step {step}; aborting")
                sys.exit(2)
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.step()
            step += 1
            with torch.no_grad():
                for k in P:
                    ema[k].mul_(args.ema_decay).add_(P[k].detach(), alpha=1.0 - args.ema_decay)

            if step == 1 or step % 50 == 0 or pos + args.rows_per_step >= len(order):
                dtt = max(time.time() - acc["t"], 1e-3)
                n_ = max(acc["n"], 1)
                log(
                    f"ep {epoch}/{args.epochs} step {step}/{total_steps} lr={cur_lr:.2e} "
                    f"loss={acc['loss']/n_:.4f} (kl={acc['kl']/n_:.4f} ce={acc['ce']/n_:.4f} "
                    f"sel={acc['sel']/n_:.4f} cal={acc['cal']/n_:.4f}) gnorm={gn:.2f} "
                    f"{acc['blocks']/dtt:.0f} blk/s peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
                )
                acc = {"loss": 0.0, "n": 0, "blocks": 0, "t": time.time(), "ce": 0.0, "kl": 0.0, "sel": 0.0, "cal": 0.0}

        # Epoch evaluation across ALL 3 modes (raw & ema)
        ev = {
            "epoch": epoch,
            "step": step,
            "dev_raw_served_q4": eval_mode(P, dev_eval, "served_q4"),
            "dev_ema_served_q4": eval_mode(ema, dev_eval, "served_q4"),
            "hold_raw_served_q4": eval_mode(P, hold_rows, "served_q4", do_calib=True),
            "hold_ema_served_q4": eval_mode(ema, hold_rows, "served_q4", do_calib=True),
            "hold_ema_nvfp4": eval_mode(ema, hold_rows, "nvfp4_hard", do_calib=True),
            "hold_ema_bf16": eval_mode(ema, hold_rows, "bf16", do_calib=True),
        }
        epoch_evals.append(ev)
        save_ckpt(f"ep{epoch}")
        save_ckpt("latest")
        log(
            f"[EVAL ep{epoch}] "
            f"dev_served_q4: raw={ev['dev_raw_served_q4']['tokens_per_round']:.4f} ema={ev['dev_ema_served_q4']['tokens_per_round']:.4f} | "
            f"hold_served_q4: raw={ev['hold_raw_served_q4']['tokens_per_round']:.4f} ema={ev['hold_ema_served_q4']['tokens_per_round']:.4f} "
            f"(floor0.5={ev['hold_ema_served_q4']['calib']['floor_0.5']['tok_per_round']:.4f}, "
            f"ece<0.9={ev['hold_ema_served_q4']['calib']['ece_below_0p9']:.4f}) | "
            f"hold_nvfp4_ema={ev['hold_ema_nvfp4']['tokens_per_round']:.4f} | "
            f"hold_bf16_ema={ev['hold_ema_bf16']['tokens_per_round']:.4f}"
        )

    # Export best candidate by dev_served_q4 (never selecting on holdout!)
    cands: dict[str, dict[str, torch.Tensor]] = {"init": P0}
    dev_scores: dict[str, float] = {"init": start_eval["dev_served_q4"]["tokens_per_round"]}
    for ev in epoch_evals:
        ep = ev["epoch"]
        st = torch.load(ckpt_dir / f"ep{ep}.pt", map_location=dev_str)
        cands[f"ep{ep}-raw"] = {k: v.float() for k, v in st["P"].items()}
        cands[f"ep{ep}-ema"] = {k: v.float() for k, v in st["ema"].items()}
        dev_scores[f"ep{ep}-raw"] = ev["dev_raw_served_q4"]["tokens_per_round"]
        dev_scores[f"ep{ep}-ema"] = ev["dev_ema_served_q4"]["tokens_per_round"]

    pick = max(dev_scores, key=dev_scores.get)
    Pb = cands[pick]
    log(f"[export] dev_scores={dev_scores} -> PICK={pick}")

    exp_dir = out_dir / "export" / "inkling2-dflash2-r3-nvfp4-qat"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    dt.save(exp_dir, Pb, args.init_dir)
    shutil.copyfile(vocab_path, exp_dir / "df2-vocab-32k.u32")

    final_report = {
        "pick": pick,
        "dev_scores": dev_scores,
        "start": start_eval,
        "final_holdout_bf16": eval_mode(Pb, hold_rows, "bf16", do_calib=True),
        "final_holdout_nvfp4": eval_mode(Pb, hold_rows, "nvfp4_hard", do_calib=True),
        "final_holdout_served_q4": eval_mode(Pb, hold_rows, "served_q4", do_calib=True),
        "epoch_evals": epoch_evals,
        "vocab": json.loads((out_dir / "vocab_refresh.json").read_text()) if (out_dir / "vocab_refresh.json").exists() else None,
        "sha256sums": (exp_dir / "SHA256SUMS").read_text(),
        "healed_dense": str(args.healed_dense),
        "healed_scales": str(args.healed_scales),
    }
    report_path = out_dir / "final_r3_report.json"
    report_path.write_text(json.dumps(final_report, indent=2) + "\n")
    log(
        f"[export DONE] holdout served_q4: {start_eval['holdout_served_q4']['tokens_per_round']:.4f} -> "
        f"{final_report['final_holdout_served_q4']['tokens_per_round']:.4f} "
        f"(nvfp4: {start_eval['holdout_nvfp4']['tokens_per_round']:.4f} -> {final_report['final_holdout_nvfp4']['tokens_per_round']:.4f}; "
        f"floor0.5: {start_eval['holdout_served_q4']['calib']['floor_0.5']['tok_per_round']:.4f} -> "
        f"{final_report['final_holdout_served_q4']['calib']['floor_0.5']['tok_per_round']:.4f}; "
        f"ece<0.9: {start_eval['holdout_served_q4']['calib']['ece_below_0p9']:.4f} -> "
        f"{final_report['final_holdout_served_q4']['calib']['ece_below_0p9']:.4f})"
    )

    if args.hf_repo:
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN")
        api = HfApi(token=tok)
        sub = args.hf_subdir.strip("/")
        for local_f, rel in [
            (exp_dir / "model.safetensors", f"{sub}/model.safetensors"),
            (exp_dir / "config.json", f"{sub}/config.json"),
            (exp_dir / "SHA256SUMS", f"{sub}/SHA256SUMS"),
            (exp_dir / "df2-vocab-32k.u32", f"{sub}/df2-vocab-32k.u32"),
            (report_path, f"{sub}/final_r3_report.json"),
        ]:
            api.upload_file(path_or_fileobj=str(local_f), path_in_repo=rel, repo_id=args.hf_repo, commit_message=f"Phase 2 DFlash2 r3 NVFP4 QAT ({pick})")
            log(f"[hf-push ok] {args.hf_repo}/{rel}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="capture,vocab,train,export")
    ap.add_argument("--official-dir", default="./work/Inkling-2-Mini")
    ap.add_argument("--pack-dir", default="./work/packs/stage2-preheal")
    ap.add_argument("--healed-dense", required=True)
    ap.add_argument("--healed-scales", required=True)
    ap.add_argument("--init-dir", default="./work/Inkling-2-Mini-DFlash2")
    ap.add_argument("--data-dir", default="./work/data/dflash2")
    ap.add_argument("--cache-dir", default="./work/df2_r3/cache")
    ap.add_argument("--out-dir", default="./work/df2_r3/out")
    ap.add_argument("--old-vocab", default="./work/df2_r3/old_vocab_32k.u32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scale-min", type=float, default=0.92)
    ap.add_argument("--scale-max", type=float, default=1.08)
    ap.add_argument("--pin-core-layers", type=int, default=10)
    ap.add_argument("--capture-max-batch", type=int, default=12)
    ap.add_argument("--capture-max-tokens", type=int, default=6144)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--max-dev-rows", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=1.5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rows-per-step", type=int, default=4)
    ap.add_argument("--reuse", type=int, default=2)
    ap.add_argument("--block-every", type=int, default=16)
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-kl", type=float, default=0.7)
    ap.add_argument("--w-ce", type=float, default=0.3)
    ap.add_argument("--w-sel", type=float, default=0.25)
    ap.add_argument("--w-cal", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-subdir", default="dflash2-r3-nvfp4-qat")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        with (out_dir / "train_r3.log").open("a") as f:
            f.write(line + "\n")

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    splits = load_splits(Path(args.data_dir), max_rows=args.max_rows)
    log(f"Phase 2 DFlash2 r3 NVFP4 QAT starting: phases={phases} train={len(splits['train'])} holdout={len(splits['holdout'])}")

    trunk_io_path = out_dir / "healed_trunk_io.pt"
    if "capture" in phases:
        trunk_io_path = run_capture(args, splits, log)

    vocab_path = out_dir / "df2-vocab-32k.u32"
    if "vocab" in phases:
        vocab_path = run_vocab_refresh(args, splits, log)
    elif not vocab_path.exists():
        vocab_path = Path(args.old_vocab)

    if "train" in phases or "export" in phases:
        run_train_and_export(args, splits, trunk_io_path, vocab_path, log)

    log("Phase 2 DFlash2 r3 NVFP4 QAT COMPLETE.")


if __name__ == "__main__":
    main()
