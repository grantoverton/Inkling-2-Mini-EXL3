# Method: Building `Inkling-2-Mini-EXL3` (`2.49 bpw` All-In Pack)

This document explains every step of the recipe that turns `thinkingmachines/Inkling-2-Mini` (`1fb4134b`) and `incoai/Inkling-2-Mini-DFlash2` into the `9.41 GiB` (`10.10 GB`) all-in checkpoint at [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3), along with the design reasons and verification gates at each stage.

---

## Core Design Principles

1. **Prove the measuring stick first.** Before scoring any quantized build, run two controls on the float64 evaluator: an exact lossless unpack (`KL = 0.0000`, `100.00%` top-1) and a deliberately noised copy. Calibration data and evaluation data are strictly disjoint with recorded SHA-256 manifests.
2. **Co-design the quantization schedule with the Metal kernels.** A bit allocation that looks fractionally better in offline MSE can lose double-digit serving throughput if it forces mixed-codebook LUT lookups or disables input rotation hoisting. Every structural invariant below is checked automatically before shipping.
3. **Gate every post-quantization step on real re-baked weights.** KL healing and DFlash2 QAT are never accepted from fake-quantized training metrics alone; the candidate is re-baked into actual on-disk OCP FP8, FP16 `suh`/`svh`, and ModelOpt NVFP4 bytes and re-scored end-to-end.

---

## Stage 1 — Pin the Source & Verify Lossless Unpack

```bash
python scripts/01_build_data.py --model-dir ./work/Inkling-2-Mini --out-dir ./work/data
python scripts/02_check_unpack.py --model-dir ./work/Inkling-2-Mini --out ./work/unpack-check.json
```

`thinkingmachines/Inkling-2-Mini` distributes routed MoE experts packed as NVFP4 (layers `0–19`) and MXFP8 (layers `20–23`). Because every downstream KL number measures divergence from this source checkpoint, `02_check_unpack.py` decodes sampled expert matrices through two independent decoders (MLX runtime `QuantizedSwitchLinear` and a pure-NumPy reference unpacker) and requires bit-identical float32 values (`0` mismatched bits across layers `{0, 10, 19, 20, 23}` and experts `{0, 63, 127}`).

---

## Stage 2 — Loop-Visit-Aware Hessians & Per-Projection Bit Allocation

```bash
python scripts/03_capture_hessians.py \
  --model-dir ./work/Inkling-2-Mini \
  --data ./work/data/calib \
  --out ./work/hessians/inkling2-layerwise.npz

python scripts/04_sensitivity_alloc.py \
  --target-bpw 2.50 \
  --codebook mcg \
  --out ./work/alloc-mcg-2.50bpw-perproj.json
```

### Why loop-aware Hessians matter

Inkling-2-Mini uses a looped transformer architecture (`inkling2_loop`): 24 physical layers execute 48 layer applications per token because core layers `L06–L17` run three passes (`visits = 3`), while outer layers `L00–L05` and `L18–L23` run once (`visits = 1`). `03_capture_hessians.py` accumulates `H = X^T X` online across all 48 visits so core-layer curvature reflects all three passes, with separate `H_in` (router input shared by `gate_proj` and `up_proj`) and `H_dn` (post-SwiGLU activations feeding `down_proj`).

### RMSNorm-invariant damage model & single-codebook `mcg` rule

Early per-layer allocations using raw unnormalized Hessian trace (`visits * proxy_sse`) over-weighted layers with large activation scales and lost equal-bpw A/B tests against uniform packs (`R^2 = 0.769`, `LOOCV R^2 = 0.645` across 9 measured packs). Because RMSNorm makes downstream sensitivity invariant to layer input scale, replacing raw trace with an RMSNorm-invariant score:

```text
W(L, p) = visits(L) * rel_rms_k4(p)^2 * (sse_k4_per_visit(L, p) / median_sse(p))^0.05
```

where `rel_rms_k4` is `0.0437` for `gate_proj`/`up_proj` and `0.0663` for `down_proj` (`2.30x` squared weight on `down_proj`), raised cross-pack correlation to `R^2 = 0.9939` (`LOOCV R^2 = 0.9900`, `6/6` exact pairwise rankings).

Two hardware/codebook facts lock the schedule to **100% single-codebook `mcg` integer-K**:

1. **`mcg` vs `mul1` distortion:** Direct EXL3 encode probes show `mul1` incurs `+15.7%` to `+33.0%` higher squared RMS error than `mcg` at equal integer `K`, and half-integer `K` (`2.5`, `3.5`) requires `mul1`.
2. **TensorFold fast kernels:** Register-resident codebook decoding (`TF_INK_UNITS_CONST_CB=1`) requires one codebook across all `9,216` expert modules, and fast integer-K decode loops (`halves = 4, 6, 8`) require uniform integer `K` inside each `(layer, projection)` unit.

### Exact Shipped Bit Schedule (`configs/alloc-mcg-2.50bpw-perproj.json`)

Greedy allocation under the `2.50 bpw` budget produces **`2.4931 bpw` measured** (`mean_K = 2.4722` + `0.0208` `suh`/`svh`/marker overhead), `7.17 GiB` (`7,627,119,784` bytes), with `0` mixed-codebook or mixed-K units:

| Layer Range | Visits / Token | `gate_proj` | `up_proj` | `down_proj` | Expert Matrices |
|---|---:|---:|---:|---:|---:|
| `L00–L05` (outer entry) | `1` | `K=2` | `K=2` | `K=2` | `2,304` at `K=2` |
| `L06` (loop core entry) | `3` | `K=2` | `K=2` | `K=3` | `256` at `K=2`, `128` at `K=3` |
| `L07–L17` (loop core) | `3` | `K=3` | `K=3` | `K=3` | `4,224` at `K=3` |
| `L18–L23` (outer exit) | `1` | `K=2` | `K=2` | `K=2` | `2,304` at `K=2` |
| **Total (24 layers)** | **48 visits** | **mean `2.46`** | **mean `2.46`** | **mean `2.50`** | **`4,864` `K=2` + `4,352` `K=3` = `9,216` `mcg`** |

---

## Stage 3 — EXL3 Trellis Quantization

```bash
python scripts/05_quantize_exl3.py \
  --model-dir ./work/Inkling-2-Mini \
  --hessians ./work/hessians/inkling2-layerwise.npz \
  --k-map configs/alloc-mcg-2.50bpw-perproj.json \
  --codebook mcg \
  --pack-dir ./work/packs/inkling2-exl3-raw
```

For each `(layer, projection)`, `convert_inkling2.py` stacks all 128 experts into `[in_features, 128 * out_features]`, applies joint Hadamard regularization (`regularize_public_weight`) to derive a shared input scale/sign vector `suh` and per-expert output scales `svh`, searches global scale (`g_scale_gss`), maps the public Hessian into the Hadamard domain (`H_inner = F * diag(suh) * H_pub * diag(suh) * F`), computes block-LDL factors, and runs Metal LDLQ trellis search (`buf=256`, `fb=128`) with the `mcg` codebook (`0xCBAC1FED`). Every layer is decode-checked against the unpacked BF16 matrices before writing `exl3-layer-{00..23}.safetensors`.

---

## Stage 4 — Block-FP8 Dense Baking (Stage 2 Design B)

```bash
python scripts/07_bake_design_b.py \
  --exl3-pack ./work/packs/inkling2-exl3-raw \
  --bf16-model ./work/Inkling-2-Mini \
  --dflash2-src ./work/dflash2-r3 \
  --dflash2-vocab ./work/dflash2-r3/df2-vocab-32k.u32 \
  --out-dir ./work/packs/stage2-preheal
```

Leaving all dense weights in BF16 costs `3.77 GB` on disk and forces `~2.06 GiB` of redundant staging RAM at load time. Stage 2 Design B quantizes dense linears directly to OCP FP8 E4M3FN (`max_val = 448.0`, ties-to-even, zero NaN codes) with float32 `weight_scale_inv`:

- **Token embeddings (`model.llm.embed.weight`, `[201024, 2304]`):** **`1×128` row-wise FP8 E4M3FN** (`weight_scale_inv [201024, 18]`). Row-wise scaling isolates high-magnitude outlier tokens (`max_abs` up to `12.44`) so they never crush quantization dynamic range in neighboring vocabulary rows.
- **Dense LLM & vision linears (`145` LLM + `140` vision = `285` modules):** **`128×128` Block-FP8 E4M3FN** covering all `24×6` attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `wo_ud`), `model.llm.unembed.weight`, and `140` vision backbone linears.
- **Kept untouched BF16/FP32 (`500` LLM tensors + vision non-linears):** RMSNorm weights, MoE routers (`mlp.gate.weight`/`.bias`), attention sink projections, short convolutions, loop gate controllers, `attn_res` queries, biases, `patch_embedding`, and `position_embedding`.
- **Byte savings:** `3.772 GB` BF16 dense weights compress to `1.901 GB` FP8 + scales (`-1.871 GB` on disk, `-2.06 GiB` live RAM vs BF16 dense staging in TensorFold).

---

## Stage 5 — End-to-End KL Healing & 24/24 Shared Rotation Scales (`suh` Mean Hoist)

### Two-stage Block-FP8 QAT + EXL3 scale distillation (`v5 step_30`)

To recover quantization loss without adding a single byte or altering any Metal kernel:

1. **Teacher logit cache (Phase 1A):** Run the official BF16 teacher over `3.27M` zero-overlap mixed-domain prediction tokens (chat, code, tools, wiki, prose, and long-horizon agentic trajectories) and cache top-K teacher logits.
2. **Global-shuffle KL distillation (Phase 1B):** Keep all `7.17 GiB` of EXL3 trellis codes **frozen**, and jointly optimize:
   - All `146` FP8 LLM dense projections via straight-through estimators (`FP8QATLinear` / `FP8QATEmbedding`) matching exact `1×128` / `128×128` OCP E4M3FN rounding.
   - The `500` BF16/FP32 dense parameters (norms, routers, loop controllers, `attn_res` queries, convs).
   - All `18,432` FP16 EXL3 `suh`/`svh` scale vectors with decoupled L2 anchoring (`anchor_wd = 5.0`) and cosine LR decay.
3. **Checkpoint selection on real re-baked Stage 2 packs:** Evaluated `v4 step_15` (`0.0637` std6 KL), `v5 step_15` (`0.0615`), `v5 step_30` (`0.0594`), `v5 step_45` (`0.0601`), and `v5 step_60` (`0.0597`), locking **`v5 step_30`**.

### Per-layer `suh` mean hoist (`24/24` shared rotation scales)

```bash
python scripts/06_patch_healed_and_hoist_suh.py \
  --base-pack ./work/packs/stage2-preheal \
  --healed-dense ./work/healing/best_healed_dense.safetensors \
  --healed-scales ./work/healing/best_healed_exl3_scales.safetensors \
  --hoist-suh-mean \
  --out-pack ./work/packs/Inkling-2-Mini-EXL3
```

In TensorFold, `TF_EXL3_ROT_HOIST=1` (and `TF_INK_EXL3_ROT_ROW=1`) hoists the Hadamard input rotation of the shared hidden state `x` **once per projection** (`gate_proj` and `up_proj`) rather than 8 times per token (once per active routed expert). That fast path requires all 128 experts inside a layer's `gate_proj` to share one exact FP16 `suh` vector, and all 128 experts in `up_proj` to share one exact FP16 `suh` vector.

During unconstrained KL healing, each expert's `suh` drifts slightly, breaking exact equality (`0/24` layers eligible for hoist). `06_patch_healed_and_hoist_suh.py --hoist-suh-mean` averages the 128 healed `gate_proj.suh` vectors and (separately) the 128 healed `up_proj.suh` vectors in FP32 per layer and writes the mean back in FP16 to all 128 experts, while keeping `down_proj.suh` per-expert (where rotation is fused inside SwiGLU+rot).

Verified impact on real on-disk packs (Float64 Teacher-Forced KL Evaluation):

| Pack Variant | Shared `suh` Hoist | Std 6-Domain (`48×2K`) KL / p99 / Top-1 / Top-5 / PPL | Combined 8-Domain (`229K` tok) KL / Top-1 / PPL |
|---|---:|---:|---:|
| Pre-heal Stage 2 (`2.49 bpw`) | `24/24` | `0.0698` / `0.952` / `91.92%` / `99.41%` / `4.859` | `0.1172` / `92.36%` / `3.538` |
| Healed `v5 step_30` (unhoisted) | `0/24` | `0.0594` / `0.832` / `92.57%` / `99.45%` / `4.750` | `0.1089` / `92.84%` / `3.386` |
| **Healed `v5 step_30` + `suh` mean hoist (shipped)** | **`24/24`** | **`0.0590` / `0.809` / `92.58%` / `99.49%` / `4.764`** | **`0.1115` / `92.71%` / `3.393`** |

Restoring `24/24` shared rotation scales actually *improved* standard 6-domain KL (`0.0594 -> 0.0590`), KL p99 (`0.832 -> 0.809`), top-1 (`92.57% -> 92.58%`), and top-5 (`99.45% -> 99.49%`) while keeping full Metal rotate-hoist throughput.

---

## Stage 6 — Bundled NVFP4 DFlash2 `r3` QAT + `L_cal` + 32K Shortlist Refresh

```bash
python scripts/08_train_dflash2_r3_qat.py \
  --official-dir ./work/Inkling-2-Mini \
  --pack-dir ./work/packs/stage2-preheal \
  --healed-dense ./work/healing/best_healed_dense.safetensors \
  --healed-scales ./work/healing/best_healed_exl3_scales.safetensors \
  --init-dir ./work/Inkling-2-Mini-DFlash2 \
  --data-dir ./work/data/dflash2 \
  --out-dir ./work/dflash2-r3
```

Because the main trunk is verified losslessly during speculative decoding, a better drafter produces **pure speed gains with bit-identical greedy output**:

1. **Exact healed-trunk tap capture:** Captures hidden taps `{5, 23, 41, 48}`, argmax tokens, and top-32 teacher logits directly from the exact healed Stage 2 trunk (`3,391` train rows + `44` held-out rows across code, prose, chat, and agentic-long).
2. **32K shortlist refresh (`df2-vocab-32k.u32`):** Rebuilds the `32,768`-token draft head shortlist (`131,072` bytes) from the healed trunk's `3.3M` predictions while preserving raw byte tokens `0..255` and control tokens `199990..200057`. Holdout top-1 coverage rose from **`97.18% -> 99.31%`** (`+2.13 pp`), and holdout top-8 coverage rose from **`95.69% -> 98.72%`** (`sha256: 08a784fe...`).
3. **ModelOpt NVFP4 straight-through QAT + calibration (`L_cal`):** Fine-tunes `incoai/Inkling-2-Mini-DFlash2` with exact ModelOpt NVFP4 fake-quantization (`group=16`, E2M1 nibbles + E4M3FN local scales + F32 global scale, bit-exact to `07_bake_design_b.py`) on all `37` `div128` linear projections, optimizing:
   ```text
   L = sum_k 0.85^(k-1) * (0.7 * KL(p_healed^(32) || q) + 0.3 * CE(y*_healed, q))
       + 0.25 * L_sel + 0.10 * L_cal
   ```
   Checkpoints are selected strictly on dev under the exact **Hard Served Q4 path** (Hard NVFP4 -> affine Q4/64 body + 32K Q4/64 head, matching `TF_INK_DF2_Q4=1 TF_INK_DF2_Q4_HEAD=1`).
4. **Verified holdout (`1,555` blocks, `ep1-ema`):**
   - Hard NVFP4 acceptance: **`3.6122 -> 3.6412` tok/round** (`Code: 4.951 -> 5.012`, `agentic-long: 3.502 -> 3.527`, `chat: 2.869 -> 2.914`), `ece < 0.9` improved **`0.3920 -> 0.3548`**.
   - Hard Served Q4 acceptance: **`3.5415 -> 3.5537` tok/round** (`Code: 4.853 -> 4.910`, `agentic-long: 3.458 -> 3.474`), `ece < 0.9` improved **`0.3912 -> 0.3634`**.
5. **NVFP4 baking:** `07_bake_design_b.py` packs the `37` linear weights to standard ModelOpt NVFP4 (`213.0 MB`), keeps `44` conv/norm/codebook tensors in BF16, bundles `df2-vocab-32k.u32` inside `dflash2/` (`425 MiB` total), and drops `mtp.safetensors`.

---

## Stage 7 — Final Verification & Float64 Evaluation

```bash
python scripts/11_verify_pack.py \
  --pack-dir ./work/packs/Inkling-2-Mini-EXL3 --design-b --require-shared-suh

python scripts/09_eval_float64_kl.py \
  --reference ./work/Inkling-2-Mini \
  --candidate ./work/packs/Inkling-2-Mini-EXL3 \
  --candidate-kind design-b \
  --data ./work/data/eval \
  --student-id Inkling-2-Mini-EXL3 \
  --out ./work/results/eval-std6-float64.json
```

`11_verify_pack.py --design-b --require-shared-suh` verifies all `24` EXL3 shards, `9,216/9,216` single-codebook `mcg` modules, `24/24` shared `gate_proj.suh` & `up_proj.suh` vectors, `146` FP8 LLM modules (`embed` scale `[201024, 18]`), `mtp.safetensors` removal, complete `dflash2/` NVFP4 + `df2-vocab-32k.u32` sidecar, and zero leaked local paths in `checkpoint.json`.

---

## What We Kept vs. What We Tried and Rejected (Quantization, Healing & Drafter)

| Decision Area | Kept (Shipped in `9.41 GiB` Pack) | Tested & Rejected (With Measured Reason) |
|---|---|---|
| **EXL3 bit allocation** | Loop-visit-aware, RMSNorm-invariant per-`(layer, proj)` schedule (`R^2 = 0.9939`, `LOOCV R^2 = 0.9900`, `6/6` pairs exact) | Legacy raw Hessian trace (`visits * proxy_sse`): failed two equal-bpw A/Bs (`LOOCV R^2 = 0.645`) because RMSNorm cancels layer input scale variance |
| **EXL3 codebook & bit grid** | 100% single-codebook `mcg` integer-K (`4,864 K=2`, `4,352 K=3`; `72/72` fast-decode units, `CONST_CB=1`) | Mixed `mcg`/`mul1` or half-integer `mul1` (`2.5`/`3.5`): `mul1` adds `+15.7%` to `+33.0%` squared MSE over `mcg` at equal integer `K`, and mixed codebooks forfeit `+16.5%` register-resident decode speed |
| **Token embedding FP8 granularity** | `1×128` row-wise OCP FP8 E4M3FN (`scale_inv [201024, 18]`) | `128×128` block-FP8 on `model.llm.embed`: outlier token rows (`max_abs` up to `12.44`) degraded neighboring rows in the same 128-row block |
| **KL healing schedule & checkpoint** | Two-stage global-shuffle Block-FP8 STE QAT + L2-anchored EXL3 scale SFT (`v5 step_30`, `-14.9%` std6 KL, frozen trellis codes) | Training past `step_30` (`step_45` `0.0601`, `step_60` `0.0597`) showed mild 6-domain drift; closed-form `svh`-only refit was much weaker than joint FP8-QAT + scale healing |
| **Post-healing rotation scales (`suh`)** | Per-layer FP32->FP16 mean regularization of `gate_proj.suh` & `up_proj.suh` across all 128 experts (`24/24` rotate hoist restored; std6 KL `0.0594 -> 0.0590`) | Unconstrained per-expert `suh` healing (`0/24` layers eligible for `TF_EXL3_ROT_HOIST=1`, paying 8× redundant input rotations per token) |
| **Speculative drafter** | Bundled `425 MiB` ModelOpt NVFP4 DFlash2 `r3` (NVFP4 QAT + `L_cal` + refreshed 32K shortlist, `99.31%` holdout top-1, `5.01` Code tok/round) | Stock `636 MiB` `mtp.safetensors` and offline MTP refits: larger on disk, lower multi-token acceptance, and slower than block-diffusion DFlash2 |

For the inference-engine side of this ledger (including Metal kernel winners, dropped Wave 11 / Wave 12b levers, and the upstream PR train to `ashhart/TensorFold`), see [docs/ENGINE-OPTIMIZATION.md](ENGINE-OPTIMIZATION.md).
