# Method: Building `Inkling-2-Mini-EXL3` V2 (`2.67 bpw`, `10.08 GB` All-In Pack)

This document explains every step of the V2 recipe that turns `thinkingmachines/Inkling-2-Mini` (`1fb4134b`) and `incoai/Inkling-2-Mini-DFlash2` into the `10.08 GB` (`9.39 GiB`) all-in checkpoints at **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** and **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)**, along with the design reasons and fail-closed gates at each stage.

---

## Core Design Principles

1. **Prove the measuring stick first.** Before scoring any quantized build, run two controls on the float64 evaluator: an exact lossless unpack (`KL = 0.0000`, `100.00%` top-1) and a deliberately noised copy. Calibration data and evaluation data are strictly disjoint with recorded SHA-256 and 64-token n-gram overlap checks.
2. **Reinvest zero-bandwidth bytes into decode-critical experts.** Embeddings (table lookup), vision encoder linears (one-shot image prefill), and DFlash2 candidate-selector codebooks sit off the per-token decode bandwidth roofline. Compressing those three components frees `531.7 MB` with zero decode latency penalty, paying for `K=3` on all 12 non-looped `down_proj` layers (`+509.6 MB`) while shrinking total disk size from `10.10 GB` (V1) to `10.08 GB` (V2).
3. **Co-design the quantization schedule with the Metal kernels.** Every structural invariant (`9,216/9,216` single-codebook `mcg`, uniform integer `K` per `(layer, projection)` unit, `24/24` shared `gate_proj.suh` and `up_proj.suh`, exact `128x128` OCP Block-FP8 dense/unembed) is verified automatically before shipping.
4. **Gate every post-quantization step on real re-baked bytes.** KL healing and `DFlash2 r4` QAT are never accepted from fake-quantized training metrics alone; every candidate is re-baked into actual on-disk OCP FP8, `EXL3-K4`, FP16 `suh`/`svh`, and ModelOpt `NVFP4-4/6` bytes and re-scored end-to-end.

---

## Stage 1: Pin the Source & Verify Lossless Unpack

```bash
python scripts/01_build_data.py --model-dir ./work/Inkling-2-Mini --out-dir ./work/data
python scripts/02_check_unpack.py --model-dir ./work/Inkling-2-Mini --out ./work/unpack-check.json
```

`thinkingmachines/Inkling-2-Mini` distributes routed MoE experts packed as NVFP4 (layers `0-19`) and MXFP8 (layers `20-23`). Because every downstream KL number measures divergence from this source checkpoint, `02_check_unpack.py` decodes sampled expert matrices through two independent decoders (MLX runtime `QuantizedSwitchLinear` and a pure-NumPy reference unpacker) and requires bit-identical float32 values (`0` mismatched bits across layers `{0, 10, 19, 20, 23}` and experts `{0, 63, 127}`).

---

## Stage 2: Loop-Visit-Aware Hessians & V2 `2.67 bpw` Bit Allocation

```bash
python scripts/03_capture_hessians.py \
  --model-dir ./work/Inkling-2-Mini \
  --data ./work/data/calib \
  --out ./work/hessians/inkling2-layerwise.npz
```

### Why loop-aware Hessians and `down_proj` priority matter

Inkling-2-Mini uses a looped transformer architecture (`inkling2_loop`): 24 physical layers execute 48 layer applications per token because core layers `L06-L17` run three passes (`visits = 3`), while outer layers `L00-L05` and `L18-L23` run once (`visits = 1`). `03_capture_hessians.py` accumulates `H = X^T X` online across all 48 visits so core-layer curvature reflects all three passes, with separate `H_in` (router input shared by `gate_proj` and `up_proj`) and `H_dn` (post-SwiGLU activations feeding `down_proj`).

Under our RMSNorm-invariant damage model:

```text
W(L, p) = visits(L) * rel_rms_k4(p)^2 * (sse_k4_per_visit(L, p) / median_sse(p))^0.05
```

`down_proj` carries `2.30x` higher squared sensitivity (`rel_rms_k4 = 0.0663` vs `0.0437` for `gate_proj`/`up_proj`), making the 12 non-looped `down_proj` layers (`L00-L05`, `L18-L23`) the highest-leverage quality upgrade once zero-BW budget is freed.

Two hardware/codebook facts lock the schedule to **100% single-codebook `mcg` integer-K**:

1. **`mcg` vs `mul1` distortion:** Direct EXL3 encode probes show `mul1` incurs `+15.7%` to `+33.0%` higher squared RMS error than `mcg` at equal integer `K`, and half-integer `K` (`2.5`, `3.5`) requires `mul1`.
2. **TensorFold fast kernels:** Register-resident codebook decoding requires one codebook across all `9,216` expert modules, and fast integer-K decode loops (`halves = 4, 6, 8`) require uniform integer `K` inside each `(layer, projection)` unit.

### Exact Shipped V2 Bit Schedule (`configs/alloc-mcg-2.67bpw-v2-perproj.json`)

Upgrading all 12 non-looped `down_proj` layers (`1,536` matrices) from `K=2` to `K=3` produces **`2.67 bpw` effective** (`2.6389` nominal trellis `mean_K` + `suh`/`svh`/marker overhead), `8.14 GB` (`7.58 GiB`, `8,136,903,976` B across 24 shards), with `0` mixed-codebook or mixed-K units:

| Layer Range | Visits / Token | `gate_proj` | `up_proj` | `down_proj` | Expert Matrices |
|---|---:|---:|---:|---:|---:|
| `L00-L05` (outer entry) | `1` | `K=2` | `K=2` | **`K=3`** | `1,536` at `K=2`, `768` at `K=3` |
| `L06` (loop core entry) | `3` | `K=2` | `K=2` | **`K=3`** | `256` at `K=2`, `128` at `K=3` |
| `L07-L17` (loop core) | `3` | **`K=3`** | **`K=3`** | **`K=3`** | `4,224` at `K=3` |
| `L18-L23` (outer exit) | `1` | `K=2` | `K=2` | **`K=3`** | `1,536` at `K=2`, `768` at `K=3` |
| **Total (24 layers)** | **48 visits** | **mean `2.46`** | **mean `2.46`** | **mean `3.00`** | **`3,328` `K=2` + `5,888` `K=3` = `9,216` `mcg`** |

---

## Stage 3: EXL3 Trellis Quantization

Quantize from scratch with `configs/alloc-mcg-2.67bpw-v2-perproj.json`:

```bash
python scripts/05_quantize_exl3.py \
  --model-dir ./work/Inkling-2-Mini \
  --hessians ./work/hessians/inkling2-layerwise.npz \
  --k-map configs/alloc-mcg-2.67bpw-v2-perproj.json \
  --codebook mcg \
  --pack-dir ./work/packs/inkling2-exl3-v2-raw
```

Or upgrade an existing V1 `2.50 bpw` pack incrementally by re-quantizing only the 12 non-looped `down_proj` units while keeping `gate_proj`/`up_proj` and `24/24` shared `suh` untouched:

```bash
python scripts/05b_upgrade_nl_down_proj_k3.py \
  --model-dir ./work/Inkling-2-Mini \
  --base-2p50-pack ./work/packs/inkling2-exl3-v1-raw \
  --hessians ./work/hessians/inkling2-layerwise.npz \
  --out-exl3-dir ./work/packs/inkling2-exl3-v2-raw
```

For each `(layer, projection)`, `convert_inkling2.py` stacks all 128 experts into `[in_features, 128 * out_features]`, applies joint Hadamard regularization (`regularize_public_weight`) to derive a shared input scale/sign vector `suh` and per-expert output scales `svh`, searches global scale (`g_scale_gss`), maps the public Hessian into the Hadamard domain (`H_inner = F * diag(suh) * H_pub * diag(suh) * F`), computes block-LDL factors, and runs Metal LDLQ trellis search (`buf=256`, `fb=128`) with the `mcg` codebook (`0xCBAC1FED`).

---

## Stage 4: Exact `128x128` Block-FP8 Dense & V2 Zero-BW Reallocation (`-531.7 MB`)

```bash
python scripts/07_bake_design_b.py \
  --exl3-pack ./work/packs/inkling2-exl3-v2-raw \
  --bf16-model ./work/Inkling-2-Mini \
  --dflash2-src ./work/dflash2-r4 \
  --dflash2-vocab ./work/dflash2-r4/df2-vocab-32k.u32 \
  --out-dir ./work/packs/v2-preheal

python scripts/07b_bake_v2_zero_bw.py \
  --pack-dir ./work/packs/v2-preheal \
  --use-viterbi-gpu
```

### Phase A Zero-BW Fidelity Gate Results

Before committing V2's format, every zero-bandwidth compression choice was isolated on the V1 baseline (`std6 KLD = 0.059050`) and verified against TensorFold's Zig decoders (`0` differing bits across all cross-language contract fixtures):

1. **Token embeddings (`model.llm.embed`, `[201024, 2304]`): `EXL3-K4 mcg` selected (`-245.6 MB`).**
   - `EXL3-K4 mcg` (row-local FWHT-128, Metal Viterbi + GSS scalar folded into `svh`): **`23.44 dB` SQNR**, `delta_kl = +0.000762` (under the `+0.0010` gate), saving **`245.6 MB`** (`245,647,004` B).
   - Rejected alternative `NVFP4-4/6` embed: `21.24 dB` SQNR, `delta_kl = +0.001275` (exceeded the `+0.0010` gate) and saved `28.5 MB` less (`217.1 MB`).
2. **Dense LLM attention & `unembed` (`145` modules): Exact `128x128` OCP E4M3FN Block-FP8 kept untouched.**
   - All `24 x 6` attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `wo_ud`) and `model.llm.unembed.weight` remain exact `128x128` Block-FP8 (`weight_scale_inv` F32) for native Metal 4 NAX execution with FP32 accumulation. The `500` norms, routers, convs, attention sinks, loop controllers, and biases stay untouched BF16/FP32.
3. **Vision encoder (`dense-00002.safetensors`): All `140` vision linears converted to `NVFP4-4/6` (`-138.1 MB`).**
   - Four-Over-Six adaptive block scaling (`group = 16`, picking per-block max code `6.0` vs `4.0` to minimize block MSE) achieved `>= 21.16 dB` SQNR across all `140` vision projections (`text_delta_kl = 0.0`, live Metal `--vision` smoke `PASS`), shrinking `dense-00002.safetensors` from `321.0 MB` to `182.9 MB` (`-138.1 MB`).
4. **DFlash2 candidate-selector codebooks: `NVFP4-4/6` selected (`-148.0 MB`), conv projections kept BF16.**
   - 6-way holdout isolation across `1,892` blocks showed `NVFP4-4/6` codebooks (`21.21 / 21.19 dB` SQNR) slightly *outperformed* BF16 (`3.8108 -> 3.8203 tok/rnd`, `+0.0095`, `agentic-long 3.8028 -> 3.8160`), whereas quantizing the 10 `*_conv.kernel_projection.weight` tensors to NVFP4 lost `-0.0539 tok/rnd` (`3.8108 -> 3.7569`). Therefore V2 quantizes the `37` main linears and `2` codebooks to `NVFP4-4/6` while keeping all `10` conv kernel projections in BF16, shrinking `dflash2/model.safetensors` from `445.7 MB` (`r3`) to **`297.7 MB` (`r4`)**.

---

## Stage 5: Mixed-Length (`1K/4K/8K`) KL Healing & `24/24` Shared Rotation Scales

V1 healing trained strictly on `1,024`-token sequences (never crossing the `1,024`-token sliding-window attention boundary), leaving long-context agentic sequences (`16K-32K`) at `0.1877` KLD. V2 replaces that with a mixed-length curriculum:

1. **Zero-overlap 11-domain mixed-length curriculum:** 65% `1,024`-token 6-domain rows (`chat`, `code`, `tools`, `wiki`, `multilingual`, `self`) + 35% `4,096`/`8,192`-token multi-turn agentic, multi-file diff, tool-calling, and research trajectories (`1,438,720` train tokens + `79,872` val tokens). Every row is checked against all evaluation sets by exact SHA-256 and 64-token n-gram fingerprinting (`zero_eval_overlap_verified = true`).
2. **Equal-token-budget KL distillation:** Teacher logits (top-64 CSR cache from official `thinkingmachines/Inkling-2-Mini` BF16) guide straight-through `128x128` Block-FP8 QAT on all `145` dense LLM projections, the `500` BF16/FP32 parameters, and FP16 EXL3 `suh`/`svh` scales (`step_tokens = 16,384`, `lr = 1.5e-5`, `lr_scale = 6e-4`, `anchor_wd = 4.0`, `50` steps max, best step `40` selected at val pooled KL `0.02943 -> 0.02410`). All `9,216` EXL3 expert trellis codes and `EXL3-K4` embeddings stay frozen and byte-verbatim.
3. **`24/24` shared `suh` hoist verification:** Per-layer FP32->FP16 mean regularization of `gate_proj.suh` and `up_proj.suh` across all 128 experts (`scripts/06_patch_healed_and_hoist_suh.py --hoist-suh-mean`) guarantees all `24/24` layers keep single-rotation input hoisting in Metal.

### Verified V1 -> V2 Progression (Float64 vs Official `thinkingmachines/Inkling-2-Mini`)

| Build | Footprint | Shared `suh` | Std 6-Domain (`98K`) KLD / Top-1 / Top-5 | Agentic `131K` KLD / Top-1 | Full 8-Domain (`229K`) KLD / Top-1 |
|---|---:|---:|---:|---:|---:|
| V1 Pre-heal (`2.49 bpw`) | `10.10 GB` | `24/24` | `0.0698` / `91.92%` / `99.41%` | `0.1528` / `92.70%` | `0.1172` / `92.36%` |
| V1 Shipped (`2.49 bpw`, `1K` heal) | `10.10 GB` | `24/24` | `0.0591` / `92.58%` / `99.49%` | `0.1508` / `92.82%` | `0.1115` / `92.71%` |
| **V2 Shipped (`2.67 bpw`, `1K/4K/8K` heal)** | **`10.08 GB`** | **`24/24`** | **`0.0520` / `93.42%` / `99.52%`** | **`0.1413` / `93.30%`** | **`0.1031` / `93.35%`** |

---

## Stage 6: Student-Aligned `NVFP4-4/6` `DFlash2 r4` Drafter (`297.7 MB`)

Because the main trunk is verified losslessly during speculative decoding, a better drafter produces **pure speed gains with bit-identical greedy and keyed-Gumbel sampled output**:

1. **Exact V2-trunk tap capture:** Captures hidden taps `{5, 23, 41, 48}`, argmax tokens, and top-32 logits directly from the healed V2 Base trunk (including decoded `EXL3-K4` embeddings and healed `128x128` Block-FP8 `unembed`) across short and long-context agentic traces.
2. **`NVFP4-4/6` QAT + calibration (`L_cal`):** Warm-starts from `r3` and trains for 2 epochs (`lr = 1.5e-5`, EMA `0.999`, `ctx_drop = 0.10`) with straight-through `NVFP4-4/6` fake quantization on all `37` main linears and the `2` candidate-selector codebooks, keeping the `10` conv kernel projections BF16, optimizing:
   ```text
   L = sum_k 0.85^(k-1) * (0.7 * KL(p_v2^(32) || q) + 0.3 * CE(y*_v2, q))
       + 0.25 * L_sel + 0.10 * L_cal
   ```
3. **Verified holdout (`1,799` blocks, `ep2.0-ema` selected):**
   - Baked `NVFP4-4/6` acceptance: **`3.79 tok/rnd`** (`3.7899`, up from `3.7638` init; **`4.93 tok/rnd`** Code, **`3.81 tok/rnd`** agentic-long, `3.13` prose, `2.90` chat), with calibration ECE improved from **`0.0486 -> 0.0343`**.
   - On-disk size: **`297.7 MB`** (`297,696,844` B `model.safetensors`, `284.0 MiB` total with `df2-vocab-32k.u32`), saving **`148.0 MB`** vs `r3`.

---

## Stage 7: Final Verification & Float64 Evaluation

```bash
python scripts/11_verify_pack.py \
  --pack-dir ./work/packs/Inkling-2-Mini-EXL3 --v2 --require-shared-suh

python scripts/09_eval_float64_kl.py \
  --reference ./work/Inkling-2-Mini \
  --candidate ./work/packs/Inkling-2-Mini-EXL3 \
  --candidate-kind design-b \
  --data ./work/data/eval \
  --student-id Inkling-2-Mini-EXL3-V2 \
  --out ./work/results/eval-std6-v2-float64.json
```

`11_verify_pack.py --v2 --require-shared-suh` verifies all `24` EXL3 shards, `9,216/9,216` single-codebook `mcg` modules, `{2: 3328, 3: 5888}` V2 K histogram, `24/24` shared `gate_proj.suh` & `up_proj.suh`, `145` exact `128x128` Block-FP8 LLM modules + `EXL3-K4 mcg` embeddings (`[12564, 144, 64]`), `140` `NVFP4-4/6` vision linears, `mtp.safetensors` removal, complete `dflash2/` `NVFP4-4/6` + `df2-vocab-32k.u32` sidecar, and zero leaked local paths in `checkpoint.json`.

---

## Stage 8 (Derivative): V2 Liberated (`grant-ai/Inkling-2-Mini-EXL3-Liberated`)

Built directly on top of V2 Base using **[Blackfrost-AI's Ablagent](https://github.com/Blackfrost-AI/Ablagent)** DWM methodology extended to end-state EXL3 + `128x128` Block-FP8 weights ([`grantoverton/Ablagent` (`feat/exl3-blockfp8-inkling2`)](https://github.com/grantoverton/Ablagent/tree/feat/exl3-blockfp8-inkling2)):

1. **Stage 1 (Surgical End-State DWM, `alpha = 2.5`):** Applies per-pass consensus column orthogonalization (`v1_corpus_hard32`, unmodified `s2_direction_battery`, sequential operator) strictly to the 10 `layers.{9..18}.attn.wo_ud.weight` `128x128` Block-FP8 matrices in `dense-00001.safetensors`.
2. **Stage 2 (Refusal-Subspace-Protected Mixed-Length KL Healing):** Heals Block-FP8 dense weights and EXL3 scales against [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) BF16 on the `1K/4K/8K` curriculum while projecting every gradient step on `layers.{9..18}.attn.wo_ud` orthogonal to the refusal subspace (ranks `6` on `L9..17`, `2` on `L18`; verified max refusal-subspace projection drift `2.58e-9`; best step `3` selected).
3. **Byte-identical core & drafter:** All `9,216` EXL3 expert trellis codes, `24/24` shared `suh`, `EXL3-K4` embeddings, `140` `NVFP4-4/6` vision linears, and the bundled `297.7 MB` `NVFP4-4/6` `DFlash2 r4` drafter remain byte-identical to V2 Base. Primary KLD vs `Blackfrost-AI/Inkling-2-Mini-Derisked` drops `-16.6%` vs V1 Liberated (`0.0639 -> 0.0532`, Top-1 `92.75%`, Top-5 `99.60%`).

---

## What We Kept vs. What We Tried and Rejected (Quantization, Healing & Drafter)

| Decision Area | Kept (Shipped in V2 `10.08 GB` Pack) | Tested & Rejected (With Measured Reason) |
|---|---|---|
| **EXL3 bit allocation** | `2.67 bpw` all-`mcg`: all 24 `down_proj` layers + looped `L07-L17` `gate`/`up` at `K=3` (`5,888 K=3`, `3,328 K=2`) | V1 `2.49 bpw` (`L00-05`, `L18-23` `down_proj` at `K=2`), legacy raw Hessian trace (`LOOCV R^2 = 0.645`), and mixed `mcg`/`mul1` codebooks |
| **Token embedding compression** | Row-local `EXL3-K4 mcg` (`23.44 dB` SQNR, `delta_kl = +0.000762`, saving `245.6 MB`) | `NVFP4-4/6` embed (`21.24 dB` SQNR, `delta_kl = +0.001275` failed `+0.0010` gate and saved `28.5 MB` less); V1 `1x128` FP8 embed (used `245.6 MB` better spent on `down_proj`) |
| **Vision encoder compression** | `140` `NVFP4-4/6` vision linears (`>= 21.16 dB` SQNR, `text_delta_kl = 0.0`, saving `138.1 MB`) | V1 `128x128` Block-FP8 vision (`321.0 MB`, `138.1 MB` larger with no live vision benefit) |
| **Dense LLM & `unembed`** | Exact `128x128` OCP E4M3FN Block-FP8 (`145` linears, native Metal 4 NAX execution) | Lossy runtime dense Q8 conversion or BF16 expansion |
| **KL healing curriculum** | Mixed-length `1K/4K/8K` 11-domain curriculum (65% `1K` + 35% `4K/8K`, equal-token `16K` steps, `-11.9%` std6 / `-6.2%` agentic 131K KLD) | V1 `1K`-only healing (never crossed the `1,024`-token SWA window, leaving `16K-32K` agentic KLD higher) |
| **DFlash2 `r4` quantization** | `37` `NVFP4-4/6` linears + `2` `NVFP4-4/6` codebooks (`21.21 / 21.19 dB` SQNR, `297.7 MB`, saving `148.0 MB`), `10` conv projections kept BF16 | Quantizing `10` `conv.kernel_projection` weights to `NVFP4-4/6` (dropped `-0.0539 tok/rnd` in Phase A 6-way isolation); `636 MiB` `mtp.safetensors` |

For the inference-engine side of this ledger (including Metal 4 NAX Block-FP8 kernels, PR `#5610` + `#5791` 0-ULP speedups, and dropped levers), see [docs/ENGINE-OPTIMIZATION.md](ENGINE-OPTIMIZATION.md).
