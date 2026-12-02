# Engine Optimization & Upstream TensorFold Architecture (V2)

This document is the pruned technical companion describing how V2 **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** and **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)** execute on Apple Silicon in [TensorFold `v1.3.8+`](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8), which 0-ULP Metal kernel changes earned their place under clean A/B gating, which ideas were dropped after live testing, and how the winners map onto upstream PRs **[`#5610`](https://github.com/ashhart/TensorFold/pull/5610)** & **[`#5882`](https://github.com/ashhart/TensorFold/pull/5882)** (shipped in `v1.3.8`) and follow-ons **[`#5791`](https://github.com/ashhart/TensorFold/pull/5791)**, **[`#5897`](https://github.com/ashhart/TensorFold/pull/5897)**, and **[`#5905`](https://github.com/ashhart/TensorFold/pull/5905)** (queued for `v1.3.9`).

---

## 1. Why Pack Format and Engine Kernels Were Co-Designed

Inkling-2-Mini is an unusual target for Apple Silicon inference:

- **Looped transformer topology (`inkling2_loop`):** 24 physical layers execute 48 layer applications per token because layers `L06-L17` run three passes with shared weights. Small per-layer dispatch or synchronization overhead multiplies by 48 visits per token.
- **High-fanout sparse MoE:** Every visit routes each token to 8 of 128 experts (`2304 x 1152` `gate_proj`, `up_proj`, `down_proj`). Bandwidth on `2.67 bpw` EXL3 weights and overhead from expert gather/scatter dominate both decode and prefill.
- **Hybrid attention:** 20 sliding-window (`1024`) layers and 4 global attention layers (`24` Q heads, `8` KV heads -> GQA 3:1), plus short depthwise convolutions (`k=4`) and cross-layer attention-residual mixing (`attn_res`).

Four structural properties of the `10.08 GB` (`9.39 GiB`) V2 pack exist specifically to unlock fast Metal paths without lossy runtime hacks:

1. **100% single-codebook `mcg` EXL3 (`9,216/9,216` modules, uniform integer `K` per unit: `5,888 K=3` + `3,328 K=2`):** Enables register-resident codebook decoding and constant-shift `K=2`/`K=3` fast decode loops across all 72 expert units.
2. **`24/24` shared `gate_proj.suh` & `up_proj.suh` rotation scales:** Preserved after mixed-length KL healing via per-layer mean regularization (`scripts/06_patch_healed_and_hoist_suh.py`), allowing the input Hadamard transform to run once per projection per token instead of 8 times across active routed experts.
3. **Native exact `128x128` OCP Block-FP8 dense/unembed (`145` linears) + V2 zero-BW loaders:** Runs directly on Metal 4 NAX with FP32 accumulation (zero lossy dense Q8 conversion, zero BF16 dense staging), while decoding row-local `EXL3-K4 mcg` embeddings on lookup and dequantizing the `140` `NVFP4-4/6` vision linears on demand when `--vision` is enabled.
4. **Bundled `297.7 MB` `NVFP4-4/6` `DFlash2 r4` drafter + `32K` shortlist:** Auto-loads from `dflash2/` with zero CLI flags (`37` NVFP4 linears + `NVFP4-4/6` candidate-selector codebooks + `df2-vocab-32k.u32`).

---

## 2. Core Metal Kernel Stack (Five Pillars)

All production speedups below were gated on an isolated Apple M5 Ultra (64-core GPU, 96 GiB) using `env -i` (zero `TF_*` environment variables), same-session `A1 -> B1 -> B2 -> A2` bracketing, and strict 0-ULP bit-exact verification (`0` unequal tokens vs `--drafter none`, `10/10` Synthena `default == default_cold == bare`).

### Pillar 1: Hoisted EXL3 Trellis Experts (Decode & Verify)

- **Shared-`suh` input rotation hoist & parallel gate/up:** Computes the Hadamard input rotation once per token for `gate_proj` and once for `up_proj` across all 24 layers (`24/24` eligible), paired with side-by-side `gate`/`up` execution.
- **Register-resident single-codebook decode (`CONST_CB` + `UNITS_V2` / `UNITS_V3`):** Replaces shared-memory LUT lookups with in-register `mcg` decoding (`+16.5%` decode on its own), tightens threadgroup memory strictly to `<= 8 KB` (`UNITS_V2`), adds `M=8` half-M dead-code-eliminated `matmul2d` + exact FP16 `half2` codebook decode (`UNITS_V3`), and specializes `rows <= 8` into compact `1-8 KB` TG single-band kernels.
- **Fused SwiGLU + `down_proj` Hadamard rotation:** Fuses expert activation and `down_proj` `rotate_in` directly into one pass (`-48` to `-72` launches and barriers per token pass, `0` extra scratch), alongside removal of `192` redundant barriers and high-grid `<= 5.5 KB` TG decode aux/expert glue.

### Pillar 2: Native Exact `128x128` Block-FP8 Metal 4 NAX Dense, Unembed & V2 Zero-BW Loaders

- **Native exact `128x128` OCP E4M3FN Block-FP8 (zero Q8 fallback):** Executes all `145` LLM dense attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `wo_ud`) and `unembed.weight` directly from their on-disk `128x128` Block-FP8 bytes on Metal 4 NAX with FP32 accumulation (`9.72 GiB` text-only RSS, `~3.0s` cold load).
- **Coalesced `packed_uint4` + 4-lane `simd_shuffle_xor` transpose NAX decode kernels (PR `#5791` / `162aebdd3`):** Accelerates `gemm`, `proj6`, `wo_conv_partial`, and `logits` with net `-77` LOC, cutting `rows=8` `proj` `-8.0%`, `final` `-20.5%`, and `attn_out` `-2.7%` at `0.000` ULP bound across 21 decode + 11 prefill contract shapes (`3/3` planted controls red).
- **Fused attention & output epilogues (`<= 8 KB` TG):** Fuses the 5-way input projections (`wq, wk, wv, wr, gate`) and fuses `wo` directly into short-conv + residual/partial updates, including tree ancestor-pointer convolutions so verify rounds never fall back to unfused conv kernels.
- **V2 Zero-BW Loaders:** Row-local `EXL3-K4 mcg` embedding lookup (`dense-00001.safetensors`), `140` `NVFP4-4/6` vision linears (`dense-00002.safetensors`, dequantized only when `--vision` is passed; `10.48 GiB` total RSS with `--vision`), and `NVFP4-4/6` DFlash2 candidate-selector codebooks, all cross-language verified at `0` differing bits against `scripts/07b_bake_v2_zero_bw.py --emit-fixtures`.

### Pillar 3: Zero-TG GQA3 Attention, Loop Controllers, Memory Hygiene & 16 GiB Safety

- **0-ULP scalar GQA 3:1 decode/verify attention (`GQA3` / `GQA3_V2` / `GQA3_V2_DIRECT`):** Uses `0 B` threadgroup memory, `R=2` single-pass direct attention, `bfloat4` `rel_table` prep, and 128-thread merge, outperforming earlier tensor-unit `VERIFY_NAX` while staying bit-exact.
- **High-grid loop & prep fusions (PR `#5610` + `#5791`):** Fuses `gate_norm + router` (36 gated visits), ungated `ar -> norm`, `n_queries=3` `arMix` prep, post-MLP conv + residual, 8-row-reuse tiled loop controllers, plus PR `#5791`'s high-grid `prep` `blend_ss`, 0-TG `norm_roles` (`rows <= 4`, cutting `rows=8` `prep` `-11.1%`), and 0-TG register-buffered tree post-conv.
- **Command-buffer batching & long-context scaling:** Splits decode/verify command buffers cleanly with once-per-encoder EXL3 weight residency and O(1) `simd_match` group compaction, fixes `state.globalStride` monotonicity past `64K`, adds 2-SG NAX long-context tree decode and split-K long-context decode, and passes `76,884`-token needle retrieval at `138.9 tok/s` decode / `4,661 tok/s` cold prefill.
- **RAM-aware startup & 16 GiB `--parallel 8` lane-pool cap (PR `#5610` + `#5882`, shipped in `v1.3.8`):** Automatically sizes prefill chunks (`128` / `512` / `4096`), KV margins, and stream counts across 16 GB, 24 GB, 36 GB, and 96+ GB Macs with zero `TF_*` env vars. Adds `poolCappedLanes(...)` so explicit `--parallel 8` on 16 GiB Macs bounds advertised `lanes_n` cleanly to the stream-state pool capacity and queues overflow requests instead of hitting `InklingStateFull`.

### Pillar 4: 0-ULP Cold Prefill Roofline (`6,214 tok/s` @ `8K`, `-2.01 GB` Scratch RAM)

Cold real-text prefill on 64 cores reaches **`5,462` (`6,001` @ `2,571`) / `6,214` / `5,708` / `5,015 tok/s`** at `2K / 8K / 32K / 64K` (`0` prompt cache, `5/5` bit-exact V2 SHAs), strictly guarded to prompt rows so decode pays zero prefill overhead:

- **Hybrid SLC `8x8` hot-expert `M=64` NAX + overlapped cold `M=128` EXL3 prefill (`PR #5610` + `#5791`):** SLC-aware batch sizing, parallel plan overlap, contiguous expert-sorted `sums`/`down_x` and `inv_pos` combine (`0-ULP` GPU parity), and vectorized MLP conv (`-20.2 MiB` staging).
- **On-the-fly prefill loop messages & NAX relative bias (`PR #5791`, `-2.01 GB` scratch RAM):** Cuts prompt scratch by **`-2.01 GB`** at `4096` rows, **`-252 MB`** at `512` rows (24 GiB Macs), and **`-63 MB`** at `128` rows (16 GiB Macs), explicitly gated on `model.loop.canOtf()` and `model.attention.prompt_nax != null` so Metal 3 fallbacks and `Profile.bare()` stay safe.
- **Overlapped `wo` Block-FP8 pre-dequantization & async multi-chunk chaining (`PR #5791`):** Double-banked `meta_bank` chunk chaining, `MTLStorageModePrivate` GPU-only prompt buffers, and commit-ordered conv history clear, paired with 8-SG M5 NAX global and 4-SG sliding prompt attention (`0`-ULP) and tail-window warm drafter.

### Pillar 5: Bundled `297.7 MB` `NVFP4-4/6` `DFlash2 r4` + Tree Verify + Keyed Gumbel Sampling

- **Bundled `297.7 MB` `NVFP4-4/6` sidecar + `32K` shortlist:** Auto-loaded from `dflash2/` with zero CLI flags; executes 4-bit body + 4-bit `32K` shortlist head in `<= 8 KB` TG with batched attend and sharded top-32.
- **Concurrent DFlash2 hold encoder & prefetched `r64` Q4 kernels (`PR #5791`):** Runs `cb.compute(.concurrent)` with explicit RAW barriers (including `any_tree` edge barrier), prefetched `r64` Q4 linear/head kernels, fused `df_embed_quant_norm`, and compute-only CB1 deferred commit/id_copy/backup.
- **Calibrated best-first tree verification (`budget=8`, `slope=0.85`) + keyed Gumbel-coupled stochastic drafting:** Keeps both greedy (`T=0.0`) and sampled (`T=0.8`/`T=1.0`) speculative generation strictly lossless (`0` unequal tokens vs `--drafter none`) while reaching `251.7` (`n=1`) to `667.3 tok/s` (`n=8` Code, Thinking ON) and up to `1,029.6` (`S=8` Code) / `1,213.4 tok/s` (`S=8` Chat) on standard concurrent serving.

---

## 3. What We Tested and Rejected (Clean A/B Post-Mortem)

Every item below was implemented, verified for correctness, benchmarked on live M5 Ultra hardware, and **intentionally dropped** rather than carried as dead code:

| Experiment / Lever | Why It Looked Promising | Measured Outcome on 64-Core M5 Ultra | Decision |
|---|---|---|---|
| **`TF_INK_VERIFY_NAX=1`** (tensor-unit verify attention) | Early `+7%` gain at `n=8` over stock attention | Inexact (`0/12` `token_sha`); outperformed by `0-ULP` `0 B` TG scalar `GQA3` + `GQA3_V2` | **Dropped** (superseded by faster bit-exact GQA3) |
| **`TF_INK_UNITS_PREFETCH=1`** stacked on `CONST_CB` | Won `+2.2%` standalone before `CONST_CB` | Regressed **`-8.8%` to `-14.8%`** when stacked with register-resident `CONST_CB` due to register/occupancy pressure | **Dropped** |
| **`TF_INK_Q8_DECODE_W9=1`** & wide `Q8` `rows > 8` decode kernels | Faster in isolated microbenchmarks | Regressed **`-5.78%` / `-4.54%`** at `n=8`; dense Q8 path later replaced entirely by exact native Block-FP8 NAX | **Dropped** |
| **Decode Wave 11 (`EXL3_DECODE_W11`, `Q8_PROJ5_W11`)** | `1.6x-3.2x` isolated GPU microbench speedups | `Q8_PROJ5_W11` regressed `-4.5%` at `n=8`; `EXL3_DECODE_W11` lost clean 4-arm A/B (`-0.68%` stream / `-0.63%` agg) | **Dropped** (never merged) |
| **Prefill Wave 12b `W12B_ATTN` & `W12B_EPI`** | `W12B_ATTN` gained `1.12x-1.20x` on Metal 3 | `W12B_ATTN` regressed `0.58x-0.81x` on 64-core M5 Ultra; `W12B_EPI` introduced 1-ULP prompt-hash drift | **Dropped** |
| **Prefill `EXL3_PREFILL_V2`, `Q8_PREFILL_W3`, `PREFILL_ATTN_W7`, `M=512`** | Larger tile sizes on paper | Exceeded M5U threadgroup/register occupancy sweet spot (`-14%` to `-20%` for `EXL3_PREFILL_V2`) | **Dropped** |
| **`EXL3_PREFILL_SUMS_F16`** | `-29 GB` DRAM/chunk during prefill | Non-bit-exact (`cos = 0.9999953`), violating strict 0-ULP upstream policy | **Excluded from upstream** |
| **Adaptive `n>=5` `shared_drafts=3` cap** | Helped before `UNITS_V3` and `GQA3_V2` lowered verify cost | Starved `n=8` acceptance once verify became fast | **Superseded** by higher shared draft depth |
| **Early-exit `varloop` & `2DSD` speculative architectures** | Research directions for looped transformers | Changed model semantics or trailed bundled `NVFP4` DFlash2 | **Dropped** (stripped completely) |

---

## 4. Upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) Integration

The complete Metal EXL3 trellis engine, native exact `128x128` Block-FP8 NAX dense stack, V2 zero-BW loaders, and `DFlash2 r4` runtime are shipped in official **[TensorFold `v1.3.8`](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8)** with follow-on 0-ULP Wave-1/Wave-2 speed and RAM optimizations queued for `v1.3.9` (tracking gate [`#4475`](https://github.com/ashhart/TensorFold/issues/4475)):

1. **[`ashhart/TensorFold#5610`](https://github.com/ashhart/TensorFold/pull/5610) (Merged, shipped in `v1.3.8`):** Full Inkling-2-Mini Metal EXL3 (`2/3/4/6-bit`), exact native `128x128` Block-FP8 dense/unembed, V2 `EXL3-K4` embed & `NVFP4-4/6` vision/DFlash2 loaders, hoisted `suh` EXL3 decode/prefill kernels, zero-TG GQA3 attention, bundled/external `DFlash2` calibrated tree verify + keyed Gumbel sampling, prefix-cache respell, and RAM-aware auto-sizing across 16-96+ GB Macs.
2. **[`ashhart/TensorFold#5882`](https://github.com/ashhart/TensorFold/pull/5882) (Merged, shipped in `v1.3.8`):** `poolCappedLanes(...)` 16 GiB `--parallel 8` stream-state pool cap so 16 GB Macs run 5 concurrent lanes cleanly and queue overflow requests instead of hitting `InklingStateFull`.
3. **[`ashhart/TensorFold#5791`](https://github.com/ashhart/TensorFold/pull/5791) (`READY to land` on M5 + M3, queued for `v1.3.9`):** Strictly 0-ULP follow-on adding `-1.89 to -2.05 GiB` on-the-fly prefill scratch savings, SLC-aware EXL3 prefill & overlapped `wo` pre-dequant, coalesced `packed_uint4` + `simd_shuffle_xor` Block-FP8 NAX decode kernels, and concurrent DFlash2 hold encoding.
4. **[`ashhart/TensorFold#5897`](https://github.com/ashhart/TensorFold/pull/5897) & [`#5905`](https://github.com/ashhart/TensorFold/pull/5905) (Wave-2 follow-ons, queued for `v1.3.9`):** 2-band single-weight-read EXL3 v3 multi-stream decode (`#5897`) and `r8 -> r16` FP8 NAX routing + lean K-split `wo_conv_partial` (`#5905`, `READY to land`).

### Verified Upstream Gates (`162aebdd3`)

- `python3 tools/zig/env_names.py`: `800 variables read, 0 problems` (zero new `TF_*` env vars, zero `setenv`).
- `python3 tools/pr_check.py --base upstream/main`: `0 error(s)`, zero new cross-family edges.
- `zig build test-kernel-contract test-inkling2-host compile-inkling2-native-host test-metal-compile`: PASS (`1,815` launches, `1,199/1,199` Metal runtime sources, `328/328` EXL3 limits).
- `zig build test-inkling2-fp8-contract -Doptimize=ReleaseFast -Dcpu=apple_m1`: PASS (`0.000` bound across 21 decode + 11 prefill shapes, `3/3` planted negative controls red).
- Synthena `10/10` (`default == default_cold == bare`): `10/10` exact, `0` diffs; `bench_concurrent` (`12/12`, `--alone --serial`): `12/12` PASS, `0` unequal, `0` failed.
