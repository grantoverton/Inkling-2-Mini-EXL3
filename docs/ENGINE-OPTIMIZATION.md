# Engine Optimization & Upstream TensorFold Architecture

This document is the pruned technical companion describing how [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) is executed on Apple Silicon in [TensorFold](https://github.com/ashhart/TensorFold), which Metal kernel changes earned their place under clean A/B gating, which ideas were dropped after live testing, and how the winners map cleanly onto the upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) PR series.

---

## 1. Why Pack Format and Engine Kernels Were Co-Designed

Inkling-2-Mini is an unusual target for Apple Silicon inference:

- **Looped transformer topology (`inkling2_loop`):** 24 physical layers execute 48 layer applications per token because layers `L06–L17` run three passes with shared weights. Small per-layer dispatch or synchronization overhead multiplies by 48 visits per token.
- **High-fanout sparse MoE:** Every visit routes each token to 8 of 128 experts (`2304 x 1152` `gate_proj`, `up_proj`, `down_proj`). Bandwidth on `2.49 bpw` EXL3 weights and overhead from expert gather/scatter dominate both decode and prefill.
- **Hybrid attention:** 20 sliding-window (`1024`) layers and 4 global attention layers (`24` Q heads, `8` KV heads -> GQA 3:1), plus short depthwise convolutions (`k=4`) and cross-layer attention-residual mixing (`attn_res`).

Three structural properties of the `9.41 GiB` Stage 2 Design B pack exist specifically to unlock fast Metal paths without lossy runtime hacks:

1. **100% single-codebook `mcg` EXL3 (`9,216/9,216` modules, uniform integer `K` per unit):** Enables register-resident codebook decoding (`TF_INK_UNITS_CONST_CB=1`) and constant-shift `K=2`/`K=3` fast decode loops across all 72 expert units.
2. **`24/24` shared `gate_proj.suh` & `up_proj.suh` rotation scales:** Restored after KL healing via per-layer mean regularization (`scripts/06_patch_healed_and_hoist_suh.py`), allowing the input Hadamard transform to run once per projection per token instead of 8 times across active routed experts.
3. **Baked Block-FP8 dense (`1×128` embed + `128×128` dense) + bundled ModelOpt NVFP4 DFlash2 `r3`:** Eliminates `2.06 GiB` of BF16 staging memory at load time and auto-loads the `425 MiB` speculative drafter + `df2-vocab-32k.u32` shortlist with zero extra flags.

---

## 2. Core Metal Kernel Stack (Five Pillars)

All production speedups below were gated on an isolated Apple M5 Ultra (64-core GPU, 96 GiB) using same-session `A1 -> B1 -> B2 -> A2` bracketing and `12/12` bit-exact greedy `token_sha` verification.

### Pillar 1 — Hoisted EXL3 Trellis Experts (Decode & Verify)

- **Shared-`suh` input rotation hoist & parallel gate/up:** Computes the Hadamard input rotation once per token for `gate_proj` and once for `up_proj` across all 24 layers (`24/24` eligible after `suh` mean hoist), paired with side-by-side `gate`/`up` execution.
- **Register-resident single-codebook decode (`CONST_CB` + `UNITS_V2` / `UNITS_V3`):** Replaces shared-memory LUT lookups with in-register `mcg` decoding (`+16.5%` decode on its own), then tightens threadgroup memory strictly to `<= 8 KB` (`UNITS_V2`), adds `M=8` half-M dead-code-eliminated `matmul2d` + exact FP16 `half2` codebook decode (`UNITS_V3`), and specializes `rows <= 8` into compact `1..8 KB` TG single-band kernels (`EXL3_DECODE_SMALL_M`).
- **Fused SwiGLU + `down_proj` Hadamard rotation:** Fuses expert activation and `down_proj` `rotate_in` directly into one pass (`-48` to `-72` launches and barriers per token pass, `0` extra scratch), alongside removal of `192` redundant barriers and high-grid `<= 5.5 KB` TG decode aux/expert glue (`EXL3_AUX_W9`).

### Pillar 2 — Baked Block-FP8 -> Q8 Metal Dense & Fast Unembed

- **Zero-BF16-staging load:** Reads `1×128` FP8 `embed` and `128×128` Block-FP8 dense projections directly into Q8 Metal tensor-unit buffers (`-2.06 GiB` live RAM vs BF16 dense, cold load `2.7s`).
- **Fused attention & output epilogues (`<= 8 KB` TG):** Fuses the 5-way input projections (`wq, wk, wv, wr, gate`) and fuses `wo` directly into short-conv + residual/partial updates, including tree ancestor-pointer convolutions (`TREE_CONV_FUSE_W10`) so verify rounds never fall back to unfused conv kernels.
- **Fast multi-row NAX unembed:** Runs vocabulary projection over the 200K vocab directly on M5 tensor units, removing the `n=8` decode bottleneck (`+11.4%` at `n=8` when first introduced, then accelerated further with multi-row fast unembed).

### Pillar 3 — Zero-TG GQA3 Attention, Loop Controllers & Command-Buffer Hygiene

- **0-ULP scalar GQA 3:1 decode/verify attention (`GQA3` / `GQA3_V2` / `GQA3_V2_DIRECT`):** Uses `0 B` threadgroup memory, `R=2` single-pass direct attention, `bfloat4` `rel_table` prep, and 128-thread merge — outperforming our earlier tensor-unit `VERIFY_NAX` kernel while staying `12/12` bit-exact.
- **High-grid loop & prep fusions (`<= 5.4 KB` TG):** Fuses `gate_norm + router` (36 gated visits, `GNR_GATED_W10`), ungated `ar -> norm` (`FUSE_UNGATED_NORM`), `n_queries=3` `arMix` prep (`PREP_W10`), post-MLP conv + residual (`FUSE_MLP_POST`), and 8-row-reuse tiled loop controllers (`gates`, `zeta`, `blend`, `LOOP_DECODE_W8`).
- **Command-buffer batching (`SPLIT_CB`, `DECODE_CB_BATCH`, `DF2_FUSE_CB`):** Splits decode/verify command buffers cleanly, uses unretained decode CBs with once-per-encoder EXL3 weight residency and O(1) `simd_match` group compaction, and fuses DFlash2 hold/absorb without host sync stalls.
- **Long-context scaling, 2-SG NAX tree decode & opt-in FP8 Global KV:** Fixes `state.globalStride` monotonicity past `64K` and `errdefer` encoder cleanup, adds 2-SG NAX long-context tree decode (`TF_INK_TREE_NAX=1`) and long-context split-K (`TF_INK_DECODE_CHUNK_MAX=256`), and provides an opt-in zero-TG OCP FP8 Global KV cache (`TF_INK_GLOBAL_KV_FP8=1`, default `0`, halving global KV RAM). Verified passing `76,790`-token needle-in-a-haystack retrieval on both default BF16 KV (`149.3 tok/s` decode / `4,797.1 tok/s` prefill) and opt-in FP8 Global KV (`125.6 tok/s` decode / `4,427.3 tok/s` prefill), with `103.5` greedy / `109.2` creative tok/s at `64K` (`81,373` tokens).

### Pillar 4 — Cold Prefill Roofline (`2,229 -> 6,031 / 6,298 / 5,728 tok/s`)

Cold real-text prefill on 64 cores moved from `2,229 / 2,187 / 1,975 tok/s` (`2K / 8K / 32K`) to **`6,030.9 / 6,297.9 / 5,727.7 tok/s`** (`2.71x / 2.88x / 2.90x` stock, zero prompt cache) strictly guarded to `rows > 64` / `> 256` so decode never pays prefill overhead:

- **`4096`-row chunking + tail-window warm drafter:** Cuts chunk boundaries in half and skips pre-window DFlash2 taps during prefill while warming the drafter through the final prompt rows (`PREFILL_WARM_DRAFTER`).
- **8-SG M5 NAX global & 4-SG sliding prompt attention (`PREFILL_ATTN_M5U` / `W4` / `W9` + `PREFILL_NAX_AUX`):** `0`-ULP (`0 / 6,337,536` diffs) M5+ NAX global and sliding prompt attention paired with NAX auxiliary projections/router, pushing `2K` past `6,000`, `8K` to `6,298`, and `32K` to `5,728 tok/s` on 64 cores.
- **2D-tiled `M=128 × N=64` EXL3 NAX + contiguous expert-sorted I/O (`EXL3_PREFILL_W11` + `SORTED_IO`):** 8-SG `8 KB` TG overflow-guarded NAX EXL3 tiles with 32-TG parallel expert-sorted `sums`/`down_x` and `inv_pos` combine (`0-ULP` GPU parity).
- **Wave 12b 2-SG `0 B` TG `32×32` NAX Q8 `proj5`/`wo` (`Q8_PREFILL_W12B`):** Zero-barrier native `matmul2d(32, 32, 64)` per K-group paired with coalesced 16-row `xsum` (`0-ULP` parity).

### Pillar 5 — Speculative Decoding (NVFP4 DFlash2 `r3` + Tree Verify + Keyed Gumbel Sampling)

- **Bundled `425 MiB` NVFP4 sidecar + 32K shortlist:** Auto-loaded from `dflash2/` with zero CLI flags; executes 4-bit body + 4-bit 32K shortlist head in `<= 8 KB` TG (`DF2_Q4_8KB` + `DF2_FAST_HOLD`) with batched attend and sharded top-32 (`DF2_BATCH_ATTEND`, `DF2_FAST_TOPK`).
- **Calibrated best-first tree verification (`DF2_TREE`, `W=8`) + `shared_drafts=7`:** Zero-TG tree attention and tree ops (`24/24` bit-exact greedy `token_sha`) boost single-stream decode via calibrated tree speculation (`W=8`) while `TF_INK_SHARED_DRAFTS=7` + `TF_INK_DF2_FLOOR=0.4` maximizes `n=8` batched acceptance without sync overhead.
- **Keyed Gumbel-coupled stochastic DFlash2 drafting + GPU histogram sampler (`TF_INK_GUMBEL_COUPLE=1`, `TF_INK_GPU_SAMPLE=1`):** Couples stochastic draft and target sampling with keyed Gumbel noise so `T=1.0, top_p=0.95` sampled generation stays strictly lossless (`3/3` seeded bit-exact `token_sha` at `seed=42` vs `--drafter none`) while reaching `161.2` (`n=1` pure decode) to `506.0 tok/s` (`n=8` aggregate, Code up to `575.1 tok/s`).
- **Default-on zero-env-var fast profile (`TF_INK_FAST_PROFILE=1`):** All proven Metal fast paths activate automatically in `zig/src/native/inkling2.zig` without setting any `TF_*` environment variables, while honoring any explicit override.

---

## 3. What We Tested and Rejected (Clean A/B Post-Mortem)

Every item below was implemented, verified for correctness, benchmarked on live M5 Ultra hardware, and **intentionally dropped** rather than carried as dead code:

| Experiment / Lever | Why It Looked Promising | Measured Outcome on 64-Core M5 Ultra | Decision |
|---|---|---|---|
| **`TF_INK_VERIFY_NAX=1`** (tensor-unit verify attention) | Early `+7%` gain at `n=8` over stock attention | Inexact (`0/12` `token_sha`); outperformed by `0-ULP` `0 B` TG scalar `GQA3` + `GQA3_V2` | **Dropped** (superseded by faster bit-exact GQA3) |
| **`TF_INK_UNITS_PREFETCH=1`** stacked on `CONST_CB` | Won `+2.2%` standalone before `CONST_CB` | Regressed **`-8.8%` to `-14.8%`** when stacked with register-resident `CONST_CB` due to register/occupancy pressure | **Dropped** |
| **`TF_INK_Q8_DECODE_W9=1`** & wide `Q8` `rows > 8` decode kernels | Faster in isolated microbenchmarks | After fixing all live bugs to `12/12` exact `token_sha`, regressed **`-5.78%` / `-4.54%`** at `n=8` | **Dropped** (`Q8_DECODE_FAST` strictly capped to `rows <= 8`) |
| **Decode Wave 11 (`TF_INK_EXL3_DECODE_W11`, `TF_INK_Q8_PROJ5_W11`)** | `1.6x–3.2x` isolated GPU microbench speedups on coalesced `float4` SwiGLU/combine | `Q8_PROJ5_W11` regressed `-4.5%` at `n=8`; `EXL3_DECODE_W11` lost clean 4-arm A/B (`-0.68%` stream / `-0.63%` agg) | **Dropped** (never merged) |
| **Prefill Wave 12b `W12B_ATTN` & `W12B_EPI`** | `W12B_ATTN` gained `1.12x–1.20x` on M3 Ultra | `W12B_ATTN` regressed `0.58x–0.81x` on live 64-core M5 Ultra (`5,863 -> 5,642` at 2K, `5,200 -> 4,389` at 32K); `W12B_EPI` introduced 1-ULP prompt-hash drift with no win | **Dropped** (kept only `0-ULP` `Q8_PREFILL_W12B`) |
| **Prefill `EXL3_PREFILL_V2`, `Q8_PREFILL_W3`, `PREFILL_ATTN_W7`, `M=512`** | Larger tile sizes on paper | Exceeded M5U threadgroup/register occupancy sweet spot (`-14%` to `-20%` for `EXL3_PREFILL_V2`) | **Dropped** |
| **`TF_INK_EXL3_PREFILL_SUMS_F16=1`** | `-29 GB` DRAM/chunk during prefill | Non-bit-exact (`cos = 0.9999953`) — conflicts with upstream's strict bit-exact Track A rule | **Excluded from upstream Track A** |
| **Adaptive `n>=5` `shared_drafts=3` cap (`DF2_ADAPTIVE_DEPTH`)** | Helped before `UNITS_V3` and `GQA3_V2` lowered verify cost | Once verify became fast, capping drafts at 3 starved `n=8` acceptance; fixed `SHARED_DRAFTS=7` + `FLOOR=0.5` gained `+9.05%` per-stream / `+4.69%` agg | **Superseded** by `SHARED_DRAFTS=7` |
| **Early-exit `varloop` & `2DSD` speculative architectures** | Interesting research directions for looped transformers | Changed model semantics or trailed bundled NVFP4 DFlash2 on production `Inkling-2-Mini` | **Dropped** (stripped completely from upstream PR train) |

---

## 4. Upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) Integration

The complete Metal EXL3 trellis engine and DFlash2 stack is published on [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr/tree/inkling2-exl3) (`inkling2-exl3`) and submitted upstream in **[`ashhart/TensorFold#5610`](https://github.com/ashhart/TensorFold/pull/5610)** (tracking gate [`#4475`](https://github.com/ashhart/TensorFold/issues/4475), superseding early draft `#4471`):

- **Strict file & hygiene discipline:** Dead experiments and obsolete toggles are removed, proven `0-ULP` winners activate cleanly via `TF_INK_FAST_PROFILE=1` (default on), and every Metal kernel registers launch-limit and contract records with planted negative controls.
- **Core subsystems included:**
  1. General Inkling 2 Mini EXL3 (`2/3/4/6-bit`) + Stage 2 Block-FP8 checkpoint loader and bundled/external `dflash2/` auto-loader.
  2. EXL3 units decode stack (`CONST_CB`, `ROT_HOIST`, `UNITS_V2`/`V3`, `SMALL_M`, fused SwiGLU+rot, barrier removals).
  3. Decode attention, loop controllers, and CB hygiene (`GQA3`/`V2`/`DIRECT`, `TREE_NAX`, `GNR_GATED`, `PREP_W10`, `LOOP_DECODE_W8`, `EXL3_AUX_W9`, `TREE_CONV_FUSE_W10`, `DECODE_CB_BATCH`).
  4. Bundled/external DFlash2 NVFP4/Q4/BF16 runtime, 32K shortlist, calibrated `W=8` tree verify, keyed Gumbel-coupled stochastic drafting, and tail-window prefill warm drafter.
  5. Bit-exact prefill Metal suite (`CHUNK_4096`, 8-SG NAX global / 4-SG sliding prompt attention, `EXL3_PREFILL_W11` + `SORTED_IO`, `Q8_PREFILL_W10/W12B`).
  6. Prefix-cache byte-exact respell, shared-prefix burst coalescing, and SLRU eviction.
  7. Long-context `>64K` `globalStride` monotonicity fix, `errdefer` encoder cleanup, split-K long-context decode, and opt-in OCP FP8 Global KV (`TF_INK_GLOBAL_KV_FP8=1`, default `0`, verified passing `76.8K` needle retrieval while halving global KV memory).
