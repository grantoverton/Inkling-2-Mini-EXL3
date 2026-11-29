# Benchmarks & Evaluation Protocol

This document defines the exact quality and performance measurement protocols used for [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) and records verified results. Every reported number traces to a saved JSON run artifact.

---

## 1. Float64 Teacher-Forced KL Evaluation (8 Domains, `229,376` Tokens)

### Methodology

- **Teacher:** Official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`1fb4134b`) BF16 reference, verified at `KL = 0.0000` / `100.00%` top-1 against dual independent expert unpackers (`scripts/02_check_unpack.py`).
- **Scorer:** Exact full-vocabulary float64 `top_and_kld.score_shifted_f64.v1` contract (`scripts/09_eval_float64_kl.py`, adapted from [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD) commit `739166b`):
  - Raw logits upcast to `float64` across all `200,058` unpadded vocabulary tokens (`prefill_chunk = 2048`).
  - Same-row metrics across all `L` positions: mean KL (`KL(P_teacher || Q_student)` in nats), KL `p50`/`p95`/`p99`, total variation distance, top-1 agreement, and top-5 agreement (reference argmax inside candidate top-5).
  - Shifted next-token metrics across `0..L-2` against `ids[1:]`: teacher/student NLL, perplexity (`exp(NLL)`), top-1 accuracy, and exact two-sided McNemar test.
- **Evaluation corpus (`229,376` total tokens, `0%` overlap with any calibration, healing, or drafter training split):**
  1. **Standard 6-Domain (`48 × 2,048` = `98,304` tokens):** `chat` (12 rows), `code` (12), `wiki` (9), `multilingual` (6), `tools` (6), `self` (3). Pinned manifest SHA-256: `51b7b6f870c011eaecbe497d5cb2ff91314066cfa761b992a5959bdec75c7596`.
  2. **Medium Agentic (`4 × 8,192` = `32,768` tokens):** 4 strictly held-out multi-file repository engineering trajectories (~7K codebase context + 1K completion).
  3. **Long Agentic (`2 × 16,384 + 2 × 32,768` = `98,304` tokens):** 4 completely unseen 16K/32K multi-file engineering trajectories. Pinned rows SHA-256: `3a4fc712caef3e598b9f7feae686c08b6d187535d266c4b12401c82a260db196`.
- **Loader parity note:** `Inkling-2-Mini-EXL3` loads all `646` real baked dense LLM tensors (`146` dequantized Block-FP8 + `500` BF16/FP32) plus all `24` EXL3 expert layers (`--candidate-kind design-b`).

### Verified Float64 Quality vs Official `thinkingmachines/Inkling-2-Mini` (`229,376` Tokens Total)

Two-stage KL healing reduced this build's standard 6-domain KLD by `15.4%` (`0.0698` -> `0.0591`, student perplexity `4.764` vs official `4.773`) and 8-domain weighted KLD from `0.1172` to `0.1115` (student perplexity `3.393` vs official `3.463`) while preserving `24/24` hoisted rotation fusion in a **`10.10 GB` (`9.41 GiB`) all-in footprint** (`9.65 GB` trunk + `0.45 GB` bundled NVFP4 DFlash2 & `32K` shortlist, vs `20.19 GB` official release / `21.18 GB` with external DFlash2).

| Split | Tokens | KLD | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| **Standard 6-Domain (`48 × 2K`)** | `98,304` | **0.0591** | **92.58%** | **99.49%** |
| **Agentic Medium (`4 × 8K`)** | `32,768` | **0.0401** | **94.46%** | **99.70%** |
| **Agentic Long (`2 × 16K + 2 × 32K`)** | `98,304` | **0.1877** | **92.27%** | **98.70%** |
| **Full 8-Domain Token-Weighted** | **`229,376`** | **0.1115** | **92.71%** | **99.18%** |

### Per-Domain Breakdown (All 8 Domains, `229,376` Tokens)

| Domain | Rows / Tokens | KLD | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| **tools** | `6` / `12,288` | **0.0173** | **95.89%** | **99.96%** |
| **agentic_8k** | `4` / `32,768` | **0.0401** | **94.46%** | **99.70%** |
| **wiki** | `9` / `18,432` | **0.0456** | **91.59%** | **99.64%** |
| **code** | `12` / `24,576` | **0.0504** | **95.94%** | **99.65%** |
| **multilingual** | `6` / `12,288` | **0.0655** | **88.96%** | **99.62%** |
| **chat** | `12` / `24,576` | **0.0776** | **91.43%** | **99.18%** |
| **self** | `3` / `6,144` | **0.1301** | **87.24%** | **98.40%** |
| **agentic_long (16K/32K)** | `4` / `98,304` | **0.1877** | **92.27%** | **98.70%** |

---

## 2. Clean-Box Apple Silicon Performance Protocol

All speed measurements run on a dedicated **Apple M5 Ultra (64-core GPU)** serving the checkpoint directly with [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr/tree/inkling2-exl3) (`inkling2-exl3`, upstream PR [`ashhart/TensorFold#5610`](https://github.com/ashhart/TensorFold/pull/5610)).

### Clean-Box Isolation Checklist

Before any timed arm is trusted:

1. **Exclusive GPU lock:** Only one inference server runs during the benchmark; no background compiles (`zig`, `cargo`, `xcodebuild`), media transcodes, or competing ML workloads.
2. **CPU & thermal hygiene:** Sample system 1-minute load average at cell start and end (`loadavg` logged per cell) and discard any run with foreign CPU contention (`> 0%` foreign GPU/build activity).
3. **Same-session A/B/A bracketing:** Every comparison runs control arms before and after candidate arms (`A1 -> B1 -> B2 -> A2`) using the same binary whenever comparing feature flags, checking drift between `A1` and `A2`.
4. **Exactness proof (`12/12` `token_sha`):** Greedy decode (`temperature = 0`) hashes every output token sequence across all 3 domains × 4 concurrencies; every lossless speculative or kernel optimization must produce `12/12` bit-identical output hashes against `"draft": false` / control.
5. **Identity invariant (`identity_ok`):** Aggregate batch throughput must never exceed the sum of per-stream throughputs (`agg <= sum(per_stream)`), and retry count must be `0`.

### Decode Protocol (`think-high-v1`, `scripts/bench/decode_think.py`)

- **Prompts:** 24 fixed prompts (`configs/decode-prompts.json`), 8 each across `code`, `prose`, and `chat`.
- **Settings:** `reasoning_effort = "high"` (`0.9`, thinking ON), `max_tokens = 512`, `temperature = 0` (greedy) or `temperature = 1.0, top_p = 0.95` (sampled).
- **Concurrencies:** `n ∈ {1, 2, 4, 8}` concurrent requests per batch, `8` total requests per `(domain, n)` cell.
- **Aggregation (`scripts/bench/pool_decode_think.py`):** Per-stream `tok/s` = median over all requests; aggregate `tok/s` = total completion tokens divided by summed batch wall time.

### Cold Prefill Protocol (`real-text-v1`, `scripts/bench/prefill_real.py`)

- **Prompts:** Real repository prose and source code (never random tokens, which under-route MoE experts and misstate prefill cost) sliced to `2K` (`~2,278` tok), `8K` (`~11,524` tok), and `32K` (`~35,660` tok).
- **Cold cache:** `--prompt-cache-gib 0` with unique per-request prefixes; `6/6` bit-exact prompt hashes required across arms.

### Long-Context & Optional FP8 Global KV Protocol (`0.5K..64K` & `76.8K` Needle)

- Measures steady greedy and creative sampled decode across `0.5K` (`719` tok) through `64K` (`81,373` tok), cold prefill throughput, and `76,790`-token needle-in-a-haystack retrieval on both default BF16 KV and opt-in `TF_INK_GLOBAL_KV_FP8=1`.

---

## 3. Verified Apple M5 Ultra (64-Core) Throughput

Measured on an isolated Apple M5 Ultra (64-core GPU) running [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr/tree/inkling2-exl3) (`inkling2-exl3`) with **zero `TF_*` environment variables** (fast-path profile active automatically).

### Decode Throughput (`think-high-v1`, Greedy, `max_tokens = 512`, `24 / 24` Exact `token_sha` vs `--drafter none`)

*`n=1` reports pure decode speed (excluding prompt prefill TTFT); `n=2, 4, 8` report multi-stream system aggregate throughput (`total output tokens / batch wall time`).*

**Single-Stream Decode (`n=1`) & Multi-Stream Aggregate (`n=2..8`, `tok/s`, Thinking ON):**

| Domain | `n=1` | `n=2` | `n=4` | `n=8` | Speculative Speedup (`n=1` vs `--drafter none`) |
|---|---:|---:|---:|---:|---:|
| **Code** | **259.8** | **365.4** | **500.7** | **692.7** | **2.53x** (`8/8` exact) |
| **Prose** | **156.5** | **225.7** | **341.1** | **510.4** | **1.72x** (`8/8` exact) |
| **Chat** | **154.3** | **223.3** | **331.8** | **489.5** | **1.71x** (`8/8` exact) |
| **Pooled (All Domains)** | **182.7** | **257.0** | **382.2** | **556.3** | **1.92x** (`24/24` exact) |

**Per-Stream Decode (`median tok/s` per user, excl. TTFT, Thinking ON):**

| Domain | `n=1` | `n=2` | `n=4` | `n=8` | Speculative Speedup (`n=1` vs `--drafter none`) |
|---|---:|---:|---:|---:|---:|
| **Code** | **259.8** (`5.03 t/r`) | **197.0** (`4.44 t/r`) | **143.4** (`4.39 t/r`) | **103.9** (`4.30 t/r`) | **2.53x** |
| **Prose** | **156.5** (`3.04 t/r`) | **136.4** (`2.63 t/r`) | **108.1** (`2.53 t/r`) | **79.8** (`2.52 t/r`) | **1.72x** |
| **Chat** | **154.3** (`2.84 t/r`) | **121.8** (`2.36 t/r`) | **96.5** (`2.33 t/r`) | **75.2** (`2.31 t/r`) | **1.71x** |
| **Pooled (24-req median)** | **164.7** | **139.6** | **110.3** | **83.3** | **1.80x** |

- **Lossless seeded Creative Sampled proof (`T = 1.0, top_p = 0.95, seed = 42`):** `3 / 3` bit-exact `token_sha` match (`code`, `prose`, `chat`) against `--drafter none` using keyed Gumbel-coupled stochastic DFlash2 drafting.
- **Creative Sampled (`T = 1.0, top_p = 0.95`, Thinking ON; `n=1` pure decode, `n=2..8` aggregate):** Code `219.2 / 302.2 / 424.2 / 575.1`, Prose `142.0 / 217.0 / 313.2 / 497.2`, Chat `137.7 / 209.5 / 306.1 / 457.0`, **Pooled `161.2 / 234.4 / 341.5 / 506.0 tok/s`** (`n = 1, 2, 4, 8`).
- **Greedy Thinking-OFF (`n=1` pure decode, `n=2..8` aggregate):** Code `249.8 / 305.8 / 418.9 / 577.0`, Prose `157.1 / 203.7 / 316.7 / 472.5`, Chat `153.9 / 227.0 / 325.9 / 475.3`, **Pooled `178.6 / 242.3 / 351.8 / 508.8 tok/s`** (`n = 1, 2, 4, 8`).
- **`ddalcu/llmprobe v0.6.18 --bench-only --full` (`~882K` tokens, 85 requests):** Greedy **`2m 45s`** (TTFT `99 ms`, Prefill `6,007.5`, Unseen `6,017.6`, Decode `166.9`, Speculative `251.5 / 141.7` at `4.82 t/step`); Creative **`3m 04s`** (TTFT `101 ms`, Prefill `6,056.7`, Unseen `6,127.8`, Decode `163.7`, Speculative `239.6 / 133.9` at `4.63 t/step`).

### Cold Prefill Throughput (`--prompt-cache-gib 0`, Zero Cache)

| Prompt Length | Actual Tokens | Cold Prefill (`tok/s`) |
|---|---:|---:|
| **2K** | `2,278` | **6,030.9** (`6,029.6` SSE) |
| **8K** | `11,524` | **6,297.9** |
| **32K** | `35,660` | **5,727.7** (`5,618.9` canon) |

### Long-Context Verification (`0.5K..64K` & `76.8K` Needle)

- **BF16 KV (default, zero env vars):** `0.5K` `168.2` (creative `201.0`), `4K` `140.3` (`169.6`), `8K` `142.1` (`135.2`), `16K` `147.2` (`125.5`), `32K` `117.7` (`123.4`), `64K` (`81,373` tok) **`103.5`** (`109.2` tok/s). `76,790`-token needle: **`PASSED`** at **`149.3 tok/s`** decode / `4,797.1 tok/s` prefill.
- **Opt-in FP8 Global KV (`TF_INK_GLOBAL_KV_FP8=1`):** `76,790`-token needle **`PASSED`** at `125.6 tok/s` decode / `4,427.3 tok/s` prefill while cutting global KV cache memory in half.
