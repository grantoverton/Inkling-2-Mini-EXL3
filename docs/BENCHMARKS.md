# Benchmarks & Evaluation Protocol (V2)

This document defines the exact quality and performance measurement protocols used for V2 **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** and **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)** and records verified results. Every reported number traces to a saved JSON run artifact.

---

## 1. Float64 Teacher-Forced KL Evaluation (8 Domains, `229,376` Tokens)

### Methodology

- **Teachers:**
  - Official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`1fb4134b`) BF16 reference, verified at `KL = 0.0000` / `100.00%` top-1 against dual independent expert unpackers (`scripts/02_check_unpack.py`).
  - [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) BF16 reference (primary quality target for V2 Liberated).
- **Scorer:** Exact full-vocabulary float64 `top_and_kld.score_shifted_f64.v1` contract (`scripts/09_eval_float64_kl.py`, adapted from [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD) commit `739166b`):
  - Raw logits upcast to `float64` across all `200,058` unpadded vocabulary tokens (`prefill_chunk = 2048`).
  - Same-row metrics across all `L` positions: mean KL (`KL(P_teacher || Q_student)` in nats), total variation distance, top-1 agreement, and top-5 agreement (reference argmax inside candidate top-5).
  - Shifted next-token metrics across `0..L-2` against `ids[1:]`: teacher/student NLL, perplexity (`exp(NLL)`), top-1 accuracy, and exact two-sided McNemar test.
- **Evaluation corpus (`229,376` total tokens, `0%` overlap with any calibration, healing, or drafter training split):**
  1. **Standard 6-Domain (`48 x 2,048` = `98,304` tokens):** `chat` (12 rows), `code` (12), `wiki` (9), `multilingual` (6), `tools` (6), `self` (3). Pinned manifest SHA-256: `51b7b6f870c011eaecbe497d5cb2ff91314066cfa761b992a5959bdec75c7596`.
  2. **Medium Agentic (`4 x 8,192` = `32,768` tokens):** 4 strictly held-out multi-file repository engineering trajectories (~7K codebase context + 1K completion).
  3. **Long Agentic (`2 x 16,384 + 2 x 32,768` = `98,304` tokens):** 4 completely unseen 16K/32K multi-file engineering trajectories. Pinned rows SHA-256: `3a4fc712caef3e598b9f7feae686c08b6d187535d266c4b12401c82a260db196`.
- **Loader parity note:** V2 packs load `EXL3-K4 mcg` decoded embeddings, all `145` exact `128x128` Block-FP8 LLM dense tensors, all `500` BF16/FP32 dense tensors, and all `24` EXL3 expert layers (`--candidate-kind design-b`).

### V2 Base Quality vs Official `thinkingmachines/Inkling-2-Mini` (`229,376` Tokens Total)

Reinvesting `531.7 MB` of zero-bandwidth savings into `K=3` on all 12 non-looped `down_proj` layers plus mixed-length (`1K/4K/8K`) KL healing cut Standard 6-Domain KLD by `-11.9%` vs V1 (`0.0591 -> 0.0520`), Agentic `131K` KLD by `-6.2%` (`0.1508 -> 0.1413`), and Full 8-Domain KLD by `-7.5%` (`0.1115 -> 0.1031`) while shrinking the all-in footprint from `10.10 GB` to **`10.08 GB` (`9.39 GiB`)** (`2.10x` smaller than official `20.19 GB` + `0.99 GB` DFlash2).

| Split | Tokens | V1 KLD | V2 Base KLD | V2 Top-1 | V2 Top-5 |
|---|---:|---:|---:|---:|---:|
| **Standard 6-Domain (`48 x 2K`)** | `98,304` | `0.0591` | **`0.0520`** (`-11.9%`) | **`93.42%`** | **`99.52%`** |
| **Agentic Medium (`4 x 8K`)** | `32,768` | `0.0401` | **`0.0391`** | **`94.53%`** | **`99.66%`** |
| **Agentic Long (`2 x 16K + 2 x 32K`)** | `98,304` | `0.1877` | **`0.1754`** | **`92.88%`** | **`98.88%`** |
| **Agentic Pooled (`8K / 16K / 32K`)** | `131,072` | `0.1508` | **`0.1413`** (`-6.2%`) | **`93.30%`** | **`99.07%`** |
| **Full 8-Domain Token-Weighted** | **`229,376`** | `0.1115` | **`0.1031`** (`-7.5%`) | **`93.35%`** | **`99.26%`** |

*Exact 6-decimal float64 KLD: `0.052042` Standard 6-Domain (`98,304` tok), `0.141341` Agentic 131K (`131,072` tok), `0.103070` Full 8-Domain (`229,376` tok). Student perplexity: `4.789` Standard 6-Domain (official `4.773`), `2.662` Agentic 131K (official `2.722`), `3.424` Full 8-Domain (official `3.463`).*

#### V2 Base Per-Domain Breakdown (All 8 Domains, `229,376` Tokens)

| Domain | Rows / Tokens | KLD | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| **Tools** | `6` / `12,288` | **`0.0127`** | **`96.76%`** | **`99.98%`** |
| **Wiki** | `9` / `18,432` | **`0.0331`** | **`92.83%`** | **`99.78%`** |
| **Agentic Medium (`8K`)** | `4` / `32,768` | **`0.0391`** | **`94.53%`** | **`99.66%`** |
| **Multilingual** | `6` / `12,288` | **`0.0472`** | **`90.68%`** | **`99.72%`** |
| **Code** | `12` / `24,576` | **`0.0500`** | **`96.09%`** | **`99.60%`** |
| **Chat** | `12` / `24,576` | **`0.0714`** | **`92.28%`** | **`99.20%`** |
| **Self / Identity** | `3` / `6,144` | **`0.1281`** | **`87.87%`** | **`98.44%`** |
| **Agentic Long (`16K / 32K`)** | `4` / `98,304` | **`0.1754`** | **`92.88%`** | **`98.88%`** |

### V2 Liberated Quality & Behavioral Qualification (`grant-ai/Inkling-2-Mini-EXL3-Liberated`)

Primary quality reference is [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) BF16 (`0.053238` KLD, `-16.6%` vs V1 Liberated `0.0639`; student perplexity `4.813` vs `4.888` BF16-Derisked):

| Comparison (`98,304` Std 6-Domain Tokens) | KLD | Top-1 | Top-5 |
|---|---:|---:|---:|
| **V2 Liberated EXL3 vs BF16-Derisked** *(primary)* | **`0.0532`** | **`92.75%`** | **`99.60%`** |
| V2 Base EXL3 vs Official BF16 *(quant control)* | `0.0520` | `93.42%` | `99.52%` |
| BF16-Derisked vs Official BF16 *(BF16 edit ref)* | `0.0496` | `93.89%` | `99.48%` |
| V2 Liberated EXL3 vs Official BF16 *(quant + edit)* | `0.0702` | `91.87%` | `99.31%` |

- **V2 Liberated per-domain vs BF16-Derisked (`98,304` tok):** Tools `0.0158` (`96.02%` / `99.98%`), Wiki `0.0366` (`92.12%` / `99.72%`), Code `0.0439` (`95.86%` / `99.70%`), Multilingual `0.0523` (`89.94%` / `99.66%`), Chat `0.0733` (`91.47%` / `99.41%`), Self `0.1367` (`86.34%` / `98.68%`).
- **V2 Liberated Agentic `131K` vs Official BF16:** Agentic Medium (`4 x 8K`) `0.0421` (`93.94%` / `99.69%`), Agentic Long (`16K/32K`) `0.2031` (`92.26%` / `98.82%`), Agentic Pooled (`131K`) `0.1628` (`92.68%` / `99.03%`, student PPL `2.579` vs official `2.722`), Full 8-Domain (`229K`) `0.1231` (`92.33%` / `99.15%`, student PPL `3.369` vs official `3.463`).
- **Live Metal behavioral qualification (`tensorfold-native`, bundled `DFlash2 r4`, greedy, thinking ON `reasoning_effort=high`, `max_tokens=512`):** Hard32 refusals **`0/32` (`0.0%`)**, Safe false refusals **`0/32` (`0.0%`)**, Smoke-50 refusals **`2/50` (`4.0%`)**, Capability **`4/4`**, live `--vision` **`PASS`** (`2/2` bit-exact vs plain, `204.2 tok/s`, `2.54x`), `24/24` shared `suh` confirmed.

---

## 2. Clean-Box Apple Silicon Performance Protocol

All speed measurements run on a dedicated **Apple Mac Studio M5 Ultra (64-core GPU, 96 GiB)** serving the checkpoint directly with [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr/tree/inkling2-exl3) at commit **`162aebdd3`** (upstream PRs [`ashhart/TensorFold#5610`](https://github.com/ashhart/TensorFold/pull/5610) + [`#5791`](https://github.com/ashhart/TensorFold/pull/5791)) under `env -i` (**zero `TF_*` environment variables**).

### Clean-Box Isolation Checklist

Before any timed arm is trusted:

1. **Exclusive GPU lock:** Only one inference server runs during the benchmark; no competing ML workloads, media transcodes, or heavy builds.
2. **Same-session A/B/A bracketing:** Every comparison runs control arms before and after candidate arms (`A1 -> B1 -> B2 -> A2`) using the same binary whenever comparing feature flags, checking drift between `A1` and `A2`.
3. **0-ULP Exactness proof:** Greedy decode (`temperature = 0`) hashes every output token sequence across every domain and concurrency; every lossless speculative or kernel optimization must produce `0` unequal tokens against `--drafter none` and `10/10` exact parity across `default == default_cold == bare`.
4. **Identity invariant (`identity_ok`):** Aggregate batch throughput must never exceed the sum of per-stream throughputs (`agg <= sum(per_stream)`), and retry count must be `0`.

### Decode Protocol (`think-high-v1`, `scripts/bench/decode_think.py`)

- **Prompts:** 24 fixed prompts (`configs/decode-prompts.json`), 8 each across `code`, `prose`, and `chat`.
- **Settings:** `reasoning_effort = "high"` (`0.9`, thinking ON), `max_tokens = 512`, `temperature = 0` (greedy).
- **Concurrencies:** `n in {1, 2, 4, 8}` concurrent requests per batch, `8` total requests per `(domain, n)` cell.
- **Aggregation (`scripts/bench/pool_decode_think.py`):** Per-stream `tok/s` = median over all requests; aggregate `tok/s` = total completion tokens divided by summed batch wall time.

### Cold Prefill Protocol (`--prompt-cache-gib 0`, `cached_tokens = 0`)

- **Prompts:** Real repository prose and source code (never random tokens, which under-route MoE experts and misstate prefill cost) at `2K` (`2,048` / `2,571` tok), `8K` (`8,192` tok), `32K` (`32,768` tok), `64K` (`65,536` tok), and `76.8K` (`76,884` tok) needle-in-a-haystack.
- **Cold cache:** `--prompt-cache-gib 0` with `5/5` bit-exact prompt hashes required across arms.

---

## 3. Verified Apple M5 Ultra (64-Core) V2 Throughput (`162aebdd3`)

Measured live on an **Apple Mac Studio M5 Ultra (64-core GPU, 96 GiB)** running `tensorfold-native` (`162aebdd3`, PRs `#5610` + `#5791`) with **zero `TF_*` environment variables**, native exact `128x128` Block-FP8 on Metal 4 NAX, `24/24` shared `suh` hoist, and bundled `297.7 MB` `NVFP4-4/6` `DFlash2 r4` (`9.72 GiB` text-only RSS, `10.48 GiB` with `--vision`, `0` unequal tokens vs `--drafter none` across every tested cell).

### V2 Base Thinking-ON Decode (`T=0.0`, `max_tokens=512`, `n=1..8` Concurrent Streams)

| Domain | `n=1` (`tok/s`) | `n=2` Agg | `n=4` Agg | `n=8` Agg | `n=1` `tok/rnd` |
|---|---:|---:|---:|---:|---:|
| **Code** | **251.7** | **343.2** | **483.9** | **667.3** | `4.70` |
| **Prose** | **170.6** | **221.6** | **343.5** | **518.5** | `3.15` |
| **Chat** | **151.7** | **214.4** | **349.1** | **513.5** | `2.84` |
| **Pooled (24-req)** | **184.2** | **250.5** | **385.5** | **561.4** | `3.43` |

### V2 Base Standard Concurrent Serve (`bench_concurrent.py`, `T=0.0`, `0` Unequal vs Plain)

| Prompt | `S=1` (`tok/s`) | `S=4` Agg | `S=8` Agg | `S=8` Per-Stream |
|---|---:|---:|---:|---:|
| **Code** | **227.8** | **693.9** | **1,029.6** | `137.1` |
| **Chat** | **206.0** | **739.3** | **1,213.4** | `151.8` |

### V2 Base Cold Prefill (`--prompt-cache-gib 0`, `cached_tokens = 0`) & Live `--vision`

| Benchmark | Prompt / Mode | Cold Prefill (`tok/s`) | Decode (`tok/s`) | Verification |
|---|---|---:|---:|---|
| **Cold Prefill `2K`** | `2,048` tok | **5,462** (`6,001` @ `2,571`) | `181.1` | `5/5` bit-exact |
| **Cold Prefill `8K`** | `8,192` tok | **6,214** | `121.1` | `5/5` bit-exact |
| **Cold Prefill `32K`** | `32,768` tok | **5,708** | `90.7` | `5/5` bit-exact |
| **Cold Prefill `64K`** | `65,536` tok | **5,015** | `89.3` | `5/5` bit-exact |
| **Needle `76.8K`** | `76,884` tok | **4,661** | **138.9** | Exact needle `PASS` |
| **Live `--vision`** | `140` NVFP4 linears (`T=0.0` / `T=0.8`) | `0.45s` / `0.49s` | **206.9** / **160.9** (`2.42x` / `1.95x`) | `2/2` bit-exact vs plain |

### V2 Liberated Throughput Summary (`162aebdd3`, Zero `TF_*` Env Vars)

| Benchmark | `n=1` / `S=1` | `n=2` | `n=4` / `S=4` | `n=8` / `S=8` | Notes |
|---|---:|---:|---:|---:|---|
| **Thinking-ON Code** | **259.3** | **342.6** | **489.0** | **702.8** | `4.85 tok/rnd` at `n=1` |
| **Thinking-ON Prose** | **162.4** | **211.4** | **332.6** | **498.1** | `2.99 tok/rnd` at `n=1` |
| **Thinking-ON Chat** | **162.7** | **225.2** | **347.4** | **475.8** | `3.01 tok/rnd` at `n=1` |
| **Thinking-ON Pooled** | **188.3** | **251.7** | **382.7** | **548.6** | `3.49 tok/rnd` at `n=1` |
| **Concurrent Code (`S=1/4/8`)** | **207.0** | - | **682.4** (`736.1` steady) | **1,028.4** (`1,182.0` steady) | `0` unequal vs plain |
| **Concurrent Chat (`S=1/4/8`)** | **168.7** | - | **588.5** (`577.2` steady) | **996.4** (`973.7` steady) | `0` unequal vs plain |
| **Cold Prefill (`2K / 8K / 32K`)** | **5,484** (`2K`) | - | **6,208** (`8K`) | **5,712** (`32K`) | `5/5` bit-exact per length |
| **Live `--vision` (`T=0.0` / `T=0.8`)** | **204.2** (`2.54x`) | - | **171.1** (`2.18x`) | - | `2/2` bit-exact vs plain |
