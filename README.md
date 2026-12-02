# Inkling-2-Mini-EXL3

Reproducible V2 quantization, zero-bandwidth budget reallocation, mixed-length KL healing, exact `128x128` Block-FP8 dense packing, `NVFP4-4/6` vision and `DFlash2 r4` drafter baking, and float64 evaluation pipeline for **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** and its liberated derivative **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)**.

This repository turns [Thinking Machines Lab's `Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` total, `3.4B` active, `5.4B` effective active looped MoE VLM) and [Inco AI's `Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) into a single **`10.08 GB` (`9.39 GiB`) all-in V2 checkpoint** built for exact native Apple Silicon Metal execution in [TensorFold](https://github.com/ashhart/TensorFold) while staying portable to NVIDIA EXL3 ecosystems:

- **V2 `2.67 bpw` all-`mcg` EXL3 MoE experts (`8.14 GB` / `7.58 GiB`):** Reinvests `531.7 MB` saved from zero-decode-bandwidth components into upgrading all 12 non-looped `down_proj` layers (`L00..05`, `L18..23`, `1,536` matrices) from `K=2` to `K=3` `mcg`, yielding `5,888` `K=3` (all 24 `down_proj` layers + looped `L07..17` `gate`/`up`) and `3,328` `K=2` expert matrices (`2.64 bpw` nominal trellis / `2.67 bpw` effective) with `24/24` shared `gate_proj.suh` and `up_proj.suh` rotation scales.
- **Exact `128x128` Block-FP8 dense + `EXL3-K4` embeddings (`1.42 GB`) + `NVFP4-4/6` vision (`0.18 GB`):** All `145` LLM dense attention projections and `unembed.weight` stay in exact `128x128` OCP E4M3FN Block-FP8 for native Metal 4 NAX execution (zero lossy dense Q8 fallback, zero BF16 dense expansion). Token embeddings (`model.llm.embed`) use row-local `EXL3-K4 mcg` (`23.44 dB` SQNR, saving `245.6 MB`) and all `140` vision linears use `NVFP4-4/6` (`>= 21.16 dB` SQNR, saving `138.1 MB`).
- **Mixed-length (`1K/4K/8K`) KL healing + `24/24` shared `suh`:** Teacher-forced KL distillation against `thinkingmachines/Inkling-2-Mini` on a zero-eval-overlap curriculum (65% `1K` 6-domain + 35% `4K/8K` multi-turn agentic, code, and tool trajectories across 11 domains) cuts Standard 6-Domain KLD `-11.9%` vs V1 (`0.0591 -> 0.0520`), Agentic `131K` KLD `-6.2%` (`0.1508 -> 0.1413`), and Full 8-Domain KLD `-7.5%` (`0.1115 -> 0.1031`) while keeping `24/24` shared `suh` intact.
- **Bundled `297.7 MB` `NVFP4-4/6` `DFlash2 r4` drafter + `32K` shortlist (`284.0 MiB` total):** Student-aligned on the V2 trunk with mixed short and long-context QAT (`ep2.0-ema` selected, `3.79 tok/rnd` holdout NVFP4 acceptance, `3.81 tok/rnd` agentic-long, `4.93 tok/rnd` code, `0.0343` ECE). Candidate-selector codebooks use `NVFP4-4/6` (`21.21 / 21.19 dB` SQNR, saving `148.0 MB` vs `r3`) while conv kernel projections remain BF16; `mtp.safetensors` is dropped.

---

## Published V2 Checkpoints & Liberation Adapter

| Artifact | Footprint | Primary Float64 Quality | Purpose |
|---|---:|---|---|
| **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** | **`10.08 GB`** (`9.39 GiB`) | **`0.0520`** Std6 KLD (`93.42%` top-1 / `99.52%` top-5), **`0.1413`** Agentic 131K KLD vs Official BF16 | Base V2 `2.67 bpw` EXL3 multimodal checkpoint with bundled `DFlash2 r4` |
| **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)** | **`10.08 GB`** (`9.39 GiB`) | **`0.0532`** Std6 KLD (`92.75%` top-1 / `99.60%` top-5) vs [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked); `0/32` Hard32, `0/32` Safe, `2/50` Smoke-50, `4/4` Cap | Surgical end-state Ablagent DWM (`alpha = 2.5`) + refusal-subspace-protected KL healing |
| **[`Ablagent` EXL3 + Block-FP8 Adapter](https://github.com/grantoverton/Ablagent/tree/feat/exl3-blockfp8-inkling2)** | Source branch | Applies [Blackfrost-AI/Ablagent](https://github.com/Blackfrost-AI/Ablagent) DWM directly to end-state EXL3 + `128x128` Block-FP8 weights | Reproducible in-place liberation adapter for `Inkling-2-Mini-EXL3` |

---

## Quality & Speed at a Glance

### Float64 Teacher-Forced KLD vs Official `thinkingmachines/Inkling-2-Mini` (`229,376` Tokens)

Evaluated in **float64** across all `200,058` unpadded vocabulary logits (`0%` training overlap, adapted from [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD)). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for per-domain breakdowns and V2 Liberated results.

| Split | Tokens | V1 KLD | V2 KLD | V2 Top-1 | V2 Top-5 |
|---|---:|---:|---:|---:|---:|
| **Standard 6-Domain (`48 x 2K`)** | `98,304` | `0.0591` | **`0.0520`** (`-11.9%`) | **`93.42%`** | **`99.52%`** |
| **Agentic Medium (`4 x 8K`)** | `32,768` | `0.0401` | **`0.0391`** | **`94.53%`** | **`99.66%`** |
| **Agentic Long (`2 x 16K + 2 x 32K`)** | `98,304` | `0.1877` | **`0.1754`** | **`92.88%`** | **`98.88%`** |
| **Agentic Pooled (`8K / 16K / 32K`)** | `131,072` | `0.1508` | **`0.1413`** (`-6.2%`) | **`93.30%`** | **`99.07%`** |
| **Full 8-Domain Token-Weighted** | **`229,376`** | `0.1115` | **`0.1031`** (`-7.5%`) | **`93.35%`** | **`99.26%`** |

### Verified Apple M5 Ultra (64-Core GPU) 0-ULP Throughput (`162aebdd3`, Zero `TF_*` Env Vars)

Measured live on an **Apple Mac Studio M5 Ultra (64-core GPU, 96 GiB)** running `tensorfold-native` (`162aebdd3`, upstream PRs [`ashhart/TensorFold#5610`](https://github.com/ashhart/TensorFold/pull/5610) + [`#5791`](https://github.com/ashhart/TensorFold/pull/5791); [`v1.3.8`](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8) ships `#5610` + `#5882` out of the box and `#5791` is queued for `v1.3.9`) with native exact `128x128` Block-FP8 on Metal 4 NAX, `24/24` shared `suh` hoist, and bundled `NVFP4-4/6` `DFlash2 r4` (`9.72 GiB` text-only RSS, `10.48 GiB` with `--vision`, `0` unequal tokens vs `--drafter none` across every tested cell):

- **Thinking-ON Decode (`T=0.0`, `max_tokens=512`, `n=1 / 2 / 4 / 8`):** Code **`251.7 / 343.2 / 483.9 / 667.3 tok/s`** (`4.70 tok/rnd` at `n=1`), Pooled **`184.2 / 250.5 / 385.5 / 561.4 tok/s`** (`3.43 tok/rnd`).
- **Concurrent Serve (`bench_concurrent.py`, `T=0.0`, `S=1 / 4 / 8`):** Code **`227.8 / 693.9 / 1,029.6 tok/s`** (`137.1` per-stream at `S=8`), Chat **`206.0 / 739.3 / 1,213.4 tok/s`** (`151.8` per-stream at `S=8`).
- **Cold Prefill (`--prompt-cache-gib 0`):** **`5,462 tok/s`** (`2K`, `6,001` @ `2,571`), **`6,214 tok/s`** (`8K`), **`5,708 tok/s`** (`32K`), **`5,015 tok/s`** (`64K`), **`4,661 tok/s`** (`76.8K` needle `PASS`, `138.9 tok/s` decode).
- **Live `--vision` (`140` NVFP4 linears):** **`206.9 tok/s`** (`2.42x`, `T=0.0`) / **`160.9 tok/s`** (`1.95x`, `T=0.8`), `2/2` bit-exact vs plain.

---

## Requirements & Quick Start

- **Apple Silicon Mac** (macOS, MLX `>= 0.32.4`) for EXL3 quantization, CPU/Metal V2 zero-BW baking, and float64 MLX evaluation.
- **CUDA or Apple Silicon GPU** for optional mixed-length KL healing and `DFlash2 r4` QAT training.
- **Python `3.11+`** (`uv` recommended).

```bash
git clone https://github.com/grantoverton/Inkling-2-Mini-EXL3.git
cd Inkling-2-Mini-EXL3

# Core CPU tooling + unit tests
uv venv && uv pip install -e ".[dev]"

# On Apple Silicon (adds MLX, mlx-lm, ponyexl3 for quantization and eval)
uv pip install -e ".[apple,dev]"

# Download upstream base checkpoints
hf download thinkingmachines/Inkling-2-Mini \
  --revision 1fb4134b9a74f9681054f4ef82e4bf1f458a2337 \
  --local-dir ./work/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 \
  --local-dir ./work/Inkling-2-Mini-DFlash2
```

### Reproducible V2 Pipeline Summary

Full step-by-step details and hyperparameters live in [docs/METHOD.md](docs/METHOD.md).

```bash
# 1. Build disjoint calibration & 48x2048 evaluation splits
python scripts/01_build_data.py --model-dir ./work/Inkling-2-Mini --out-dir ./work/data

# 2. Prove lossless NVFP4/MXFP8 -> FP32 expert unpack (KL = 0.0000)
python scripts/02_check_unpack.py --model-dir ./work/Inkling-2-Mini --out ./work/unpack-check.json

# 3. Capture loop-visit-aware Hessians (layers 6-17 summed over all 3 visits)
python scripts/03_capture_hessians.py \
  --model-dir ./work/Inkling-2-Mini --data ./work/data/calib \
  --out ./work/hessians/inkling2-layerwise.npz

# 4. Quantize all 9,216 routed expert matrices using the pinned V2 2.67 bpw all-mcg schedule
#    (or upgrade an existing V1 2.50 bpw pack incrementally via scripts/05b_upgrade_nl_down_proj_k3.py)
python scripts/05_quantize_exl3.py \
  --model-dir ./work/Inkling-2-Mini \
  --hessians ./work/hessians/inkling2-layerwise.npz \
  --k-map configs/alloc-mcg-2.67bpw-v2-perproj.json \
  --codebook mcg \
  --pack-dir ./work/packs/inkling2-exl3-v2-raw

# 5. Bake Stage 2 dense Block-FP8 + bundled DFlash2, then apply V2 zero-BW re-encoding
#    (EXL3-K4 mcg embed + 140 NVFP4-4/6 vision linears + NVFP4-4/6 DFlash2 codebooks)
python scripts/07_bake_design_b.py \
  --exl3-pack ./work/packs/inkling2-exl3-v2-raw \
  --bf16-model ./work/Inkling-2-Mini \
  --dflash2-src ./work/dflash2-r4 \
  --dflash2-vocab ./work/dflash2-r4/df2-vocab-32k.u32 \
  --out-dir ./work/packs/v2-preheal

python scripts/07b_bake_v2_zero_bw.py \
  --pack-dir ./work/packs/v2-preheal \
  --use-viterbi-gpu

# 6. Patch mixed-length KL-healed dense + EXL3 scales and enforce 24/24 shared gate/up suh hoist
python scripts/06_patch_healed_and_hoist_suh.py \
  --base-pack ./work/packs/v2-preheal \
  --healed-dense ./work/healing/best_healed_dense.safetensors \
  --healed-scales ./work/healing/best_healed_exl3_scales.safetensors \
  --hoist-suh-mean \
  --out-pack ./work/packs/Inkling-2-Mini-EXL3

# 7. Verify V2 structure, 5,888 K=3 + 3,328 K=2 mcg, 24/24 shared suh, and float64 KLD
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

### Serving with TensorFold (`v1.3.8+`)

Download either pre-built V2 checkpoint directly from Hugging Face and serve it with official **[TensorFold `v1.3.8+`](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8)** (ships [`#5610`](https://github.com/ashhart/TensorFold/pull/5610) + [`#5882`](https://github.com/ashhart/TensorFold/pull/5882) out of the box; follow-on `v1.3.9` speed/RAM PRs: [`#5791`](https://github.com/ashhart/TensorFold/pull/5791), [`#5897`](https://github.com/ashhart/TensorFold/pull/5897), [`#5905`](https://github.com/ashhart/TensorFold/pull/5905)):

```bash
# 1. Install or upgrade TensorFold v1.3.8+ (prebuilt Apple Silicon binary; no Zig/Xcode/Python required)
brew install ashhart/tensorfold/tensorfold   # or: brew upgrade tensorfold

# 2. Download Base V2 checkpoint (10.08 GB all-in; substitute grant-ai/Inkling-2-Mini-EXL3-Liberated for Liberated V2)
hf download grant-ai/Inkling-2-Mini-EXL3 --local-dir ~/models/Inkling-2-Mini-EXL3

# 3. Serve on an OpenAI-compatible endpoint (DFlash2 r4 + RAM-aware Metal fast paths load automatically)
tensorfold serve ~/models/Inkling-2-Mini-EXL3 --port 8080 --vision
```

Zero `TF_*` environment variables are required on 16 GB, 24 GB, 36 GB, or 96+ GB Macs. TensorFold `v1.3.8+` sizes prefill chunks (`128` / `512` / `4096`), KV margins, and stream-state lane caps automatically to host RAM (omit `--vision` on 16 GB Macs for maximum context, or pass `--parallel 8` on 24 GB+ Macs). Prebuilt `macos-arm64` release archives are also available on the [v1.3.8 release page](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8).

---

## Documentation & Tests

This repository is the long-form technical companion to the [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) and [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated) model cards:

- [docs/METHOD.md](docs/METHOD.md): Step-by-step V2 recipe: unpack verification, loop-aware Hessians, V2 `2.67 bpw` bit allocation, zero-BW budget reallocation (`EXL3-K4` embed, `NVFP4-4/6` vision & DFlash2 codebooks), mixed-length `1K/4K/8K` KL healing + `24/24` shared `suh`, `DFlash2 r4` QAT, V2 Liberated end-state DWM, and what we kept vs. rejected.
- [docs/ENGINE-OPTIMIZATION.md](docs/ENGINE-OPTIMIZATION.md): Metal kernel stack for Apple Silicon (hoisted EXL3 trellis, native exact `128x128` Block-FP8 NAX dense/unembed, V2 zero-BW loaders, 0-ULP prefill & decode speedups in PRs `#5610` and `#5791`, `-2.01 GB` scratch RAM savings, 16 GiB lane-pool safety cap, and A/B post-mortem of rejected levers).
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): Clean-box Apple M5 Ultra (64-core) `162aebdd3` 0-ULP throughput tables, Float64 Teacher-Forced KL Evaluation across 8 domains / `229,376` tokens for both V2 Base and V2 Liberated, and V2 Liberated behavioral receipts.
- [docs/PACK-FORMAT.md](docs/PACK-FORMAT.md): Exact V2 on-disk tensor layout, `EXL3-K4` / `128x128` Block-FP8 / `NVFP4-4/6` scale schemas, and `checkpoint.json` specification.

Run the local CPU test suite (OCP E4M3FN `1x128` / `128x128`, ModelOpt `NVFP4` & `NVFP4-4/6`, `EXL3-K4 mcg` embed round-trip, V1/V2 allocator invariants, `suh` mean hoist, and float64 KL scorer controls):

```bash
pytest tests/
```

---

## Credits & Acknowledgments

### Upstream Models
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines Lab, Apache-2.0): base multimodal looped MoE model.
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** (Inco AI / `z-lab/dflash`, Apache-2.0): upstream DFlash2 block-diffusion drafter fine-tuned and quantized for the bundled `NVFP4-4/6` `DFlash2 r4` sidecar.
- **[`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)** ([Blackfrost-AI's Ablagent](https://github.com/Blackfrost-AI/Ablagent)): DWM liberation methodology and BF16-Derisked reference for [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated).

### Individuals, Engines & Tooling
- **Vic ([`vcruz305` on Hugging Face](https://huggingface.co/vcruz305) / [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD)):** SAGE EXL3 quantization design inspiration and the `Top-and-KLD` float64 teacher-forced evaluation contract used for cross-quant quality scoring.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Apple Silicon Metal/Zig inference engine and native Inkling-2-Mini EXL3, exact Block-FP8, and DFlash2 runtime.
- **[`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve):** Apple Silicon Metal kernel, prefill/verify attention, speculative-decoding ideas, and the `llmprobe` benchmark harness.
- **[`jundot/omlx`](https://github.com/jundot/omlx):** long-context split-K attention, decode-once prefill tiling, and Metal dispatch/occupancy patterns.
- **[`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3):** EXL3 trellis quantization format and MCG codebook quantizer.
- **[`0xSero`](https://github.com/0xSero) ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)):** roofline and noise-controlled A/B benchmarking workflow adapted for Apple Silicon kernel optimization.
- **[`Blackfrost-AI`](https://huggingface.co/Blackfrost-AI)** ([GitHub](https://github.com/Blackfrost-AI)): Technical advisory and Ablagent DWM methodology.

---

## License

Apache-2.0 ([LICENSE](LICENSE)), matching upstream `thinkingmachines/Inkling-2-Mini` and `incoai/Inkling-2-Mini-DFlash2`.
