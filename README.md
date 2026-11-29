# Inkling-2-Mini-EXL3

Reproducible quantization, KL healing, Block-FP8 dense packing, NVFP4 DFlash2 speculative-drafter training, and float64 evaluation pipeline for **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)**.

This repository turns [Thinking Machines Lab's `Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B looped Mixture-of-Experts VLM) and [Inco AI's `Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) into a single **`9.41 GiB` (`10.10 GB`) all-in checkpoint** built to run directly in [TensorFold](https://github.com/ashhart/TensorFold) on Apple Silicon:

- **Sensitivity- & loop-aware `2.49 bpw` EXL3 MoE experts (`7.17 GiB`):** Per-(layer, projection) bit allocation using loop-visit-aware Hessians (layers `6–17` execute three times per token) under a strict single-codebook `mcg` schedule (`4,864` matrices at `K=2`, `4,352` at `K=3`, `2.4931 bpw` measured). Zero mixed-codebook fallbacks and zero mixed-K layers.
- **Baked Block-FP8 dense + vision weights (`1.85 GiB`):** `1×128` row-wise OCP FP8 E4M3FN for token embeddings (`model.llm.embed`) to isolate high-magnitude outlier rows, and `128×128` Block-FP8 E4M3FN for all `24×6` attention projections, `unembed`, and `140` vision linears. Norms, routers, convolutions, attention sinks, and biases stay untouched BF16/FP32.
- **KL healing against BF16 + 24/24 shared rotation scales:** Two-stage straight-through Block-FP8 QAT and EXL3 `suh`/`svh` scale distillation against BF16 teacher logits (`3.27M` zero-overlap tokens, EXL3 trellis codes frozen), followed by per-layer mean regularization of `gate_proj.suh` and `up_proj.suh` across all 128 experts so **24/24 layers** retain single-rotation input hoisting (`TF_EXL3_ROT_HOIST=1`).
- **Bundled NVFP4 DFlash2 `r3` drafter + refreshed 32K shortlist (`425 MiB`):** Fine-tuned on the healed quantized trunk's own hidden taps `{5, 23, 41, 48}` with exact ModelOpt NVFP4 QAT and confidence calibration (`L_cal`), paired with a refreshed `df2-vocab-32k.u32` shortlist (`99.31%` holdout top-1 coverage). The slower `636 MiB` `mtp.safetensors` head is dropped.

---

## Quality at a Glance (Float64 Teacher-Forced KL Evaluation)

Evaluated across **8 domains / `229,376` tokens** (`0%` training overlap) against the official `thinkingmachines/Inkling-2-Mini` release checkpoint (unpacked losslessly to BF16, `KL = 0.0000`) in float64 across the full `200,058`-token unpadded vocabulary (adapted from [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD)). Two-stage KL healing reduced standard 6-domain KLD by `15.4%` (`0.0698` -> `0.0591`, student perplexity `4.764` vs official `4.773`) while keeping `24/24` layers eligible for hoisted rotation fusion in a **`10.10 GB` (`9.41 GiB`) all-in footprint** (`2.10x` smaller than official `20.19 GB` + `0.99 GB` DFlash2). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for per-domain breakdowns and methodology.

| Split | Tokens | KLD | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| **Standard 6-Domain (`48 × 2K`)** | `98,304` | **0.0591** | **92.58%** | **99.49%** |
| **Agentic Medium (`4 × 8K`)** | `32,768` | **0.0401** | **94.46%** | **99.70%** |
| **Agentic Long (`2 × 16K + 2 × 32K`)** | `98,304` | **0.1877** | **92.27%** | **98.70%** |
| **Full 8-Domain Token-Weighted** | **`229,376`** | **0.1115** | **92.71%** | **99.18%** |

---

## Requirements & Quick Start

- **Apple Silicon Mac** (macOS, MLX `>= 0.32.4`) for EXL3 quantization, CPU Stage 2 Design B baking, and float64 MLX evaluation.
- **CUDA GPU** (A100 40 GB / Blackwell 96 GB or equivalent) for optional KL healing and DFlash2 `r3` NVFP4 QAT training.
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

### Reproducible Pipeline Summary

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

# 4. Generate (or reuse pinned configs/alloc-mcg-2.50bpw-perproj.json) single-codebook bit schedule
python scripts/04_sensitivity_alloc.py --target-bpw 2.50 --codebook mcg \
  --out ./work/alloc-mcg-2.50bpw-perproj.json

# 5. Quantize all 9,216 routed expert matrices to all-mcg EXL3 (2.4931 bpw)
python scripts/05_quantize_exl3.py \
  --model-dir ./work/Inkling-2-Mini \
  --hessians ./work/hessians/inkling2-layerwise.npz \
  --k-map configs/alloc-mcg-2.50bpw-perproj.json \
  --codebook mcg \
  --pack-dir ./work/packs/inkling2-exl3-raw

# 6. Bake Stage 2 Design B (1x128 FP8 embed + 128x128 Block-FP8 dense + NVFP4 DFlash2)
python scripts/07_bake_design_b.py \
  --exl3-pack ./work/packs/inkling2-exl3-raw \
  --bf16-model ./work/Inkling-2-Mini \
  --dflash2-src ./work/dflash2-r3 \
  --dflash2-vocab ./work/dflash2-r3/df2-vocab-32k.u32 \
  --out-dir ./work/packs/stage2-preheal

# 7. Patch KL-healed dense + EXL3 scales and apply 24/24 shared gate/up suh mean hoist
python scripts/06_patch_healed_and_hoist_suh.py \
  --base-pack ./work/packs/stage2-preheal \
  --healed-dense ./work/healing/best_healed_dense.safetensors \
  --healed-scales ./work/healing/best_healed_exl3_scales.safetensors \
  --hoist-suh-mean \
  --out-pack ./work/packs/Inkling-2-Mini-EXL3

# 8. Verify structure, single-codebook mcg, 24/24 shared suh, and float64 KL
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

### Serving with TensorFold

Download the pre-built checkpoint directly from Hugging Face and serve it with our [TensorFold fork (`inkling2-exl3`)](https://github.com/grantoverton/TensorFold-pr/tree/inkling2-exl3) (upstream PR: [ashhart/TensorFold#5610](https://github.com/ashhart/TensorFold/pull/5610), gate: [#4475](https://github.com/ashhart/TensorFold/issues/4475)):

```bash
hf download grant-ai/Inkling-2-Mini-EXL3 --local-dir ~/models/Inkling-2-Mini-EXL3
git clone -b inkling2-exl3 https://github.com/grantoverton/TensorFold-pr.git TensorFold
cd TensorFold && zig build native -Doptimize=ReleaseFast
./zig-out/native/bin/tensorfold-native serve ~/models/Inkling-2-Mini-EXL3 --port 8080 --parallel 8
```

The bundled NVFP4 `dflash2/` drafter, `df2-vocab-32k.u32` shortlist, and Metal fast-path kernels activate automatically with zero environment flags required.

---

## Documentation & Tests

This repository is the long-form technical companion to the [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) model card:

- [docs/METHOD.md](docs/METHOD.md) — Step-by-step recipe: unpack verification, loop-aware Hessians, RMSNorm-invariant bit allocation, Block-FP8 baking, KL healing + 24/24 `suh` mean hoist, NVFP4 DFlash2 `r3` QAT + `L_cal` + 32K shortlist refresh, and what we kept vs. rejected.
- [docs/ENGINE-OPTIMIZATION.md](docs/ENGINE-OPTIMIZATION.md) — Metal kernel stack architecture for Apple Silicon (hoisted EXL3 trellis, Block-FP8 -> Q8 dense, GQA3 attention, prefill Wave 11–12b NAX, DFlash2 tree verify), clean A/B post-mortem of rejected levers, and the clean path to the upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) PR series.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Clean-box Apple M5 Ultra (64-core) benchmark protocol, prompt sets, Float64 Teacher-Forced KL Evaluation results across 8 domains / 229,376 tokens, and throughput tables.
- [docs/PACK-FORMAT.md](docs/PACK-FORMAT.md) — Exact on-disk tensor layout, scale schemas, and `checkpoint.json` specification.

Run the local CPU test suite (OCP E4M3FN `1×128` / `128×128`, ModelOpt NVFP4 round-trip, allocator invariants, and `suh` mean hoist verification):

```bash
pytest tests/
```

---

## Credits & Acknowledgments

### Upstream Models
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines Lab, Apache-2.0) — base multimodal looped MoE model.
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** (Inco AI / `z-lab/dflash`, Apache-2.0) — upstream DFlash2 block-diffusion drafter fine-tuned and quantized for the bundled NVFP4 sidecar.

### Individuals, Engines & Tooling
- **Vic ([`vcruz305` on Hugging Face](https://huggingface.co/vcruz305) / [`vcruz305/Top-and-KLD`](https://github.com/vcruz305/Top-and-KLD))** — SAGE EXL3 quantization design inspiration and the `Top-and-KLD` float64 teacher-forced evaluation contract used for cross-quant quality scoring.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)** — Apple Silicon Metal/Zig inference engine and native Inkling-2-Mini EXL3/DFlash2 runtime.
- **[`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve)** — Apple Silicon Metal kernel, prefill/verify attention, speculative-decoding ideas, and the `llmprobe` benchmark harness.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — long-context split-K attention, decode-once prefill tiling, and Metal dispatch/occupancy patterns.
- **[`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)** — EXL3 trellis quantization format and MCG codebook quantizer.
- **[`0xSero`](https://github.com/0xSero) ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill))** — roofline and noise-controlled A/B benchmarking workflow adapted for Apple Silicon kernel optimization.
- **[`Blackfrost-AI`](https://huggingface.co/Blackfrost-AI)** ([GitHub](https://github.com/Blackfrost-AI)) — technical advisory.

---

## License

Apache-2.0 ([LICENSE](LICENSE)), matching upstream `thinkingmachines/Inkling-2-Mini` and `incoai/Inkling-2-Mini-DFlash2`.
