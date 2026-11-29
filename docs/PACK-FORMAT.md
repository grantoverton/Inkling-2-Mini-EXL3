# Pack Format Specification (`inkling2-mini-exl3-v1` + Stage 2 Design B)

Exact on-disk layout for [`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (`9.41 GiB` / `10.10 GB` all-in).

---

## Directory Layout

```text
Inkling-2-Mini-EXL3/
├── exl3-layer-00.safetensors ... exl3-layer-23.safetensors  # 24 EXL3 expert shards (7.17 GiB)
├── dense-00001.safetensors                                  # LLM dense: 146 FP8 + 500 BF16/F32 (1.663 GB)
├── dense-00002.safetensors                                  # Vision dense: 140 FP8 + BF16/F32 (0.321 GB)
├── dflash2/
│   ├── model.safetensors                                    # ModelOpt NVFP4 DFlash2 r3 (425 MiB)
│   ├── config.json                                          # DFlash2 config + NVFP4 quantization_config
│   └── df2-vocab-32k.u32                                    # Refreshed 32,768-token shortlist (131,072 B)
├── model.safetensors.index.json                             # Full 38,218-tensor shard index
├── quantization_config.json                                 # EXL3 per-module storage metadata (9,216 slots)
├── config.json                                              # Upstream config (quant_method: exl3, mtp_config removed)
├── checkpoint.json                                          # Sanitized admission manifest & healing provenance
├── tokenizer.json, tokenizer_config.json, chat_template.jinja,
│   generation_config.json, processor_config.json,
│   special_tokens_map.json, hf_quant_config.json, tiktoken/
└── README.md
```

`mtp.safetensors` is intentionally omitted (`mtp_dropped: true`) and replaced by the faster bundled `dflash2/` NVFP4 sidecar.

---

## 1. EXL3 MoE Expert Shards (`exl3-layer-00..23.safetensors`)

All 128 routed experts × 3 projections (`gate_proj`, `up_proj`, `down_proj`) × 24 layers (`9,216` modules) are stored in single-codebook `mcg` EXL3 format:

```text
model.llm.layers.{L}.mlp.experts.{e}.{proj}.trellis   I16  (in_tiles, out_tiles, 16 * K)
model.llm.layers.{L}.mlp.experts.{e}.{proj}.suh       F16  (in_features,)
model.llm.layers.{L}.mlp.experts.{e}.{proj}.svh       F16  (out_features,)
model.llm.layers.{L}.mlp.experts.{e}.{proj}.mcg       I32  () = 0xCBAC1FED
```

| Projection | `in_features` | `out_features` | `K=2` Trellis Shape | `K=3` Trellis Shape | Shared `suh` Across 128 Experts |
|---|---:|---:|---|---|---|
| `gate_proj` | `2304` | `1152` | `(144, 72, 32)` | `(144, 72, 48)` | **Yes (`24/24` layers, mean-regularized)** |
| `up_proj` | `2304` | `1152` | `(144, 72, 32)` | `(144, 72, 48)` | **Yes (`24/24` layers, mean-regularized)** |
| `down_proj` | `1152` | `2304` | `(72, 144, 32)` | `(72, 144, 48)` | Per-expert (fused into SwiGLU+rot) |

- **Bit histogram:** `4,864` modules at `K=2` (`L00–05`, `L18–23`, `L06 gate/up`), `4,352` modules at `K=3` (`L06 down`, `L07–17`), realized average **`2.4931 bpw`**.
- **Codebook invariant:** `9,216/9,216` carry `.mcg` (`0` `.mul1`), enabling TensorFold's register-resident codebook decode (`TF_INK_UNITS_CONST_CB=1`) and fast integer-K kernels across all 72 units.

---

## 2. Baked Block-FP8 Dense Shards (`dense-00001.safetensors`, `dense-00002.safetensors`)

Quantized dense linears store OCP FP8 E4M3FN weights alongside float32 inverse scales (`dequant = fp8_to_f32(weight) * weight_scale_inv`):

| Tensor Group | Module Count | Weight Dtype | Block Size | Scale Tensor (`F32`) |
|---|---:|---|---|---|
| `model.llm.embed.weight` | `1` | `F8_E4M3` `[201024, 2304]` | `1 × 128` (row-wise) | `model.llm.embed.weight_scale_inv` `[201024, 18]` |
| `model.llm.layers.{0..23}.attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.weight` | `144` | `F8_E4M3` | `128 × 128` | `<prefix>.weight_scale_inv` `[ceil(N/128), ceil(K/128)]` |
| `model.llm.unembed.weight` | `1` | `F8_E4M3` `[201024, 2304]` | `128 × 128` | `model.llm.unembed.weight_scale_inv` `[1571, 18]` |
| `model.visual.*` linears (`div128` or vision MLP/attn) | `140` | `F8_E4M3` | `128 × 128` | `<prefix>.weight_scale_inv` `[ceil(N/128), ceil(K/128)]` |
| Norms, routers, convs, attention sinks, loop controllers, biases, `patch_embedding`, `position_embedding` | `500` LLM + vision non-linears | Original `BF16` / `F32` | Unquantized | None |

---

## 3. Bundled NVFP4 DFlash2 Sidecar (`dflash2/`)

All `37` `div128` linear projections in `dflash2/model.safetensors` follow standard NVIDIA ModelOpt NVFP4 packing (`group_size = 16`):

```text
<prefix>.weight          U8       [N, K/2]   # low nibble = even col 2c, high nibble = odd col 2c+1 (E2M1)
<prefix>.weight_scale    F8_E4M3  [N, K/16]  # per-16-element local scale
<prefix>.weight_scale_2  F32      [1]        # global scale = max(max_abs / (6.0 * 448.0), 1e-30)
```

Dequantization formula: `val = e2m1(nibble) * e4m3(weight_scale) * weight_scale_2`.

The remaining `44` tensors (`10` `*_conv.kernel_projection.weight`, candidate selector codebooks, norms, and base kernels) remain BF16. `dflash2/df2-vocab-32k.u32` stores `32,768` little-endian `uint32` vocabulary IDs (`131,072` bytes) for fast shortlist draft-head evaluation.

---

## 4. `checkpoint.json` Contract

`scripts/07_bake_design_b.py` and `scripts/06_patch_healed_and_hoist_suh.py` write a self-contained `checkpoint.json` recording:
- `format`: `"inkling2-mini-exl3-v1"`
- `source` & `source_revision`: `thinkingmachines/Inkling-2-Mini` (`1fb4134b9a74f9681054f4ef82e4bf1f458a2337`)
- `bits_nominal` (`2.4931`), `bits_per_weight_measured` (`2.493068`), `k_histogram` (`{"2": 4864, "3": 4352}`)
- `mtp_dropped`: `true`
- `dense_quantization`, `dflash2`, and `healing` (including `"suh_shared_hoist": "24/24 layers shared gate_proj.suh & up_proj.suh (mean-regularized)"`)
- Zero local filesystem paths (verified by `scripts/11_verify_pack.py`).
