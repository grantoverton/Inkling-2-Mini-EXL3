# Pack Format Specification (V2: `2.67 bpw` EXL3 + Zero-BW Budget Reallocation)

Exact on-disk layout for V2 **[`grant-ai/Inkling-2-Mini-EXL3`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3)** and **[`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)** (`10.08 GB` / `9.39 GiB` all-in; exact `10,077,159,452` bytes).

---

## Directory Layout

```text
Inkling-2-Mini-EXL3/
├── exl3-layer-00.safetensors ... exl3-layer-23.safetensors  # 24 EXL3 expert shards (8.14 GB / 7.58 GiB)
├── dense-00001.safetensors                                  # LLM dense: EXL3-K4 embed + 145 Block-FP8 + 500 BF16/F32 (1.42 GB)
├── dense-00002.safetensors                                  # Vision dense: 140 NVFP4-4/6 linears + 282 BF16 (0.18 GB)
├── dflash2/
│   ├── model.safetensors                                    # NVFP4-4/6 DFlash2 r4: 37 linears + 2 codebooks + 42 BF16 (297.7 MB)
│   ├── config.json                                          # DFlash2 config + nvfp4_v2_zero_bw quantization_config
│   └── df2-vocab-32k.u32                                    # 32,768-token shortlist (131,072 B)
├── model.safetensors.index.json                             # Full 38,360-tensor shard index
├── quantization_config.json                                 # EXL3 per-module storage metadata (9,216 slots)
├── config.json                                              # Upstream config (quant_method: exl3, mtp_config removed)
├── checkpoint.json                                          # Sanitized admission manifest & healing provenance
├── SHA256SUMS                                               # SHA-256 verification manifest
├── tokenizer.json, tokenizer_config.json, chat_template.jinja,
│   generation_config.json, processor_config.json,
│   special_tokens_map.json, hf_quant_config.json, tiktoken/
└── README.md
```

`mtp.safetensors` is intentionally omitted (`mtp_dropped: true`) and replaced by the faster bundled `297.7 MB` `dflash2/` `NVFP4-4/6` sidecar.

---

## 1. EXL3 MoE Expert Shards (`exl3-layer-00..23.safetensors`)

All 128 routed experts x 3 projections (`gate_proj`, `up_proj`, `down_proj`) x 24 layers (`9,216` modules, `36,864` tensors) are stored in single-codebook `mcg` EXL3 format (`8,136,903,976` B = `8.14 GB` / `7.58 GiB`):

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
| `down_proj` | `1152` | `2304` | *(not used in V2)* | `(72, 144, 48)` | Per-expert (fused into SwiGLU+rot) |

- **Bit histogram:** `3,328` modules at `K=2` (`L00-L06`, `L18-L23` `gate_proj`/`up_proj`), `5,888` modules at `K=3` (all 24 `down_proj` layers + looped `L07-L17` `gate_proj`/`up_proj`), yielding **`2.64 bpw`** nominal trellis (`2.6389` mean `K`) / **`2.67 bpw`** effective including `suh`/`svh`/marker overhead.
- **Codebook invariant:** `9,216/9,216` carry `.mcg` (`0` `.mul1`), enabling TensorFold's register-resident codebook decode and fast integer-K kernels across all 72 expert units.

---

## 2. LLM Dense & Embedding Shard (`dense-00001.safetensors`, `1.42 GB` / `794` Tensors)

`dense-00001.safetensors` (`1,417,676,212` B) holds row-local `EXL3-K4 mcg` token embeddings alongside exact `128x128` OCP E4M3FN Block-FP8 dense/unembed linears (`dequant = fp8_to_f32(weight) * weight_scale_inv`) and `500` untouched BF16/F32 tensors:

| Tensor Group | Module Count | Weight Dtype & Shape | Scale / Auxiliary Tensors |
|---|---:|---|---|
| `model.llm.embed.*` (V2 `EXL3-K4 mcg`) | `1` (4 tensors) | `.trellis` `I16` `[12564, 144, 64]` | `.suh` `F16` `[201024]`, `.svh` `F16` `[2304]`, `.mcg` `I32` `[]` (4 bytes) |
| `model.llm.layers.{0..23}.attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.weight` | `144` | `F8_E4M3` (`128x128` blocks) | `<prefix>.weight_scale_inv` `F32` `[ceil(N/128), ceil(K/128)]` |
| `model.llm.unembed.weight` | `1` | `F8_E4M3` `[201024, 2304]` (`128x128`) | `model.llm.unembed.weight_scale_inv` `F32` `[1571, 18]` |
| Norms, routers, convs, attention sinks, loop controllers, biases | `500` tensors | Original `BF16` (`426`) / `F32` (`74`) | None |

### `EXL3-K4 mcg` Embedding Decode Formula

Row `r` (`0 <= r < 201024`) decodes independently without reading neighboring rows:
1. Unpack the `144` `16x16` trellis tiles along tile-row `r // 16` at `K=4` (`halves = 8`, `64` `I16` words per tile) using the `mcg` codebook (`0xCBAC1FED`).
2. Apply row-local 128-point FWHT across the `2304 / 128 = 18` blocks, scaled by `1 / sqrt(128)`.
3. Multiply by `svh[c]` (column scale) and `suh[r]` (row RMS scale).

Reference encoder/decoder: `scripts/07b_bake_v2_zero_bw.py` (`encode_exl3_embed_k4_mcg` / `decode_exl3_embed_matrix_f32`).

---

## 3. Vision Encoder Shard (`dense-00002.safetensors`, `0.18 GB` / `702` Tensors)

`dense-00002.safetensors` (`182,894,296` B) packs all `140` vision backbone and projection linears (`model.visual.proj_in`, `model.visual.proj_out`, and `backbone.layers.*.mlp.{c_fc,c_proj}` + `self_attn.{q,k,v,out}_proj`) in standard ModelOpt NVFP4 using Four-Over-Six (`NVFP4-4/6`) adaptive block scaling (`group_size = 16`, `>= 21.16 dB` SQNR, saving `138.1 MB`):

```text
<prefix>.weight          U8       [N, K/2]   # low nibble = even col 2c, high nibble = odd col 2c+1 (E2M1)
<prefix>.weight_scale    F8_E4M3  [N, K/16]  # per-16-element local scale (4-over-6 MSE-optimal)
<prefix>.weight_scale_2  F32      [1]        # global scale = max(max_abs / (6.0 * 448.0), 1e-12)
```

Dequantization formula: `val = (e2m1(nibble) * e4m3(weight_scale)) * weight_scale_2`.

The remaining `282` non-linear vision tensors (`patch_embedding`, `position_embedding`, norms, biases) stay untouched `BF16`.

---

## 4. Bundled `NVFP4-4/6` `DFlash2 r4` Sidecar (`dflash2/`, `297.7 MB` / `159` Tensors)

`dflash2/model.safetensors` (`297,696,844` B = `297.7 MB` / `283.9 MiB`) stores:

- **`37` `div128` main linear projections** in ModelOpt `NVFP4-4/6` (`weight` U8 + `weight_scale` F8_E4M3 + `weight_scale_2` F32 = `111` tensors).
- **`2` candidate-selector codebooks** (`candidate_selector.predecessor_codebook`, `candidate_selector.successor_codebook`) in ModelOpt `NVFP4-4/6` (`<key>` U8 + `<key>_scale` F8_E4M3 + `<key>_scale_2` F32 = `6` tensors, `21.21 / 21.19 dB` SQNR, saving `148.0 MB` vs `r3`).
- **`42` untouched `BF16` tensors:** all `10` `*_conv.kernel_projection.weight` tensors (kept BF16 per Phase A ablation), norms, and base kernels.
- **`dflash2/df2-vocab-32k.u32`:** `32,768` little-endian `uint32` vocabulary IDs (`131,072` B) for fast shortlist draft-head evaluation (`284.0 MiB` total sidecar).
- **`dflash2/config.json`:** carries `quantization_config.format = "nvfp4_v2_zero_bw"`, `quantized_nvfp4_modules = 37`, `quantized_conv_modules = 0`, `codebook_format = "nvfp4_4over6"`.

---

## 5. `checkpoint.json` Contract

Published packs include a sanitized `checkpoint.json` recording:
- `source` & `source_revision`: `thinkingmachines/Inkling-2-Mini` (`1fb4134b9a74f9681054f4ef82e4bf1f458a2337`)
- `bits_nominal` (`2.64`), `bits_per_weight_measured` (`2.67`), `k_histogram` (`{"2": 3328, "3": 5888}`)
- `mtp_dropped`: `true`
- `dense_quantization`, `dflash2` (`model_safetensors_bytes: 297696844`, `codebook_format: "nvfp4_4over6"`), `v2_mixed_len_kl_healing`, and `dflash2_r4_qat`
- Zero local filesystem paths (verified by `scripts/11_verify_pack.py --v2 --require-shared-suh`).
