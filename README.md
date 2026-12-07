# Qwen4-35B-A3B NVFP4 on 1x NVIDIA DGX Spark (`carbon-v1`)

`sparkrun` recipe and native Blackwell (`sm_121a`) CUDA/Zig kernel patch set for running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single NVIDIA DGX Spark (GB10, 48 SMs, 128 GB unified LPDDR5x) with [TensorFold](https://github.com/ashhart/TensorFold) native, built-in MTP speculative decoding, 262,144-token context, and OpenAI-compatible API on port `8000`.

- **Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0)
- **Engine:** `tensorfold-native` 1.3.8 (`c05d9ff3` + `qwen4-base` + `carbon-v1` `41561eaaa`, Apache-2.0)
- **Image:** `zigtf-qwen4:carbon-v1` (local build, CUDA 13.3 `sm_121a` + `cuda-compat-13.3` + `xgrammar v0.2.8`)
- **Context / Concurrency:** 262,144 tokens, `--parallel 32`, 16 GiB prompt cache, paged KV (`TF_FLASHNEXT_KV_PAGES=4096`)

## Preflight Verification (`carbon-v1` `41561eaaa`)

| Check | Result |
|---|---|
| Cold Prefill 8K (`8,652` prompt tokens, `CHUNK_SOLO=8192`) | **4,140.3 tok/s** (`2.090 s`) |
| Cold Prefill 32K (`34,462` prompt tokens, `CHUNK_SOLO=8192`) | **4,097.7 tok/s** (`8.410 s`) |
| Needle Retrieval `T=0` @ depth 8,000 (`14,976` actual tokens) | **20 / 20 exact** (`0` typo, `0.32 s` TTFT) |
| Needle Retrieval `T=0` @ depth 32,000 (`59,082` actual tokens) | **20 / 20 exact** (`0` typo, `1.04 s` TTFT) |

*Full Quality Gate (`hardmode`, `TC-45`, `straggler`, Retrieval Rule 2 across `8K..128K`) and 4-arm same-day benchmark tables (`ctrl-p6-mtp` vs `carbon-v1-mtp`, `carbon-v1-plain`, `carbon-v1-df2`) are being executed and will be published in `docs/BENCHMARKS.md`.*

## Quick Start

Requirements:
- 1x NVIDIA DGX Spark (GB10, `aarch64`), [`sparkrun`](https://github.com/eugr/sparkrun) >= 0.3.8
- Locally built `zigtf-qwen4:carbon-v1` image (see [`docker/README.md`](docker/README.md))
- Pre-fetched checkpoint (`hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7`)

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

Wait for readiness on `http://<spark>:8000/health`, then query `http://<spark>:8000/v1/chat/completions` with model `qwen4-35b-a3b` (aliases `RadixArk/Qwen4-35B-A3B-NVFP4` and `qwen4`):

```sh
curl -s http://<spark>:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":512,"messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

No API key is enabled by default; keep the endpoint on a trusted network or behind an authenticating proxy.

## `carbon-v1` Kernel & Engine Architecture (`sm_121a`)

All kernel changes live in [`patches/carbon-v1/`](patches/carbon-v1/):

1. **Native Blackwell `sm_121a` PTX & Hardware FP Decode:** Compiles CUDA fatbins with `-gencode=arch=compute_121a,code=sm_121a` and `-DTF_NATIVE_FP_DECODE` (`cvt.rn.bf16x2.e2m1x2` / `.e4m3x2`), paired with `cuda-compat-13.3` (`libcuda.so.610.43.02`) for host driver 580.x compatibility.
2. **W8A8 `mxf8f6f4` Dense Prefill GEMM + Fused `hcup_mix` (`TF_FLASHNEXT_MXFP8_TC=1`):** `128x128` / `64x64` block-scaled FP8 Tensor Core GEMMs, vectorized 128B-coalesced MXFP8 quantization (`tf_mxfp8_quant_fast`), fused `tf_gemm_mxfp8_tc_hcup_mix` (removing `8.04 GB/chunk` of `s.hc_up` traffic and 80 `fn_hc_dense_mix8` launches), and exact `m16n8k32` `SFA` lane mapping (`r_lo` on `t == 0`, `r_hi` on `t == 1`, `cos = 0.99964` across all Qwen4 shapes).
3. **W4A4 `mxf4nvf4` Grouped MoE Prefill (`TF_FLASHNEXT_MOE_FP4_TC=1`):** Native `sm_121a` `BM=128` grouped NVFP4 experts with `route_tile = 128` (eliminating `pt=64` double weight reads).
4. **BF16 Tensor Core QSA Indexer (`TF_FLASHNEXT_QSA_TC=1`):** `m16n8k16` Tensor Core scorer (`fn_qsa_scores_tc` / `_paged`, 3.65x faster at 32K, `0.3%` of prefill time).
5. **Fused 2-Kernel PDL MXFP8 HC Decode (`TF_FLASHNEXT_HC_Q8_FUSE=1`):** Combines `down+act+inj` and `up+mix` with Programmatic Dependent Launch overlap and exact `/ STREAMS` + `2.0 * sigmoid` scaling.
6. **Single-Launch MoE Router + MoE Wave PDL (`TF_FLASHNEXT_ROUTER_FAST=1`, `TF_FLASHNEXT_MOE_PDL=1`):** Replaces multi-kernel routing setup with bit-exact `tf_route_fused_plan` and enables `.pdl = true` on MoE waves.
7. **Compact `HEAD2` Proposal + Prefill Scheduling (`TF_FLASHNEXT_HEAD2_COMPACT=1`, `TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, `TF_FLASHNEXT_CHUNK_SOLO=8192`):** Compact top-256 head scoring with `round_rows = 128`, lean MTP KV-only prefill, and 8,192-row solo prefill chunks when no concurrent stream is decoding.

## Repository Layout

- `.sparkrun/registry.yaml` — `sparkrun` registry definition
- `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` — single-node DGX Spark recipe
- `docker/` — offline CUDA 13.3 builder and runtime Dockerfiles
- `patches/` — full source patch stack from upstream `c05d9ff3` through `carbon-v1`
