# Qwen4-35B-A3B NVFP4 on one NVIDIA DGX Spark

Run [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single DGX Spark with one [`sparkrun`](https://github.com/eugr/sparkrun) command. The recipe pulls a 259 MB runtime image built from [TensorFold](https://github.com/ashhart/TensorFold) plus a kernel patch set for the Spark's GB10 chip (`sm_121a`). It serves an OpenAI-compatible API on port `8000` with a 262,144-token context and the model's built-in MTP speculative decoding.

<p align="center">
  <img alt="release: v1.0.0" src="https://img.shields.io/badge/release-v1.0.0-0969da?style=flat-square">
  <img alt="hardware: 1x DGX Spark" src="https://img.shields.io/badge/hardware-1%C3%97%20DGX%20Spark-555555?style=flat-square">
  <img alt="quality gate: passed" src="https://img.shields.io/badge/quality%20gate-passed-2ea44f?style=flat-square">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="v1.0.0 on one DGX Spark: 100 tok/s code on one stream, 456 tok/s combined over 16 streams, 3,944 tok/s cold prefill on a 131K-token prompt, 92 of 100 on tool-eval-bench hardmode. Single-stream decode against the previous build: code 100.3 vs 74.7, math 105.5 vs 81.6, prose 74.9 vs 60.1 tok/s." src="docs/img/hero-light.svg">
</picture>

Every number is a median of 3 runs on an idle DGX Spark, measured on 2026-12-07. "Previous build" is an earlier build of the same TensorFold commit at patch level p6 (`ctrl-p6-mtp`), without the `carbon-v1` kernel patches. Tables for every cell, the method and the quality gate are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

You need one DGX Spark (GB10, `aarch64`), [`sparkrun`](https://github.com/eugr/sparkrun) 0.3.8 or newer, and about 45 GB free on NVMe: 43.7 GB for the checkpoint and 887 MB for the unpacked image.

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

The first run pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` and downloads the checkpoint at revision `7d83fac3`. The server answers on `/health` after about 90 to 102 seconds on a warm disk. Then send a request to model `qwen4-35b-a3b` (aliases: `qwen4`, `RadixArk/Qwen4-35B-A3B-NVFP4`):

```sh
H=http://<spark>:8000
until [ "$(curl -s -o /dev/null -w '%{http_code}' $H/health)" = 200 ]; do sleep 5; done
curl -s $H/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":512,"messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

To fetch the checkpoint ahead of time:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
```

Stop the server with `sparkrun stop --all --hosts <spark>`.

No API key is set by default. Keep port `8000` on a trusted network or put an authenticating proxy in front of it.

## Results

| Workload | Previous build | v1.0.0 | Change |
|---|---:|---:|---:|
| Code, one stream | 74.7 tok/s | 100.3 tok/s | +34% |
| Math, one stream | 81.6 tok/s | 105.5 tok/s | +29% |
| Prose, one stream | 60.1 tok/s | 74.9 tok/s | +25% |
| Code, 8 streams combined | 268.4 tok/s | 345.6 tok/s | +29% |
| Code, 16 streams combined | 365.5 tok/s | 456.0 tok/s | +25% |
| Cold prefill, 8K-token prompt | 4,021 tok/s | 4,266 tok/s | +6% |
| Cold prefill, 131K-token prompt | 3,481 tok/s | 3,944 tok/s | +13% |

Decode rows use greedy decoding with thinking off. With sampled decoding (`temperature=1.0`, or `0.6` for math) the same cells land within 4% of these values. Those tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests. v1.0.0: 99, 244, 346, 456, 375 tok/s at 1, 4, 8, 16, 32 requests. Previous build: 74, 189, 268, 366, 265. v1.0.0 with the opt-in drafter: 138, 291, 296, 320, 421." src="docs/img/concurrency-light.svg">
</picture>

Combined output rises up to 16 concurrent requests and drops at 32, where each request gets about 12 tok/s.

### Quality gate

The gate ran on the shipped recipe configuration. Every check passed.

| Check | Pass bar | Result |
|---|---:|---:|
| `tool-eval-bench --hardmode`, 88 scenarios | 88 / 100 | 92 / 100 |
| `TC-45`, `tool_choice="required"`, 5 trials | 5 / 5 | 5 / 5 |
| Straggler ratio at 5 to 16 concurrent requests | 1.05 or lower | 1.03 |
| Long-context retrieval at `temperature=0`, prompts up to 234,979 tokens | 120 / 120 | 120 / 120 |
| Long-context retrieval at `temperature=1.0`, two passes | 232 / 240 | 234 / 240 |
| Lowest free memory during the gate | 5,120 MB | 55,250 MB |
| HTTP 5xx responses and broken characters | 0 | 0 |

You can repeat the retrieval check on your own Spark. It should print `exact 20` at both depths:

```sh
git clone https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark && cd qwen4-35b-a3b-dgx-spark
python3 scripts/fidelity_probe.py --base $H --model qwen4-35b-a3b --depths 8000,32000 --temperature 0
```

## Sampling settings

Use the values from the Qwen4 model card.

| Mode | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| Thinking on | 1.0 | 0.95 | 20 | 0.0 |
| Thinking off | 0.7 | 0.80 | 20 | 1.5 |

For tool calls that must be repeatable, set `temperature=0`.

## Optional drafter

The engine can also run `RadixArk/Qwen4-35B-A3B-Dflash2` as an external drafter through `--drafter`. On one stream it reaches 140.3 tok/s on code and 163.6 tok/s on math. It is slower than the default on prose (63.2 against 74.9 tok/s) and on code at 8 and 16 concurrent requests (296.1 and 320.0 against 345.6 and 456.0 tok/s combined).

The recipe does not ship it because the drafter repository publishes no license. Setup steps are in [`recipes/README.md`](recipes/README.md).

## What the kernel patches change

<details>
<summary>Seven changes in <code>patches/carbon-v1/</code>, with their switches</summary>

1. Native `sm_121a` build with hardware FP decode. CUDA fatbins compile with `-gencode=arch=compute_121a,code=sm_121a` and `-DTF_NATIVE_FP_DECODE` (`cvt.rn.bf16x2.e2m1x2` / `.e4m3x2`), paired with `cuda-compat-13.3` (`libcuda.so.610.43.02`) so the image runs on host driver 580.x.
2. W8A8 `mxf8f6f4` dense prefill GEMM with fused `hcup_mix` (`TF_FLASHNEXT_MXFP8_TC=1`). `128x128` and `64x64` block-scaled FP8 Tensor Core GEMMs, vectorized 128B-coalesced MXFP8 quantization (`tf_mxfp8_quant_fast`), fused `tf_gemm_mxfp8_tc_hcup_mix` (removes `8.04 GB/chunk` of `s.hc_up` traffic and 80 `fn_hc_dense_mix8` launches), and exact `m16n8k32` `SFA` lane mapping (`r_lo` on `t == 0`, `r_hi` on `t == 1`, `cos = 0.99964` across all Qwen4 shapes).
3. W4A4 `mxf4nvf4` grouped MoE prefill (`TF_FLASHNEXT_MOE_FP4_TC=1`). Native `sm_121a` `BM=128` grouped NVFP4 experts with `route_tile = 128`, which removes the `pt=64` double weight reads.
4. BF16 Tensor Core QSA indexer (`TF_FLASHNEXT_QSA_TC=1`). `m16n8k16` Tensor Core scorer (`fn_qsa_scores_tc` / `_paged`), 3.65x faster at 32K, `0.3%` of prefill time.
5. Fused 2-kernel PDL MXFP8 HC decode (`TF_FLASHNEXT_HC_Q8_FUSE=1`). Combines `down+act+inj` and `up+mix` with Programmatic Dependent Launch overlap and exact `/ STREAMS` + `2.0 * sigmoid` scaling.
6. Single-launch MoE router and MoE wave PDL (`TF_FLASHNEXT_ROUTER_FAST=1`, `TF_FLASHNEXT_MOE_PDL=1`). Replaces the multi-kernel routing setup with bit-exact `tf_route_fused_plan` and enables `.pdl = true` on MoE waves.
7. Compact `HEAD2` proposal and prefill scheduling (`TF_FLASHNEXT_HEAD2_COMPACT=1`, `TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, `TF_FLASHNEXT_CHUNK_SOLO=8192`). Compact top-256 head scoring with `round_rows = 128`, lean MTP KV-only prefill, and 8,192-row solo prefill chunks when no concurrent stream is decoding.

</details>

Build instructions are in [`docker/README.md`](docker/README.md). Pinned commits and checksums are in [VERSIONS.md](VERSIONS.md).

## Licensing

This repository, the checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), TensorFold (`c05d9ff3`), xgrammar (`v0.2.8`) and the `carbon-v1` patches are Apache-2.0, with upstream pre-0.6.0 TensorFold parts under MIT. The container image bundles NVIDIA `cuda-compat-13.3` (`610.43.02`) from `nvcr.io/nvidia/pytorch:26.07-py3` under the NVIDIA Software License Agreement and Product-Specific Terms for NVIDIA AI Products. Full terms and third-party attributions are in [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

## Repository layout

| Path | Contents |
|---|---|
| `.sparkrun/registry.yaml` | `sparkrun` registry definition |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` | The `v1.0.0` single-node recipe |
| `docs/BENCHMARKS.md` | Benchmark tables for all four arms and the quality gate report |
| `VERSIONS.md` | Release history and pinned component checksums |
| `docker/` | Runtime Dockerfile and the offline CUDA 13.3 builder Dockerfile |
| `patches/` | Source patch stack from upstream `c05d9ff3` through `carbon-v1` |
| `scripts/` | Recipe validation, link check, `fidelity_probe.py`, `straggler_probe.py`, `render_charts.py` |
