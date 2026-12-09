# Qwen4-35B-A3B NVFP4 on 1x or 2x NVIDIA DGX Spark

Run [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) across **two NVIDIA DGX Sparks (`TP=2` over 200 GbE ConnectX-7 RoCEv2)** or on **one DGX Spark (`TP=1`)** with one [`sparkrun`](https://github.com/eugr/sparkrun) command. Both recipes share a single unified `1.14 GB` runtime image built from [TensorFold](https://github.com/ashhart/TensorFold) plus the `carbon-v1`, `carbon-v2`, and `carbon-v3` kernel patch sets for GB10 (`sm_121a`). It serves an OpenAI-compatible API on port `8000` with a 262,144-token context, a 16 GiB radix prefix cache, `xgrammar` structured/tool output, and the model's built-in MTP speculative decoding.

<p align="center">
  <img alt="release: v1.2.0" src="https://img.shields.io/badge/release-v1.2.0-0969da?style=flat-square">
  <img alt="hardware: 1x or 2x DGX Spark" src="https://img.shields.io/badge/hardware-1%C3%97%20%2F%202%C3%97%20DGX%20Spark-555555?style=flat-square">
  <img alt="quality gate: passed" src="https://img.shields.io/badge/quality%20gate-passed-2ea44f?style=flat-square">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="v1.2.0 on 2x DGX Spark TP=2: 113 tok/s code on one stream, 123 tok/s math on one stream, 479 tok/s combined at 32 streams, 4,378 tok/s cold prefill on a 131K-token prompt (4,441 without drafts, under 30 s), 91 of 100 on tool-eval-bench hardmode, 71+ GB MemAvailable per Spark." src="docs/img/hero-light.svg">
</picture>

Every benchmark number is a median of 3 runs on idle DGX Spark hardware (`v1.2.0` `2x TP=2` and `1x TP=1` measured 2026-12-09; `v1.1.0` measured 2026-12-08; `Previous build` `ctrl-p6-mtp` measured 2026-12-07). Full tables and the Quality Gate report are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

You need one or two DGX Sparks (GB10, `aarch64`, linked via ConnectX-7 200 GbE RoCEv2 for `2x`), [`sparkrun`](https://github.com/eugr/sparkrun) 0.3.8 or newer, and about 46 GB free on NVMe per Spark (43.7 GB checkpoint + 1.14 GB unpacked image).

### 2x DGX Spark (`TP=2` over 200 GbE RoCEv2 — fastest, 71+ GB free per node)

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-2x-dgx-spark --hosts <spark1-cx7-ip>,<spark2-cx7-ip>
```

### 1x DGX Spark (`TP=1`)

```sh
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

The first run pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0` and downloads `RadixArk/Qwen4-35B-A3B-NVFP4` at revision `7d83fac3`. Once `/health` returns `200`, send requests to model `qwen4-35b-a3b` (aliases: `qwen4`, `RadixArk/Qwen4-35B-A3B-NVFP4`):

```sh
H=http://<spark1>:8000
until [ "$(curl -s -o /dev/null -w '%{http_code}' $H/health)" = 200 ]; do sleep 5; done
curl -s $H/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","temperature":1.0,"top_p":0.95,"top_k":20,"max_tokens":512,"messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

To pre-fetch the checkpoint ahead of time, or roll back `1x` to `v1.1.0`:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
# Optional 1x v1.1.0 rollback:
# sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous --hosts <spark> --solo
```

Stop the server with `sparkrun stop --all --hosts <spark1>,<spark2>`. No API key is set by default; keep port `8000` on a trusted network or behind an authenticating proxy.

## Results

| Workload | Previous (`1x p6`) | `1x v1.1.0` | `1x v1.2.0` | `2x v1.2.0` (`TP=2`) | `2x v1.2.0` vs `1x v1.1.0` |
|---|---:|---:|---:|---:|---:|
| Code, one stream (`T=0`, req / agg) | 74.7 / 74.0 | 97.9 / 96.8 | 97.2 / 96.2 | **112.9 / 111.8** | **+15.3% / +15.5%** |
| Math, one stream (`T=0`, req / agg) | 81.6 / 79.8 | 103.0 / 100.0 | 102.1 / 99.2 | **122.5 / 118.5** | **+18.9% / +18.5%** |
| Prose, one stream (`T=0` / `T=1.0` req) | 60.1 / 54.6 | 74.0 / 74.7 | 72.8 / 73.6 | **81.4 / 79.6** | **+10.0% / +6.6%** |
| Code, 4 streams combined (`T=0`) | 188.5 | 236.3 | 234.4 | **267.8** | **+13.3%** |
| Code, 8 streams combined (`T=0`) | 268.4 | 333.3 | 309.6 | **356.5** | **+7.0%** |
| Code, 16 streams combined (`T=0`) | 365.5 | 442.7 | 436.1 | **446.0** | **+0.7%** |
| Code, 32 streams combined (`T=0`) | 265.2 | 400.7 | 397.5 | **479.0** | **+19.5%** (`+80.6%` vs `p6`) |
| Plain (`--no-drafts`) code `c4 / c8 / c16` | — | 145.7 / 222.1 / 314.3 | 144.5 / 220.5 / 311.5 | **182.9 / 282.1 / 392.7** | **+25.0% to +27.0%** |
| Cold prefill, 8K prompt (MTP \| plain) | 4,021 | 4,308 \| 4,432 | 4,384 \| 4,454 | **4,598 \| 4,732** | **+6.7% / +6.8%** |
| Cold prefill, 32K prompt (MTP \| plain) | 3,899 | 4,268 \| 4,364 | 4,288 \| 4,377 | **4,581 \| 4,663** | **+7.3% / +6.9%** |
| Cold prefill, 131K prompt (MTP \| plain) | 3,481 | 4,044 \| 4,144 | 4,055 \| 4,144 | **4,378 \| 4,441** | **+8.3% / +7.2%** (`29.5–29.9 s`) |
| Lowest `MemAvailable` (`16 GiB` gate) | — | 56,449 MB | — | **71,329 / 78,051 MB** | **+14.9 to +21.6 GB** headroom |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.2.0 2x Spark TP=2: 112, 268, 357, 446, 479 tok/s at 1, 4, 8, 16, 32 requests. v1.1.0 1x Spark: 97, 236, 333, 443, 401. Previous build p6: 74, 189, 268, 366, 265." src="docs/img/concurrency-light.svg">
</picture>

### Quality gate (`v1.2.0` unbroken `2x TP=2` cluster)

All seven checks passed on one unbroken `gate-carbon-v3-tp2` launch (`boot_s=69 s`, `--context 262144 --prompt-cache-gib 16 --parallel 32`, `17.97 GiB` model footprint per Spark):

| Check | Pass bar | `v1.2.0` (`2x TP=2`) Result |
|---|---:|---:|
| `tool-eval-bench --hardmode`, 88 scenarios | 88 / 100 | **91 / 100** (`160/176` pts, `1.4 s` median turn) |
| `TC-45`, `tool_choice="required"`, 5 trials | 5 / 5 | **5 / 5** (`43 ms` TTFT, `Pass^5 = 100.0%`) |
| Straggler ratio at 5 to 16 concurrent requests | 1.05 or lower | **1.02** (`0` preemptions, `0.00 s` queue) |
| Long-context retrieval at `temperature=0`, prompts up to 234,979 tokens | 120 / 120 | **120 / 120** (`100.0%` exact, `0.00` typo rate) |
| Long-context retrieval at `temperature=1.0`, two passes | 232 / 240 | **238 / 240** (`misses = 2 <= 8`) |
| Lowest free memory during the gate (both Sparks) | 5,120 MB | **71,329 MB** (`dgx-01`) / **78,051 MB** (`dgx-02`) |
| HTTP 5xx responses and broken characters (`U+FFFD`) | 0 | **0 / 0** |

On `1x` (`TP=1`) `v1.2.0`, `T=0` retrieval (`8K, 32K`) also verified `20/20` exact (`0.00` typo rate) alongside `tool_choice="required"`. You can repeat the retrieval check on your own Spark(s):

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

## What the kernel patches change

<details open>
<summary>Key changes in <code>patches/carbon-v3/</code> (on top of <code>carbon-v1</code> &amp; <code>carbon-v2</code>)</summary>

1. **Fast `2x DGX Spark` `TP=2` RoCEv2 engine (`TF_FLASHNEXT_TP_FAST=1`, `TF_FLASHNEXT_TP_BF16=1`, `8c6de199f`):**
   - Sharded `DENSE_Q8=3` MXFP8 projections (`q8.stitchedCut` / `q8.cut`) with column-cut `out_proj`, `o_proj`, and `shared_expert.down_proj`, plus local `sumSlots` before a single MoE AllReduce — cutting collectives from **161 down to 80 per pass** and MoE AllReduce volume by **9x**.
   - Direct BF16 `ncclAllReduce` (`Collective.sumBf16`, `fn_moe_sum_bf16`, vectorized `fn_bf16_to_f32`) for `n >= 32`, halving dual-rail 200 GbE RoCEv2 wire traffic (`18.96 GB -> 9.48 GB` on 32K prefill) with `120/120` exact `T=0` retrieval.
   - Side-stream `shared_expert` overlap on both ranks, single-launch `ROUTER_FAST` with `(EP_FIRST, EP_COUNT)`, templated `GDN_LANES32` `_h8` kernels, rank-1 `projectHead` skip, and `TP=2` GPU `DEVICE_DRAW` + `HEAD2_COMPACT` + rank-1 `roundTo(..., false)`.
   - Paged KV pool (`TF_FLASHNEXT_KV_PAGES=4096`) enabled on `TP=2` with per-rank `Heads.half` seq/draft sizing, cutting per-Spark model footprint to `17.97 GiB` and leaving `71–78 GB` free under full `262K` context + `16 GiB` prompt cache + `--parallel 32`.
2. **`sm_121a` prefill MXFP8 TC `128x64` alignment & activation quant fusion (`8c6de199f`):**
   - Relaxes `128x64` MXFP8 TC tile eligibility from `npad % 128 == 0` to `npad % 64 == 0` (`1.14x–1.19x` faster on all 30 DeltaNet `GDN in` projections on both `1x` and `2x`).
   - Fuses prefill MXFP8 activation quantization directly into `fn_attn_gate_q8` and `fn_gdn_fused[_h8]_q8`, removing 40 standalone quant launches and `2.56 GB/chunk` of DRAM traffic on prefill.
3. **Unified `sparkrun-serve` entry point (`docker/sparkrun-serve`):**
   - Supports both `1x` solo and `2x` `sparkrun` (`runtime: sglang`) from one `1.14 GB` image, auto-detecting each Spark's RoCEv2 IPv4 GID index from sysfs, preparing `TF_RANK_SECRET_FILE`, and supplying a metadata `TENSORFOLD_CHECKPOINT_SHA256` to avoid hashing 43.7 GB on cold `TP=2` boots.

</details>

<details>
<summary>Previous patch sets: <code>patches/carbon-v2/</code> and <code>patches/carbon-v1/</code></summary>

- **`carbon-v2/` (`0c2bea59c`):** Fast 64 KB BF16-LUT `dense-q8` boot (`3.3x` faster startup), adaptive `TF_FLASHNEXT_MTP_MAX_LANES` + chunked MTP batching + GPU top-k sampling, cold prefill HC/MXFP8 refinements, and CUDA graph cache stability.
- **`carbon-v1/` (`41561eaaa`):** Native `sm_121a` CUDA 13.3 + hardware FP decode, W8A8 `mxf8f6f4` dense TC GEMM + fused `hcup_mix` + exact `SFA` lane mapping, W4A4 `mxf4nvf4` `BM=128` grouped MoE, BF16 TC QSA indexer, 2-kernel PDL MXFP8 HC decode, `ROUTER_FAST`, MoE PDL, compact `HEAD2`, `PREFILL_MTP_LEAN`, and `CHUNK_SOLO=8192`.

</details>

Build instructions are in [`docker/README.md`](docker/README.md). Pinned commits and checksums are in [VERSIONS.md](VERSIONS.md).

## Licensing

This repository, the checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), TensorFold (`c05d9ff3`), xgrammar (`v0.2.8`), and the `carbon-v1`/`v2`/`v3` patches are Apache-2.0 (pre-0.6.0 TensorFold parts under MIT). The unified runtime image bundles NVIDIA `cuda-compat-13.3` (`610.43.02`) under the NVIDIA Software License Agreement, NVIDIA NCCL `2.30.7` (BSD-3-Clause), and `rdma-core` / `libnl-3` (GPLv2 / BSD-2-Clause / LGPLv2.1). Full attributions are in [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

## Repository layout

| Path | Contents |
|---|---|
| `.sparkrun/registry.yaml` | `sparkrun` registry definition (`1x` and `2x`) |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-2x-dgx-spark.yaml` | `v1.2.0` `2x` DGX Spark (`TP=2` RoCEv2) recipe |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` | `v1.2.0` `1x` DGX Spark recipe (`-previous.yaml` preserves `v1.1.0`) |
| `docs/BENCHMARKS.md` | Full benchmark tables (`v1.2.0` `2x` & `1x`, `v1.1.0`, `v1.0.0`, `p6`) and Quality Gate report |
| `docs/data/bench.csv` | Machine-readable median benchmark results across all releases |
| `VERSIONS.md` | Release history and pinned component checksums |
| `docker/` | Unified `1x`/`2x` `Dockerfile.runtime`, `sparkrun-serve`, and offline CUDA 13.3 builder Dockerfile |
| `patches/` | Source patch stack from upstream `c05d9ff3` through `carbon-v1`, `carbon-v2`, and `carbon-v3` |
| `scripts/` | Recipe validation, link check, `fidelity_probe.py`, `straggler_probe.py`, `render_charts.py` |
