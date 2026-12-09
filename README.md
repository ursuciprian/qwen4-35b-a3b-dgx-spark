<p align="center">
  <img alt="Qwen4-35B-A3B NVFP4 on 2x NVIDIA DGX Spark — TensorFold Native sm_121a, Dual-Rail RoCEv2 RDMA, 119 tok/s c1, 565 tok/s c32, 4,720 tok/s PP" src="docs/img/banner.png" width="100%">
</p>

# Qwen4-35B-A3B NVFP4 on 1x or 2x NVIDIA DGX Spark

Run [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) across **two NVIDIA DGX Sparks (`TP=2` over dual-rail 200 GbE ConnectX-7 RoCEv2 RDMA)** or on **one DGX Spark (`TP=1`)** with one [`sparkrun`](https://github.com/eugr/sparkrun) command. Both recipes share a single unified `1.14 GB` runtime image built from [TensorFold](https://github.com/ashhart/TensorFold) plus the `carbon-v1`, `carbon-v2`, `carbon-v3`, and `carbon-v4` kernel patch sets for GB10 (`sm_121a`). It serves an OpenAI-compatible API on port `8000` with a 262,144-token context, a 16 GiB radix prefix cache, `xgrammar` structured/tool output, and the model's built-in MTP speculative decoding.

<p align="center">
  <img alt="release: v1.3.0" src="https://img.shields.io/badge/release-v1.3.0-0969da?style=flat-square">
  <img alt="hardware: 1x or 2x DGX Spark" src="https://img.shields.io/badge/hardware-1%C3%97%20%2F%202%C3%97%20DGX%20Spark-555555?style=flat-square">
  <img alt="quality gate: passed" src="https://img.shields.io/badge/quality%20gate-passed-2ea44f?style=flat-square">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="v1.3.0 on 2x DGX Spark TP=2: 119 tok/s code on one stream, 127 tok/s math on one stream, 94 tok/s prose on one stream, 565 tok/s combined at 32 streams, 4,485 tok/s cold prefill on a 131K-token prompt (4,543 without drafts, 28.8 to 29.2 s), 91 of 100 on tool-eval-bench hardmode, 71+ GB MemAvailable per Spark." src="docs/img/hero-light.svg">
</picture>

Every benchmark number is a median of 3 runs on idle DGX Spark hardware (`v1.3.0` and `v1.2.0` measured 2026-12-09; `v1.1.0` measured 2026-12-08; `Previous build` `ctrl-p6-mtp` measured 2026-12-07). Full tables and the Quality Gate report are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

You need one or two DGX Sparks (GB10, `aarch64`, linked via ConnectX-7 200 GbE RoCEv2 for `2x`), [`sparkrun`](https://github.com/eugr/sparkrun) 0.3.8 or newer, and about 46 GB free on NVMe per Spark (43.7 GB checkpoint + 1.14 GB unpacked image).

### 2x DGX Spark (`TP=2` over dual-rail 200 GbE RoCEv2 RDMA — fastest, 71+ GB free per node)

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-2x-dgx-spark --hosts <spark1-cx7-ip>,<spark2-cx7-ip>
```

### 1x DGX Spark (`TP=1`)

```sh
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

The first run pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.3.0` and downloads `RadixArk/Qwen4-35B-A3B-NVFP4` at revision `7d83fac3`. Once `/health` returns `200`, send requests to model `qwen4-35b-a3b` (aliases: `qwen4`, `RadixArk/Qwen4-35B-A3B-NVFP4`):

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

| Workload | Previous (`1x p6`) | `1x v1.3.0` | `2x v1.2.0` (`TP=2`) | **`2x v1.3.0` (`TP=2`)** | `2x v1.3.0` vs `2x v1.2.0` |
|---|---:|---:|---:|---:|---:|
| Code, one stream (`T=0`, req / agg) | 74.7 / 74.0 | 96.6 / 95.5 | 112.9 / 111.8 | **119.0 / 117.6** | **+5.4% / +5.2%** (`+59%` vs `p6`) |
| Code, one stream (`T=1.0`, req / agg) | — | 92.5 / 91.5 | 103.5 / 102.7 | **115.6 / 114.2** | **+11.7% / +11.2%** |
| Math, one stream (`T=0`, req / agg) | 81.6 / 79.8 | 101.7 / 98.8 | 122.5 / 118.5 | **127.4 / 121.5** | **+4.0% / +2.5%** |
| Prose, one stream (`T=0` / `T=1.0` req) | 60.1 / 54.6 | 72.3 / 73.9 | 81.4 / 79.6 | **93.9 / 89.5** | **+15.4% / +12.4%** |
| Code, 4 streams combined (`T=0`) | 188.5 | 232.8 | 267.8 | **291.1** | **+8.7%** |
| Code, 8 streams combined (`T=0`) | 268.4 | 325.3 | 356.5 | **406.7** | **+14.1%** |
| Code, 16 streams combined (`T=0`) | 365.5 | 437.0 | 446.0 | **533.7** | **+19.7%** |
| Code, 32 streams combined (`T=0`) | 265.2 | **545.7** (`+37%` vs `v1.2`) | 479.0 | **564.7** | **+17.9%** (`+113%` vs `p6`) |
| Plain (`--no-drafts`) code `c1` (`T=0` req) | — | 53.9 | 55.2 | **68.6** | **+24.3%** |
| Plain (`--no-drafts`) code `c4 / c8 / c16 / c32` | — | 144.4 / 220.0 / 310.4 / 423.3 | 182.9 / 282.1 / 392.7 / 419.4 | **193.1 / 295.1 / 417.6 / 453.1** | **+4.6% to +8.0%** |
| Cold prefill, 8K prompt (MTP \| plain) | 4,021 | 4,383 \| 4,452 | 4,598 \| 4,732 | **4,720 \| 4,793** | **+2.6% / +1.3%** |
| Cold prefill, 32K prompt (MTP \| plain) | 3,899 | 4,287 \| 4,389 | 4,581 \| 4,663 | **4,640 \| 4,756** | **+1.3% / +2.0%** |
| Cold prefill, 131K prompt (MTP \| plain) | 3,481 | 4,050 \| 4,145 | 4,378 \| 4,441 | **4,485 \| 4,543** | **+2.4% / +2.3%** (`28.8–29.2 s`) |
| Lowest `MemAvailable` (`16 GiB` gate) | — | 56,449 MB (`v1.1`) | 71,329 / 78,051 MB | **71,840 / 78,227 MB** | **+15.4 to +21.8 GB** vs `1x` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.3.0 2x Spark TP=2: 118, 291, 407, 534, 565 tok/s at 1, 4, 8, 16, 32 requests. v1.2.0 2x Spark TP=2: 112, 268, 357, 446, 479. Previous build p6: 74, 189, 268, 366, 265." src="docs/img/concurrency-light.svg">
</picture>

### Quality gate (`v1.3.0` unbroken `2x TP=2` cluster)

All seven checks passed on one unbroken `gate-carbon-v4-tp2` launch (`boot_s=69 s`, `--context 262144 --prompt-cache-gib 16 --parallel 32`, `17.97 GiB` model footprint per Spark):

| Check | Pass bar | `v1.3.0` (`2x TP=2`) Result |
|---|---:|---:|
| `tool-eval-bench --hardmode`, 88 scenarios | 88 / 100 | **91 / 100** (`161/176` pts, `1.3 s` median turn) |
| `TC-45`, `tool_choice="required"`, 5 trials | 5 / 5 | **5 / 5** (`39 ms` TTFT, `Pass^5 = 100.0%`) |
| Straggler ratio at 5 to 16 concurrent requests | 1.05 or lower | **1.02** (`0` preemptions, `0.00 s` queue) |
| Long-context retrieval at `temperature=0`, prompts up to 234,979 tokens | 120 / 120 | **120 / 120** (`100.0%` exact, `0.00` typo rate) |
| Long-context retrieval at `temperature=1.0`, two passes | 232 / 240 | **239 / 240** (`misses = 1 <= 8`) |
| Lowest free memory during the gate (both Sparks) | 5,120 MB | **71,840 MB** (`dgx-01`) / **78,227 MB** (`dgx-02`) |
| HTTP 5xx responses and broken characters (`U+FFFD`) | 0 | **0 / 0** |

On `1x` (`TP=1`) `v1.3.0` (`TF_FLASHNEXT_MTP_MAX_LANES=32`), `T=0` retrieval (`8K`) also verified `20/20` exact (`0.00` typo rate) alongside `tool_choice="required"`. You can repeat the retrieval check on your own Spark(s):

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
<summary>Key changes in <code>patches/carbon-v4/</code> (on top of <code>carbon-v1</code>, <code>carbon-v2</code> &amp; <code>carbon-v3</code>)</summary>

1. **Direct dual-rail RoCEv2 RDMA Verbs collectives (`TF_ROCE=1`, `RoCEnante`, `2135bbf43`):**
   - Adds native `roce_sum_bf16` and `roce_sum_f32` (`roce_gather.cu`, `roce.zig`, `roce_launch.zig`, `cuda_collective.zig`, `cuda_rank_engine.zig`) using direct ConnectX-7 RDMA writes across both active HCAs (`rocep1s0f1` + `roceP2p1s0f1`, 2 stripes/peer, shards up to `1024 KiB`), bypassing NCCL kernel-launch overhead on small/medium decode and prefill AllReduces (`+21.5%` to `+24.3%` on `2x` `--no-drafts` `c1` decode).
2. **Fused BF16 Hyper-Connection writeback across all `n >= 1` (`flashnext_hc.cu`, `2135bbf43`):**
   - Adds `fn_hc_writeback_bf16`, `fn_hc_writeback_norm_bf16`, and `fn_hc_writeback_norm_bf16_q8` (`MODE == 5`), removing the `n >= 32` BF16 collective threshold and all 80 `fn_bf16_to_f32` unpack kernels — halving RoCEv2 wire bytes on decode collectives too while preserving `120/120` exact `T=0` retrieval.
3. **Batched multi-stream `.keep_many` rollback (`cuda_rank_wire.zig`, `cuda_rank_engine.zig`, `cuda_lanes*.zig`, `cuda_mtp_*.zig`, `2135bbf43`):**
   - Collapses up to 32 serialized GPU stream syncs and TCP round-trips per MTP decode step into a single batched `.keep_many` RPC (`rollbackEager`), lifting `2x` `c16/c32` code & prose throughput by **`+18%` to `+22%`** over `v1.2.0`.
4. **Tuned runtime defaults (`2x` & `1x` recipes):**
   - Sets `TF_FLASHNEXT_WINDOW_GRAPH=0` on `2x` (avoids `cuGraphExecUpdate` churn on the 1-layer MTP head while the 40-layer TP=2 model runs eagerly) and raises `TF_FLASHNEXT_MTP_MAX_LANES=32` on `1x` (`+37.3%` on `1x` `c32` code `T=0`: `397.5 -> 545.7 tok/s`).

</details>

<details>
<summary>Previous patch sets: <code>patches/carbon-v3/</code>, <code>patches/carbon-v2/</code>, and <code>patches/carbon-v1/</code></summary>

- **`carbon-v3/` (`8c6de199f`):** Fast native `2x DGX Spark` (`TP=2` RoCEv2) path (sharded `DENSE_Q8=3` MXFP8 projections, column-cut outputs + local `sumSlots` cutting collectives `161 -> 80`/pass and MoE volume `9x`, BF16 `ncclAllReduce`, side-stream `shared_expert` overlap, paged KV pool on `TP=2`, GPU `DEVICE_DRAW`/`HEAD2_COMPACT`), plus `sm_121a` `128x64` MXFP8 TC `GDN in` alignment and fused prefill MXFP8 activation quant (`fn_attn_gate_q8` / `fn_gdn_fused[_h8]_q8`).
- **`carbon-v2/` (`0c2bea59c`):** Fast 64 KB BF16-LUT `dense-q8` boot (`3.3x` faster startup), adaptive `TF_FLASHNEXT_MTP_MAX_LANES` + chunked MTP batching + GPU top-k sampling, cold prefill HC/MXFP8 refinements, and CUDA graph cache stability.
- **`carbon-v1/` (`41561eaaa`):** Native `sm_121a` CUDA 13.3 + hardware FP decode, W8A8 `mxf8f6f4` dense TC GEMM + fused `hcup_mix` + exact `SFA` lane mapping, W4A4 `mxf4nvf4` `BM=128` grouped MoE, BF16 TC QSA indexer, 2-kernel PDL MXFP8 HC decode, `ROUTER_FAST`, MoE PDL, compact `HEAD2`, `PREFILL_MTP_LEAN`, and `CHUNK_SOLO=8192`.

</details>

Build instructions are in [`docker/README.md`](docker/README.md). Pinned commits and checksums are in [VERSIONS.md](VERSIONS.md).

## Licensing

This repository, the checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), TensorFold (`c05d9ff3`), xgrammar (`v0.2.8`), and the `carbon-v1`/`v2`/`v3`/`v4` patches are Apache-2.0 (pre-0.6.0 TensorFold parts under MIT). The unified runtime image bundles NVIDIA `cuda-compat-13.3` (`610.43.02`) under the NVIDIA Software License Agreement, NVIDIA NCCL `2.30.7` (BSD-3-Clause), and `rdma-core` / `libnl-3` (GPLv2 / BSD-2-Clause / LGPLv2.1). Full attributions are in [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

## Repository layout

| Path | Contents |
|---|---|
| `.sparkrun/registry.yaml` | `sparkrun` registry definition (`1x` and `2x`) |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-2x-dgx-spark.yaml` | `v1.3.0` `2x` DGX Spark (`TP=2` dual-rail RoCEv2 RDMA) recipe |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` | `v1.3.0` `1x` DGX Spark recipe (`-previous.yaml` preserves `v1.1.0`) |
| `docs/BENCHMARKS.md` | Full benchmark tables (`v1.3.0` & `v1.2.0` `2x`/`1x`, `v1.1.0`, `v1.0.0`, `p6`) and Quality Gate report |
| `docs/data/bench.csv` | Machine-readable median benchmark results across all releases |
| `VERSIONS.md` | Release history and pinned component checksums |
| `docker/` | Unified `1x`/`2x` `Dockerfile.runtime`, `sparkrun-serve`, and offline CUDA 13.3 builder Dockerfile |
| `patches/` | Source patch stack from upstream `c05d9ff3` through `carbon-v1`, `carbon-v2`, `carbon-v3`, and `carbon-v4` |
| `scripts/` | Recipe validation, link check, `fidelity_probe.py`, `straggler_probe.py`, `render_charts.py` |
