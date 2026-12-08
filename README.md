# Qwen4-35B-A3B NVFP4 on one NVIDIA DGX Spark

Run [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single DGX Spark with one [`sparkrun`](https://github.com/eugr/sparkrun) command. The recipe pulls a `259.3 MiB` (`271.9 MB`) runtime image built from [TensorFold](https://github.com/ashhart/TensorFold) plus the `carbon-v1` and `carbon-v2` kernel patch sets for the Spark's GB10 chip (`sm_121a`). It serves an OpenAI-compatible API on port `8000` with a 262,144-token context, a 16 GiB radix prefix cache, `xgrammar` structured/tool output, and the model's built-in MTP speculative decoding.

<p align="center">
  <img alt="release: v1.1.0" src="https://img.shields.io/badge/release-v1.1.0-0969da?style=flat-square">
  <img alt="hardware: 1x DGX Spark" src="https://img.shields.io/badge/hardware-1%C3%97%20DGX%20Spark-555555?style=flat-square">
  <img alt="quality gate: passed" src="https://img.shields.io/badge/quality%20gate-passed-2ea44f?style=flat-square">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="v1.1.0 on one DGX Spark: 98 tok/s code on one stream, 443 tok/s combined over 16 streams, 401 tok/s at 32 streams, 4,044 tok/s cold prefill on a 131K-token prompt (4,144 without drafts), 90 of 100 on tool-eval-bench hardmode, 31 s warm-disk boot." src="docs/img/hero-light.svg">
</picture>

Every benchmark number is a median of 3 runs on an idle DGX Spark (`v1.1.0` measured 2026-12-08; `v1.0.0` and `Previous build` measured 2026-12-07). "Previous build" is the unpatched TensorFold build at patch level p6 (`ctrl-p6-mtp`). Full tables, thermal parity notes and the quality gate are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

You need one DGX Spark (GB10, `aarch64`), [`sparkrun`](https://github.com/eugr/sparkrun) 0.3.8 or newer, and about 45 GB free on NVMe: 43.7 GB for the checkpoint and 887.6 MB for the unpacked image.

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

The first run pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (`259.3 MiB` / `271.9 MB` compressed) and downloads the checkpoint at revision `7d83fac3`. On a warm disk, `v1.1.0` answers `/health` in about 30 seconds (down from 90 to 102 seconds in `v1.0.0`). Then send a request to model `qwen4-35b-a3b` (aliases: `qwen4`, `RadixArk/Qwen4-35B-A3B-NVFP4`):

```sh
H=http://<spark>:8000
until [ "$(curl -s -o /dev/null -w '%{http_code}' $H/health)" = 200 ]; do sleep 5; done
curl -s $H/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","temperature":1.0,"top_p":0.95,"top_k":20,"max_tokens":512,"messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

To fetch the checkpoint ahead of time, or roll back to `v1.0.0`:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
# Optional v1.0.0 rollback:
# sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous --hosts <spark> --solo
```

Stop the server with `sparkrun stop --all --hosts <spark>`.

No API key is set by default. Keep port `8000` on a trusted network or put an authenticating proxy in front of it.

## Results

| Workload | Previous build | `v1.0.0` | `v1.1.0` | Change (`v1.1.0` vs `p6`) |
|---|---:|---:|---:|---:|
| Warm-disk boot (`16 GiB` cache gate) | — | 102 s | 31 s | `3.3x` faster than `v1.0.0` |
| Code, one stream (`T=0`) | 74.7 tok/s | 100.3 tok/s | 97.9 tok/s | +31% |
| Math, one stream (`T=0`) | 81.6 tok/s | 105.5 tok/s | 103.0 tok/s | +26% |
| Prose, one stream (`T=0` / `T=1.0`) | 60.1 / 54.6 tok/s | 74.9 / 73.9 tok/s | 74.0 / 74.7 tok/s | +23% / +37% |
| Code, 8 streams combined (`T=0`) | 268.4 tok/s | 345.6 tok/s | 333.3 tok/s | +24% |
| Code, 16 streams combined (`T=0`) | 365.5 tok/s | 456.0 tok/s | 442.7 tok/s | +21% |
| Code, 32 streams combined (`T=0`) | 265.2 tok/s | 375.2 tok/s | 400.7 tok/s | +51% (`+6.8%` vs `v1.0.0`) |
| Prose, 32 streams combined (`T=1.0`) | 253.5 tok/s | 333.5 tok/s | 417.9 tok/s | +65% (`+25.3%` vs `v1.0.0`) |
| Cold prefill, 8K-token prompt (MTP \| `--no-drafts`) | 4,021 tok/s | 4,266 \| 4,321 tok/s | 4,308 \| 4,432 tok/s | +7% / +10% |
| Cold prefill, 131K-token prompt (MTP \| `--no-drafts`) | 3,481 tok/s | 3,944 \| 4,030 tok/s | 4,044 \| 4,144 tok/s | +16% / +19% |

In `v1.1.0`, `TF_FLASHNEXT_MTP_MAX_LANES=20` and `>16`-lane chunked MTP batching lift `c32` combined output from `375.2` to `400.7 tok/s` on code and from `333.5` to `417.9 tok/s` on prose (`T=1.0`), while `--no-drafts` reaches `447.9 tok/s` on `c32` prose. Matched back-to-back A/B testing at identical SoC thermal state verified `v1.1.0` `c1..c16` decode is `+0.4%` faster than `v1.0.0`; the 1–3% difference between day and night full matrices reflects ambient GB10 clock/thermal drift (detailed in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.1.0: 97, 236, 333, 443, 401 tok/s at 1, 4, 8, 16, 32 requests. Previous build: 74, 189, 268, 366, 265. v1.1.0 with the opt-in drafter: 135, 275, 278, 313, 404." src="docs/img/concurrency-light.svg">
</picture>

### Quality gate (`v1.1.0` unbroken single container)

All checks passed on one `gate-carbon-v2` container (`boot_s=31`, `--context 262144 --prompt-cache-gib 16 --parallel 32`):

| Check | Pass bar | Result |
|---|---:|---:|
| `tool-eval-bench --hardmode`, 88 scenarios | 88 / 100 | 90 / 100 |
| `TC-45`, `tool_choice="required"`, 5 trials | 5 / 5 | 5 / 5 (`65 ms` TTFT) |
| Straggler ratio at 5 to 16 concurrent requests | 1.05 or lower | 1.03 |
| Long-context retrieval at `temperature=0`, prompts up to 234,979 tokens | 120 / 120 | 120 / 120 |
| Long-context retrieval at `temperature=1.0`, two passes | 232 / 240 | 238 / 240 |
| Lowest free memory during the gate | 5,120 MB | 56,449 MB |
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

The engine can also run `RadixArk/Qwen4-35B-A3B-Dflash2` as an external drafter through `--drafter`. On one stream in `v1.1.0` it reaches `137.9 tok/s` on code (`T=0`) and `160.2 tok/s` on math (`T=0`). It is slower than the built-in MTP head on prose (`72.6` against `74.0 tok/s`) and on code at 8 and 16 concurrent requests (`277.5` and `312.7` against `333.3` and `442.7 tok/s` combined).

The recipe does not ship it because the drafter repository publishes no license. Setup steps are in [`recipes/README.md`](recipes/README.md).

## How this compares to other DGX Spark engines

- **[`KI-Gilde/infernix-dgx-spark`](https://github.com/KI-Gilde/infernix-dgx-spark) / [`eugene-kamenev/Infernix-dgx-spark-gb10`](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10)** (see also [Spark Arena](https://spark-arena.com) by `kenwaylabs`): Uses a custom C++/CUDA persistent megakernel paired with Paged-MTP-5 to lead single-stream short- and medium-context decode (`~141 tok/s` at 0 ctx, `~108 tok/s` at 16K ctx), under a PolyForm Noncommercial license with a `max_seqs=8` concurrency cap. For single-user non-commercial short-context interactive work, Infernix is faster on `c1`.
- **This repository (Apache-2.0 TensorFold `carbon-v2`):** Built for full `262,144`-token context (verified exact retrieval up to `235K` tokens), `c1..c32` concurrent serving (`442.7 tok/s` code, `447.9 tok/s` `--no-drafts` prose) with a `16 GiB` radix prefix cache, `xgrammar`-enforced `tool_choice="required"` (`TC-45 5/5`), `30 s` boot, and a `259.3 MiB` `sparkrun` container image (plus opt-in local DFlash2 reaching `137.9` / `160.2 tok/s` `c1`).
- **Known limitations:** Single-node `1x` DGX Spark recipe; no API authentication enabled by default on port `8000`; external `DFlash2` drafter left opt-in without an upstream license.

## What the kernel patches change

<details open>
<summary>Four changes in <code>patches/carbon-v2/</code> (on top of <code>carbon-v1</code>)</summary>

1. Fast LUT `dense-q8` boot quantization (`f674ffe47`). Replaces cold startup conversion with a 64 KB BF16-to-FP32 lookup table and row-major MXFP8 path, cutting boot time from `93–102 s` down to `24–33 s` (`31 s` on the 16 GiB cache gate).
2. Adaptive high-concurrency MTP and GPU top-k (`TF_FLASHNEXT_MTP_MAX_LANES=20`). Throttles speculative lanes once active concurrency passes `20` lanes, chunks `>16`-lane MTP passes cleanly, and draws greedy/mixed top-k on GPU (`cuda_device_draw.zig`), improving `c32` combined throughput by `+6.8%` on code and `+25.3%` on prose `T=1.0`.
3. Cold prefill HC + MXFP8 path (`f674ffe47`, `a91703bc4`). Refines cold prefill (`+2.5%` to `+2.7%` at `32K..131K` over `v1.0.0`, reaching `4,044 tok/s` MTP / `4,144 tok/s` `--no-drafts` at `131K`) while keeping decode HC paths isolated.
4. CUDA graph cache stability (`0c2bea59c`). Preserves captured `c.map` CUDA graphs when clearing `c.seen` at `4 * max_graphs` (`cuda_window_graph.zig`) and skips `HeadManyKey` capture on heterogeneous `> 8`-lane absorb passes (`cuda_mtp_pieces.zig`).

</details>

<details>
<summary>Seven foundational changes in <code>patches/carbon-v1/</code>, with their switches</summary>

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

This repository, the checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), TensorFold (`c05d9ff3`), xgrammar (`v0.2.8`) and the `carbon-v1` / `carbon-v2` patches are Apache-2.0, with upstream pre-0.6.0 TensorFold parts under MIT. The container image bundles NVIDIA `cuda-compat-13.3` (`610.43.02`) from `nvcr.io/nvidia/pytorch:26.07-py3` under the NVIDIA Software License Agreement and Product-Specific Terms for NVIDIA AI Products. Full terms and third-party attributions are in [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

## Repository layout

| Path | Contents |
|---|---|
| `.sparkrun/registry.yaml` | `sparkrun` registry definition |
| `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` | `v1.1.0` single-node recipe (`-previous.yaml` preserves `v1.0.0` rollback) |
| `docs/BENCHMARKS.md` | Full benchmark tables (`v1.1.0`, `v1.0.0`, `ctrl-p6-mtp`) and Quality Gate report |
| `docs/data/bench.csv` | Machine-readable median benchmark results across all releases |
| `VERSIONS.md` | Release history and pinned component checksums |
| `docker/` | Runtime Dockerfile (`259.3 MiB` compressed) and offline CUDA 13.3 builder Dockerfile |
| `patches/` | Source patch stack from upstream `c05d9ff3` through `carbon-v1` and `carbon-v2` |
| `scripts/` | Recipe validation, link check, `fidelity_probe.py`, `straggler_probe.py`, `render_charts.py` |
