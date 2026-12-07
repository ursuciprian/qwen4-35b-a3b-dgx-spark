# Qwen4-35B-A3B NVFP4 on 1x NVIDIA DGX Spark (`v1.0.0`)

`sparkrun` recipe, prebuilt slim GHCR runtime (`259 MB` download), and native Blackwell (`sm_121a`) CUDA/Zig kernel patch set for running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single NVIDIA DGX Spark (GB10, 48 SMs, 128 GB unified LPDDR5x) with [TensorFold](https://github.com/ashhart/TensorFold) native, built-in MTP speculative decoding, 262,144-token context, and OpenAI-compatible API on port `8000`.

<p align="center">
  <img alt="release: v1.0.0" src="https://img.shields.io/badge/release-v1.0.0-0969da?style=flat-square">
  <img alt="hardware: 1x DGX Spark" src="https://img.shields.io/badge/hardware-1%C3%97%20DGX%20Spark-555555?style=flat-square">
  <img alt="quality gate: passed" src="https://img.shields.io/badge/quality%20gate-passed-2ea44f?style=flat-square">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square">
</p>

## Headline Results (`v1.0.0` / `carbon-v1`, 1x DGX Spark)

| Metric | `ctrl-p6-mtp` (Baseline) | `v1.0.0` (`carbon-v1-mtp`) | Delta | `carbon-v1-df2` (Opt-in `--drafter`) |
|---|---:|---:|---:|---:|
| **TG `c1` Code (`T=0` / `T=1.0`)** | `74.7` / `72.5 tok/s` | **`100.3` / `96.3 tok/s`** | **+34.2% / +32.7%** | **`140.3` / `129.7 tok/s`** |
| **TG `c1` Math (`T=0` / `T=0.6`)** | `81.6` / `77.8 tok/s` | **`105.5` / `105.3 tok/s`** | **+29.3% / +35.3%** | **`163.6` / `157.1 tok/s`** |
| **TG `c1` Prose (`T=0` / `T=1.0`)** | `60.1` / `54.6 tok/s` | **`74.9` / `73.9 tok/s`** | **+24.6% / +35.4%** | `63.2` / `69.5 tok/s` |
| **TG Aggregate `c8` / `c16` Code (`T=0`)** | `268.4` / `365.5 tok/s` | **`345.6` / `456.0 tok/s`** | **+28.8% / +24.8%** | `296.1` / `320.0 tok/s` |
| **TG Aggregate `c32` Code / Prose (`T=0`)** | `265.2` / `255.1 tok/s` | **`375.2` / `343.1 tok/s`** | **+41.5% / +34.5%** | `421.1` / `439.4 tok/s` |
| **Cold Prefill 8K / 32K (`--prompt-cache-gib 0`)** | `4,021` / `3,899 tok/s` | **`4,266` / `4,154 tok/s`** | **+6.1% / +6.5%** | — |
| **Cold Prefill 131K (`--prompt-cache-gib 0`)** | `3,481 tok/s` (`37.6 s`) | **`3,944 tok/s`** (`33.2 s`) | **+13.3%** | — |
| **`tool-eval-bench --hardmode` (88 scenarios)** | — | **`92 / 100`** (`>= 88` PASS) | — | — |
| **`TC-45` (`tool_choice=required`) & `straggler`** | — | **`5/5` (`100%`)**, max ratio **`1.03`** | — | — |
| **`Retrieval Rule 2` (up to `234,979` actual tok)** | — | **`T=0 120/120`**, **`T=1.0 234/240`** | PASS | — |

Full methodology, 4-arm comparison tables (`ctrl-p6-mtp`, `carbon-v1-mtp`, `carbon-v1-plain`, `carbon-v1-df2`), and per-depth retrieval breakdowns: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**. Component checksums and release history: **[VERSIONS.md](VERSIONS.md)**.

## Quick Start

Requirements:
- 1x NVIDIA DGX Spark (GB10, `aarch64`), [`sparkrun`](https://github.com/eugr/sparkrun) >= 0.3.8
- ~45 GB free on NVMe (`43.7 GB` checkpoint + `887 MB` runtime image, `259 MB` compressed download)

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

First run pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` (`259.1 MB` compressed) and downloads `RadixArk/Qwen4-35B-A3B-NVFP4` (`7d83fac3`, Apache-2.0). To pre-fetch the checkpoint beforehand:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
```

Wait for readiness on `http://<spark>:8000/health` (~90–102 s on warm disk), then query `http://<spark>:8000/v1/chat/completions` with model `qwen4-35b-a3b` (aliases `RadixArk/Qwen4-35B-A3B-NVFP4` and `qwen4`):

```sh
H=http://<spark>:8000
until [ "$(curl -s -o /dev/null -w '%{http_code}' $H/health)" = 200 ]; do sleep 5; done
curl -s $H/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":512,"messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

Optional long-context needle verification (expects `exact 20` at both depths):

```sh
git clone https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark && cd qwen4-35b-a3b-dgx-spark
python3 scripts/fidelity_probe.py --base $H --model qwen4-35b-a3b --depths 8000,32000 --temperature 0
```

- **Sampling:** Use Qwen4's recommended parameters — **Thinking ON:** `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0` (or `temperature=0` for deterministic tool execution); **Thinking OFF:** `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
- **Optional local DFlash2 drafter:** See [`recipes/README.md`](recipes/README.md) for running `RadixArk/Qwen4-35B-A3B-Dflash2` via `--drafter` (`140.3 tok/s` code `c1`, `163.6 tok/s` math `c1`; kept opt-in because the upstream drafter repo publishes no license and default MTP scales better at `c8..c16`).
- **Security:** No API key is enabled by default; keep port `8000` on a trusted network or behind an authenticating proxy. Stop with `sparkrun stop --all --hosts <spark>`.

## `carbon-v1` Kernel & Engine Architecture (`sm_121a`)

All kernel changes live in [`patches/carbon-v1/`](patches/carbon-v1/):

1. **Native Blackwell `sm_121a` PTX & Hardware FP Decode:** Compiles CUDA fatbins with `-gencode=arch=compute_121a,code=sm_121a` and `-DTF_NATIVE_FP_DECODE` (`cvt.rn.bf16x2.e2m1x2` / `.e4m3x2`), paired with `cuda-compat-13.3` (`libcuda.so.610.43.02`) for host driver 580.x compatibility.
2. **W8A8 `mxf8f6f4` Dense Prefill GEMM + Fused `hcup_mix` (`TF_FLASHNEXT_MXFP8_TC=1`):** `128x128` / `64x64` block-scaled FP8 Tensor Core GEMMs, vectorized 128B-coalesced MXFP8 quantization (`tf_mxfp8_quant_fast`), fused `tf_gemm_mxfp8_tc_hcup_mix` (removing `8.04 GB/chunk` of `s.hc_up` traffic and 80 `fn_hc_dense_mix8` launches), and exact `m16n8k32` `SFA` lane mapping (`r_lo` on `t == 0`, `r_hi` on `t == 1`, `cos = 0.99964` across all Qwen4 shapes).
3. **W4A4 `mxf4nvf4` Grouped MoE Prefill (`TF_FLASHNEXT_MOE_FP4_TC=1`):** Native `sm_121a` `BM=128` grouped NVFP4 experts with `route_tile = 128` (eliminating `pt=64` double weight reads).
4. **BF16 Tensor Core QSA Indexer (`TF_FLASHNEXT_QSA_TC=1`):** `m16n8k16` Tensor Core scorer (`fn_qsa_scores_tc` / `_paged`, 3.65x faster at 32K, `0.3%` of prefill time).
5. **Fused 2-Kernel PDL MXFP8 HC Decode (`TF_FLASHNEXT_HC_Q8_FUSE=1`):** Combines `down+act+inj` and `up+mix` with Programmatic Dependent Launch overlap and exact `/ STREAMS` + `2.0 * sigmoid` scaling.
6. **Single-Launch MoE Router + MoE Wave PDL (`TF_FLASHNEXT_ROUTER_FAST=1`, `TF_FLASHNEXT_MOE_PDL=1`):** Replaces multi-kernel routing setup with bit-exact `tf_route_fused_plan` and enables `.pdl = true` on MoE waves.
7. **Compact `HEAD2` Proposal + Prefill Scheduling (`TF_FLASHNEXT_HEAD2_COMPACT=1`, `TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, `TF_FLASHNEXT_CHUNK_SOLO=8192`):** Compact top-256 head scoring with `round_rows = 128`, lean MTP KV-only prefill, and 8,192-row solo prefill chunks when no concurrent stream is decoding.

## Licensing & Notices

This repository, the checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), TensorFold (`c05d9ff3`), xgrammar (`v0.2.8`), and the `carbon-v1` patches are Apache-2.0 (with upstream pre-0.6.0 TensorFold parts under MIT). The container image bundles NVIDIA `cuda-compat-13.3` (`610.43.02`) from `nvcr.io/nvidia/pytorch:26.07-py3` under the NVIDIA Software License Agreement and Product-Specific Terms for NVIDIA AI Products. See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for full terms and third-party attributions.

## Repository Layout

- `.sparkrun/registry.yaml` — `sparkrun` registry definition
- `recipes/qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml` — quality-gated `v1.0.0` single-node DGX Spark recipe
- `docs/BENCHMARKS.md` — full 4-arm benchmark and Quality Gate report
- `VERSIONS.md` — release history and pinned component checksums
- `docker/` — slim runtime Dockerfile (`259 MB` compressed) and offline CUDA 13.3 builder Dockerfile
- `patches/` — full source patch stack from upstream `c05d9ff3` through `carbon-v1`
- `scripts/` — recipe validation, link checks, long-context `fidelity_probe.py`, and `straggler_probe.py`
