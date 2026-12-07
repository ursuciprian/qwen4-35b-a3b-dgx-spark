# Benchmarks and quality gate

Qwen4-35B-A3B NVFP4 on one NVIDIA DGX Spark, release `v1.0.0` (`carbon-v1`). All arms were measured on 2026-12-07.

## Summary

- Against the previous build (`ctrl-p6-mtp`), `v1.0.0` decodes 23% to 42% faster in every measured code, prose and math cell from 1 to 32 concurrent requests.
- Cold prefill is 3.9% to 13.3% faster, with the larger gains on longer prompts.
- The quality gate passed on all seven checks.
- Other arms beat the shipped default in some cells. The opt-in drafter is faster on one-stream code and math, and at 32 concurrent requests both the drafter and `--no-drafts` produce more combined output than the default where they were measured. Sections 1 to 3 have the numbers.
- Boot to `/health` takes 101 s on `v1.0.0` against 37 s on the previous build.

## Setup

| Item | Value |
|---|---|
| Hardware | One idle, single-tenant NVIDIA DGX Spark: GB10, `sm_121a`, 48 SMs, 128 GB unified LPDDR5x |
| Host software | Ubuntu kernel `6.17.0-1032-nvidia`, host driver `580.173.02`, `cuda-compat-13.3` (`libcuda.so.610.43.02`) |
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0) |
| Server flags, all arms | `--context 262144 --prompt-cache-gib 0 --parallel 32` |

| Arm | Image | Configuration |
|---|---|---|
| `ctrl-p6-mtp` (previous build) | `zigtf-qwen4:c05d9ff3-p6` (`sha256:b20d3b56c8f7...`) | `TABLE_WARM=1 GATHER_EARLY=1 ATTN_LANES=1 KV_PAGES=4096` |
| `carbon-v1-mtp` (shipped `v1.0.0`) | `zigtf-qwen4:carbon-v1` (`sha256:c40e86f58eb8...`, tree `41561eaaa`) | Recipe `env:` block, built-in Apache-2.0 MTP head |
| `carbon-v1-plain` | same as `carbon-v1-mtp` | `--no-drafts` |
| `carbon-v1-df2` | same as `carbon-v1-mtp` | `--drafter RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21`) with `TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1` |

The recipe `env:` block sets `MXFP8_TC=1`, `MOE_FP4_TC=1`, `QSA_TC=1`, `HC_Q8_FUSE=1`, `ROUTER_FAST=1`, `MOE_PDL=1`, `HEAD2_COMPACT=1`, `DENSE_Q8=3`, `CHUNK_SOLO=8192` and `PREFILL_MTP_LEAN=1`, among others. The full list is in the recipe file.

The published image `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` (`sha256:fff5a15d6e19...`, 259.1 MB compressed, 887 MB unpacked) repackages the `carbon-v1` binaries without changing them: `tensorfold-native` is `sha256:f765f811...` and `libtfgrammar.so` is `sha256:9b3e33f8...` in both.

### Method

Each cell ran 3 times and the tables report the median. Decode cells show two values, `per-request decode tok/s / combined end-to-end output tok/s`. Code and prose requests generate 512 tokens. Math requests run until the model stops. Prefill requests send a cold, uncached prompt and generate 16 tokens. In the row labels, `c8` means 8 concurrent requests.

## 1. Decode speed, code

Thinking off, 512 output tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.0.0: 99, 244, 346, 456, 375 tok/s at 1, 4, 8, 16, 32 requests. Previous build: 74, 189, 268, 366, 265. v1.0.0 with the opt-in drafter: 138, 291, 296, 320, 421." src="img/concurrency-light.svg">
</picture>

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `carbon-v1-mtp` (req / agg) | `carbon-v1-mtp` vs `p6` | `carbon-v1-plain` (req / agg) | `carbon-v1-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 74.7 / 74.0 | 100.3 / 99.2 | +34.2% / +33.9% | 54.2 / 53.9 | 140.3 / 137.7 | +87.7% / +86.0% |
| `c4` | 49.4 / 188.5 | 63.6 / 244.3 | +28.9% / +29.6% | not run | 77.2 / 290.7 | +56.4% / +54.2% |
| `c8` | 36.0 / 268.4 | 46.6 / 345.6 | +29.6% / +28.8% | not run | 45.0 / 296.1 | +25.0% / +10.3% |
| `c16` | 25.1 / 365.5 | 30.9 / 456.0 | +22.7% / +24.8% | not run | 21.4 / 320.0 | -14.7% / -12.5% |
| `c32` | 8.9 / 265.2 | 12.6 / 375.2 | +41.8% / +41.5% | not run | 13.6 / 421.1 | +53.7% / +58.8% |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `carbon-v1-mtp` (req / agg) | `carbon-v1-mtp` vs `p6` | `carbon-v1-plain` (req / agg) | `carbon-v1-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 72.5 / 71.9 | 96.3 / 95.3 | +32.7% / +32.5% | 54.5 / 54.3 | 129.7 / 127.6 | +78.8% / +77.5% |
| `c4` | 47.7 / 180.7 | 61.5 / 236.4 | +28.9% / +30.8% | 37.5 / 148.5 | 75.1 / 282.5 | +57.4% / +56.3% |
| `c8` | 35.3 / 262.2 | 45.0 / 334.1 | +27.4% / +27.4% | 28.9 / 228.7 | 42.8 / 277.3 | +21.4% / +5.7% |
| `c16` | 24.3 / 356.6 | 30.3 / 449.3 | +24.7% / +26.0% | 20.6 / 324.5 | 22.4 / 320.0 | -8.0% / -10.3% |
| `c32` | 8.8 / 260.8 | 12.1 / 364.0 | +38.2% / +39.6% | 14.1 / 441.4 | 13.5 / 417.2 | +53.8% / +60.0% |

## 2. Decode speed, prose

Thinking off, 512 output tokens.

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `carbon-v1-mtp` (req / agg) | `carbon-v1-mtp` vs `p6` | `carbon-v1-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|
| `c1` | 60.1 / 59.7 | 74.9 / 74.3 | +24.6% / +24.5% | 63.2 / 62.8 | +5.2% / +5.2% |
| `c4` | 39.8 / 148.9 | 52.5 / 193.8 | +31.9% / +30.2% | 50.5 / 175.3 | +26.9% / +17.7% |
| `c8` | 29.8 / 223.4 | 38.8 / 288.5 | +30.2% / +29.1% | 34.9 / 235.9 | +17.0% / +5.6% |
| `c16` | 21.0 / 309.1 | 27.6 / 406.1 | +31.4% / +31.4% | 20.4 / 316.8 | -2.7% / +2.5% |
| `c32` | 8.6 / 255.1 | 11.4 / 343.1 | +32.6% / +34.5% | 14.1 / 439.4 | +64.9% / +72.2% |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `carbon-v1-mtp` (req / agg) | `carbon-v1-mtp` vs `p6` | `carbon-v1-plain` (req / agg) | `carbon-v1-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 54.6 / 54.2 | 73.9 / 73.3 | +35.4% / +35.2% | 54.9 / 54.6 | 69.5 / 69.0 | +27.3% / +27.2% |
| `c4` | 38.5 / 143.4 | 50.2 / 188.6 | +30.3% / +31.5% | 37.5 / 148.6 | 47.2 / 178.1 | +22.4% / +24.2% |
| `c8` | 28.7 / 211.6 | 37.4 / 278.4 | +30.2% / +31.6% | 29.0 / 228.9 | 33.3 / 230.1 | +15.9% / +8.7% |
| `c16` | 20.3 / 299.2 | 26.6 / 392.4 | +30.9% / +31.1% | 21.0 / 331.0 | 20.3 / 315.3 | 0.0% / +5.4% |
| `c32` | 8.5 / 253.5 | 11.2 / 333.5 | +31.8% / +31.6% | 14.7 / 460.4 | 14.0 / 436.0 | +65.3% / +72.0% |

## 3. Decode speed, math

Thinking off, generation runs until the model stops.

| Cell | `ctrl-p6-mtp` (req / agg) | `carbon-v1-mtp` (req / agg) | `carbon-v1-mtp` vs `p6` | `carbon-v1-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|
| `math c1 T=0` | 81.6 / 79.8 | 105.5 / 102.3 | +29.3% / +28.2% | 163.6 / 152.4 | +100.4% / +91.0% |
| `math c1 T=0.6` | 77.8 / 76.2 | 105.3 / 102.4 | +35.3% / +34.3% | 157.1 / 148.0 | +101.9% / +94.2% |
| `math c8 T=0` | 39.4 / 227.4 | 49.8 / 286.3 | +26.3% / +25.9% | 46.0 / 274.9 | +16.6% / +20.9% |
| `math c8 T=0.6` | 39.2 / 214.4 | 49.3 / 277.0 | +25.8% / +29.2% | 47.5 / 273.0 | +21.3% / +27.4% |

## 4. Cold prefill speed

Prompt cache off (`--prompt-cache-gib 0`), one request at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.svg">
  <img alt="Cold prefill speed by prompt size. v1.0.0: 4,369, 4,266, 4,154, 3,944 tok/s at 2K, 8K, 32K, 131K tokens. Previous build: 4,206, 4,021, 3,899, 3,481." src="img/prefill-light.svg">
</picture>

| Cold prompt size | `ctrl-p6-mtp` | `carbon-v1-mtp` | vs `p6` | `carbon-v1-plain` | vs `p6` |
|---|---:|---:|---:|---:|---:|
| ~2K (2,046 tok) | 4,206.4 tok/s (0.49 s) | 4,368.9 tok/s (0.47 s) | +3.9% | 4,415.6 tok/s (0.46 s) | +5.0% |
| ~8K (8,188 tok) | 4,021.2 tok/s (2.04 s) | 4,266.4 tok/s (1.92 s) | +6.1% | 4,320.6 tok/s (1.89 s) | +7.4% |
| ~32K (32,759 tok) | 3,898.7 tok/s (8.40 s) | 4,153.9 tok/s (7.88 s) | +6.5% | 4,259.8 tok/s (7.69 s) | +9.3% |
| ~131K (131,037 tok) | 3,481.2 tok/s (37.64 s) | 3,943.8 tok/s (33.21 s) | +13.3% | 4,030.2 tok/s (32.51 s) | +15.8% |

Builds before `carbon-v1` that enabled `TF_FLASHNEXT_DENSE_Q8=3` with `HEAD2` were 12% slower than `ctrl-p6-mtp` on 8K and 32K prompts (3,517 and 3,411 tok/s), because they had no prompt-size MXFP8 Tensor Core tile. `carbon-v1` adds the native `sm_121a` `mxf8f6f4` dense GEMM (`MXFP8_TC=1`), fused `hcup_mix`, the `mxf4nvf4` MoE path (`MOE_FP4_TC=1`, `route_tile=128`), the BF16 Tensor Core QSA indexer (`QSA_TC=1`), `CHUNK_SOLO=8192` and `PREFILL_MTP_LEAN=1`. With those, prefill is 3.9% to 13.3% faster than `ctrl-p6-mtp`, and 5.0% to 15.8% faster with `--no-drafts`.

## 5. Quality gate

Run on `carbon-v1-mtp` with the shipped recipe configuration, including the 16 GiB prompt cache.

| Check | Pass bar | Measured | Verdict |
|---|---|---|---|
| `tool-eval-bench --hardmode` (88 scenarios, `T=0`, thinking on) | >= 88 / 100 | 92 / 100 (162/176 pts, responsiveness 72/100, median turn 1.6 s) | PASS |
| `TC-45` (`tool_choice="required"`, 5 trials) | 5 / 5 | 5 / 5 (100.0 ± 0.0 / 100, `Pass@5 = 100%`, `Pass^5 = 100%`, 64 ms TTFT) | PASS |
| `straggler` (`c5, c6, c7, c8, c12, c16` × 3 rounds = 18 cells) | `max/median <= 1.05` | worst 1.03 (`c8/c12/c16` all 1.00 to 1.01, 0 preemptions, 0.00 s queue time) | PASS |
| `Retrieval Rule 2`, `T=0` (8K, 32K, 64K, 128K + seeds 11, 13 @ 128K) | 120 / 120 exact | 120 / 120 (100.0% exact up to 234,979 actual tokens, 0.00 typo rate) | PASS |
| `Retrieval Rule 2`, `T=1.0` (`top_p=0.95, top_k=20`, 2 full passes) | >= 232 / 240 (`misses <= 8`) | 234 / 240 (`misses = 6 <= 8`, 0.00 typo rate) | PASS |
| Memory floor (`MemAvailable` over entire gate run) | >= 5,120 MB | 55,250 MB lowest observed | PASS |
| Server stability (HTTP 5xx / `U+FFFD` replacement chars) | 0 / 0 | 0 HTTP 5xx, 0 `U+FFFD` | PASS |

### Retrieval Rule 2 by depth

| Depth label | Actual prompt tokens | `T=0` Exact | `T=1.0` Pass A | `T=1.0` Pass B | Typo rate |
|---|---:|---:|---:|---:|---:|
| 8,000 (seed 7) | 14,976 | 20 / 20 | 19 / 20 | 18 / 20 | 0.00 |
| 32,000 (seed 7) | 59,082 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 64,000 (seed 7) | 117,371 | 20 / 20 | 18 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 7) | 234,979 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 11) | 233,848 | 20 / 20 | 20 / 20 | 19 / 20 | 0.00 |
| 128,000 (seed 13) | 234,555 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| Total | | 120 / 120 | 117 / 120 | 117 / 120 | 0.00 |

## 6. Boot time and memory

| Arm | Boot to `/health` 200 | Lowest `MemAvailable` |
|---|---:|---:|
| `ctrl-p6-mtp` (`--prompt-cache-gib 0`) | 37 s | 71,720 MB |
| `carbon-v1-mtp` (`--prompt-cache-gib 0`) | 101 s | 67,699 MB |
| `carbon-v1-plain` (`--prompt-cache-gib 0`) | 93 s | 82,732 MB |
| `carbon-v1-df2` (`--prompt-cache-gib 0`) | 100 s | 64,584 MB |
| `gate-carbon-v1` (`--prompt-cache-gib 16`, 235K ctx) | 102 s | 55,250 MB |
