# Benchmarks and quality gate

Qwen4-35B-A3B NVFP4 on **2x NVIDIA DGX Spark (`TP=2` over dual-rail 200 GbE ConnectX-7 RoCEv2 RDMA)** and **1x NVIDIA DGX Spark (`TP=1`)**: release `v1.3.0` (`carbon-v4`, measured 2026-12-09) compared against `v1.2.0` (`carbon-v3`, 2026-12-09), `v1.1.0` (`carbon-v2`, 2026-12-08), `v1.0.0` (`carbon-v1`, 2026-12-07), and the unpatched `ctrl-p6-mtp` baseline (`2026-12-07`). Raw CSV summary: [`data/bench.csv`](data/bench.csv).

## Summary

- **Single-stream & high-batch decode (`2x TP=2` `v1.3.0` vs `2x v1.2.0` and `1x v1.1.0`):**
  - Code `c1` `T=0`: **`119.0` req / `117.6` agg tok/s** (`+5.4%` vs `2x v1.2.0`, `+21.6%` vs `1x v1.1.0`, `+59.3%` vs `p6`; `0.06 s` TTFT).
  - Code `c1` `T=1.0` (model card): **`115.6` req / `114.2` agg tok/s** (`+11.7%` vs `2x v1.2.0`).
  - Math `c1` `T=0` / `T=0.6`: **`127.4` / `121.5` req tok/s** (`+4.0%` / `+2.4%` vs `2x v1.2.0`, `+23.7%` / `+18.1%` vs `1x v1.1.0`).
  - Prose `c1` `T=0` / `T=1.0`: **`93.9` / `89.5` req tok/s** (`+15.4%` / `+12.4%` vs `2x v1.2.0`, `+26.9%` / `+19.8%` vs `1x v1.1.0`).
  - Code `c16 / c32` `T=0`: **`533.7` / `564.7` agg tok/s** (`36.5` / `23.1` req; `+19.7%` / `+17.9%` vs `2x v1.2.0`, `+40.9%` at `c32` vs `1x v1.1.0`, **`+112.9%`** vs `p6`).
  - Prose `c16 / c32` `T=0`: **`459.1` / `475.5` agg tok/s** (`+21.7%` / `+21.3%` vs `2x v1.2.0`).
  - Plain (`--no-drafts`) `2x` code `c1`: **`68.6` req (`T=0`) / `67.9` req (`T=1.0`) tok/s** (**`+24.3%` / `+21.5%`** vs `2x v1.2.0` plain via direct RoCEv2 RDMA + fused BF16 HC writeback); `c4 / c8 / c16 / c32`: **`193.1 / 295.1 / 417.6 / 453.1` agg tok/s** (`+33.7%` to `+34.5%` at `c4..c16` vs `1x` plain).
  - **`1x` `v1.3.0` (`TF_FLASHNEXT_MTP_MAX_LANES=32`):** lifts `1x` `c32` code `T=0` from `397.5` -> **`545.7` agg tok/s (`+37.3%`)** and `c32` prose `T=0` from `417.2` -> **`484.9` agg tok/s (`+16.2%`)**.
- **Cold prefill (`2K / 8K / 32K / 131K`):**
  - `2x TP=2` MTP: **`4,621 / 4,720 / 4,640 / 4,485` tok/s** (`131K` in **`29.22 s`**, `+2.4%` at `131K` vs `2x v1.2.0`, `+10.9%` vs `1x v1.1.0`, `+28.8%` vs `p6`).
  - `2x TP=2` `--no-drafts`: **`4,683 / 4,793 / 4,756 / 4,543` tok/s** (`131K` in **`28.84 s`**, `+2.3%` at `131K` vs `2x v1.2.0` plain, `+9.6%` vs `1x v1.1.0` plain).
- **Full unbroken `2x TP=2` Quality Gate (`gate-carbon-v4-tp2`, `boot_s=69 s`, `--prompt-cache-gib 16 --parallel 32`):**
  - `hardmode` **`91/100`** (`161/176` pts, responsiveness `78/100`, median turn `1.3 s`), `TC-45` **`5/5`** (`39 ms` TTFT), `straggler` worst **`1.02`** (`0` preemptions), `Retrieval Rule 2` **`T=0 120/120` exact** up to `234,979` tokens & **`T=1.0 239/240`**, lowest `MemAvailable` **`71,840 MB` (`dgx-01`) / `78,227 MB` (`dgx-02`)**, `0` HTTP 5xx, `0` `U+FFFD`.

## Setup

| Item | Value |
|---|---|
| Hardware (`2x`) | Two idle NVIDIA DGX Sparks (`dgx-01`, `dgx-02`): 2x GB10, `sm_121a`, 96 SMs total, 256 GB unified LPDDR5x, dual-rail 200 GbE ConnectX-7 RoCEv2 (`rocep1s0f1`, `roceP2p1s0f1`, MTU `9000`, direct RDMA verbs `2 HCAs x 2 stripes/peer` + NCCL fallback) |
| Hardware (`1x`) | One idle NVIDIA DGX Spark (`dgx-02`): GB10, `sm_121a`, 48 SMs, 128 GB unified LPDDR5x |
| Host software | Ubuntu kernel `6.17.0-1032-nvidia`, host driver `580.173.02`, `cuda-compat-13.3` (`libcuda.so.610.43.02`), NCCL `2.30.7`, `rdma-core` |
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0) |
| Server flags, bench arms | `--context 262144 --prompt-cache-gib 0 --parallel 32` (`--prompt-cache-gib 16` for Quality Gate); `TF_ROCE=1` & `TF_FLASHNEXT_WINDOW_GRAPH=0` on `2x`, `TF_FLASHNEXT_MTP_MAX_LANES=32` on both `1x` & `2x` |

### Method

Each cell ran 3 times and the tables report the median (all 86 `v1.3.0` cells / 258 runs completed with `0` errors). Decode cells show `per-request decode tok/s / combined end-to-end output tok/s`. Code and prose requests generate 512 tokens; math requests run until EOS. Cold prefill requests send an uncached prompt and generate 16 tokens.

## 1. Decode speed, code

Thinking off, 512 output tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.3.0 2x Spark TP=2: 118, 291, 407, 534, 565 tok/s at 1, 4, 8, 16, 32 requests. v1.2.0 2x Spark TP=2: 112, 268, 357, 446, 479. Previous build: 74, 189, 268, 366, 265." src="img/concurrency-light.svg">
</picture>

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (1x) | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x TP=2)** | `2x v1.3.0` vs `2x v1.2.0` |
|---|---:|---:|---:|---:|---:|
| `c1` | 74.7 / 74.0 | 96.6 / 95.5 | 112.9 / 111.8 | **119.0 / 117.6** | **+5.4% / +5.2%** |
| `c4` | 49.4 / 188.5 | 60.6 / 232.8 | 69.6 / 267.8 | **75.9 / 291.1** | **+9.1% / +8.7%** |
| `c8` | 36.0 / 268.4 | 44.5 / 325.3 | 48.8 / 356.5 | **56.2 / 406.7** | **+15.2% / +14.1%** |
| `c16` | 25.1 / 365.5 | 29.6 / 437.0 | 30.1 / 446.0 | **36.5 / 533.7** | **+21.3% / +19.7%** |
| `c32` | 8.9 / 265.2 | 18.8 / **545.7** | 19.3 / 479.0 | **23.1 / 564.7** | **+19.7% / +17.9%** |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x)** | `v1.3.0-1x-plain` (1x) | **`v1.3.0-2x-plain` (2x)** |
|---|---:|---:|---:|---:|---:|
| `c1` | 92.5 / 91.5 | 103.5 / 102.7 | **115.6 / 114.2** | 53.0 / 52.7 | **67.9 / 67.6** |
| `c4` | 59.2 / 229.4 | 65.4 / 243.0 | **70.9 / 270.6** | 36.4 / 144.4 | **48.7 / 193.1** |
| `c8` | 43.6 / 320.8 | 43.3 / 319.7 | **49.7 / 370.0** | 27.8 / 220.0 | **37.4 / 295.1** |
| `c16` | 29.4 / 435.6 | 27.0 / 400.2 | **32.7 / 484.0** | 19.7 / 310.4 | **26.6 / 417.6** |
| `c32` | 18.1 / **526.9** | 17.4 / 429.4 | **20.3 / 499.6** | 13.5 / 423.3 | **19.8 / 453.1** |

## 2. Decode speed, prose

Thinking off, 512 output tokens.

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (1x) | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x TP=2)** | `2x v1.3.0` vs `2x v1.2.0` |
|---|---:|---:|---:|---:|---:|
| `c1` | 60.1 / 59.7 | 72.3 / 71.8 | 81.4 / 80.9 | **93.9 / 93.0** | **+15.4% / +15.0%** |
| `c4` | 39.8 / 148.9 | 50.3 / 191.1 | 57.1 / 214.4 | **61.5 / 237.0** | **+7.7% / +10.5%** |
| `c8` | 29.8 / 223.4 | 36.5 / 273.8 | 38.9 / 291.4 | **44.2 / 333.7** | **+13.6% / +14.5%** |
| `c16` | 21.0 / 309.1 | 26.4 / 386.7 | 25.4 / 377.3 | **31.3 / 459.1** | **+23.2% / +21.7%** |
| `c32` | 8.6 / 255.1 | 16.4 / **484.9** | 16.2 / 391.9 | **19.9 / 475.5** | **+22.8% / +21.3%** |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x)** | `v1.3.0-1x-plain` (1x) | **`v1.3.0-2x-plain` (2x)** |
|---|---:|---:|---:|---:|---:|
| `c1` | 73.9 / 73.3 | 79.6 / 79.1 | **89.5 / 88.7** | 53.5 / 53.3 | **68.1 / 67.5** |
| `c4` | 48.0 / 183.9 | 52.9 / 202.1 | **57.0 / 215.9** | 36.4 / 144.4 | **48.6 / 192.7** |
| `c8` | 35.8 / 267.7 | 35.2 / 268.7 | **40.3 / 302.1** | 27.8 / 219.8 | **37.2 / 294.1** |
| `c16` | 25.4 / 376.7 | 22.3 / 333.0 | **27.5 / 408.4** | 20.1 / 316.9 | **26.9 / 423.5** |
| `c32` | 15.9 / **467.3** | 14.3 / 355.5 | **17.3 / 426.5** | 14.1 / 441.8 | **20.4 / 463.7** |

*Note:* `TF_FLASHNEXT_MTP_MAX_LANES=32` keeps speculative drafting enabled up to `c32` on both `2x` and `1x`, lifting `2x` code `c32` `T=0` to `564.7 tok/s` and `1x` code `c32` `T=0` to `545.7 tok/s` (`+37.3%` vs `v1.2.0` `1x` at `MAX_LANES=20`). On `2x`, per-request decode speed leads `1x` at every concurrency (`c1..c32`), while for pure `c32` low-acceptance `T=1.0` prose workloads `--no-drafts` reaches `463.7 tok/s` (`20.4` req tok/s).

## 3. Decode speed, math

Thinking off, generation runs until EOS.

| Cell | `ctrl-p6-mtp` (1x) | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x TP=2)** | `2x v1.3.0` vs `2x v1.2.0` |
|---|---:|---:|---:|---:|---:|
| `math c1 T=0` | 81.6 / 79.8 | 101.7 / 98.8 | 122.5 / 118.5 | **127.4 / 121.5** | **+4.0% / +2.5%** |
| `math c1 T=0.6` | 77.8 / 76.2 | 97.2 / 94.0 | 118.6 / 114.3 | **121.5 / 116.9** | **+2.4% / +2.3%** |
| `math c8 T=0` | 39.4 / 227.4 | 47.5 / 277.3 | 51.6 / 286.1 | **59.1 / 328.2** | **+14.5% / +14.7%** |
| `math c8 T=0.6` | 39.2 / 214.4 | 47.7 / 269.9 | 48.4 / 274.2 | **52.8 / 295.6** | **+9.1% / +7.8%** |

## 4. Cold prefill speed

Prompt cache off (`--prompt-cache-gib 0`), one request at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.svg">
  <img alt="Cold prefill speed by prompt size. v1.3.0 2x Spark TP=2: 4,621, 4,720, 4,640, 4,485 tok/s at 2K, 8K, 32K, 131K tokens. v1.2.0 2x Spark TP=2: 4,622, 4,598, 4,581, 4,378. Previous build: 4,206, 4,021, 3,899, 3,481." src="img/prefill-light.svg">
</picture>

| Cold prompt size | `ctrl-p6-mtp` (1x) | `v1.3.0-1x-mtp` (1x) | `v1.2.0-2x-mtp` (2x) | **`v1.3.0-2x-mtp` (2x)** | **`v1.3.0-2x-plain` (2x)** | `2x v1.3.0` vs `2x v1.2.0` |
|---|---:|---:|---:|---:|---:|---:|
| ~2K | 4,206.4 (0.49 s) | 4,394.3 (0.46 s) | 4,621.6 (0.44 s) | **4,621.2 (0.44 s)** | **4,682.7 (0.44 s)** | 0.0% |
| ~8K | 4,021.2 (2.04 s) | 4,382.8 (1.87 s) | 4,597.9 (1.78 s) | **4,719.6 (1.74 s)** | **4,792.6 (1.71 s)** | **+2.6%** |
| ~32K | 3,898.7 (8.40 s) | 4,286.6 (7.64 s) | 4,580.5 (7.16 s) | **4,639.6 (7.06 s)** | **4,755.9 (6.89 s)** | **+1.3%** |
| ~131K | 3,481.2 (37.64 s) | 4,050.0 (32.34 s) | 4,378.3 (29.95 s) | **4,484.8 (29.22 s)** | **4,543.0 (28.84 s)** | **+2.4%** |

With `TF_ROCE=1` + fused BF16 Hyper-Connection writeback (`fn_hc_writeback_bf16`), all 80 collectives per pass stay in BF16 and execute directly over both active ConnectX-7 HCAs (`rocep1s0f1` + `roceP2p1s0f1`, 2 stripes/peer, shards up to `1024 KiB`), removing 80 `fn_bf16_to_f32` unpack kernels and pushing `131K` cold prefill under `29 s` plain (`28.84 s`) and `29.22 s` with MTP.

## 5. Quality gate (`v1.3.0`, `2x TP=2`)

Run on one unbroken `v1.3.0` `2x TP=2` cluster (`gate-carbon-v4-tp2` across `dgx-01` + `dgx-02`, `boot_s = 69 s`) with the shipped `2x` recipe configuration (`--context 262144 --prompt-cache-gib 16 --parallel 32`, `TF_ROCE=1`, `TF_FLASHNEXT_WINDOW_GRAPH=0`).

| Check | Pass bar | `v1.3.0` (`2x TP=2`) Measured | Verdict |
|---|---|---|---|
| `tool-eval-bench --hardmode` (88 scenarios, `T=1.0` card, thinking on) | >= 88 / 100 | **91 / 100** (`161/176` pts, responsiveness `78/100`, median turn `1.3 s`, deployability `87/100`) | **PASS** |
| `TC-45` (`tool_choice="required"`, 5 trials) | 5 / 5 | **5 / 5** (`2.0 +/- 0.0`, `Pass@5 = 100.0%`, `Pass^5 = 100.0%`, **`39 ms`** TTFT) | **PASS** |
| `straggler` (`c5, c6, c7, c8, c12, c16` x 3 rounds = 18 cells) | `max/median <= 1.05` | **worst 1.02** (`0` preemptions, `0.00 s` queue) | **PASS** |
| `Retrieval Rule 2`, `T=0` (8K, 32K, 64K, 128K + seeds 11, 13 @ 128K) | 120 / 120 exact | **120 / 120** (`100.0%` exact up to `234,979` actual tokens, `0.00` typo rate) | **PASS** |
| `Retrieval Rule 2`, `T=1.0` (`top_p=0.95, top_k=20`, 2 full passes) | >= 232 / 240 (`misses <= 8`) | **239 / 240** (`t1a 119/120`, `t1b 120/120`, `misses = 1 <= 8`, `0.00` typo rate) | **PASS** |
| Memory floor (`MemAvailable` over 362 samples, both Sparks) | >= 5,120 MB | **`71,840 MB` (`dgx-01`) / `78,227 MB` (`dgx-02`)** (`16,384 MiB` cache verified) | **PASS** |
| Server stability (HTTP 5xx / `U+FFFD` / CUDA / nonfinite) | 0 / 0 | **0 HTTP 5xx, 0 `U+FFFD`, 0 CUDA errors, 0 `ProposalNonfinite`** | **PASS** |

### Retrieval Rule 2 by depth (`v1.3.0` `2x TP=2`)

| Depth label | Actual prompt tokens | `T=0` Exact | `T=1.0` Pass A | `T=1.0` Pass B | Typo rate |
|---|---:|---:|---:|---:|---:|
| 8,000 (seed 7) | 14,976 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 32,000 (seed 7) | 59,082 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 64,000 (seed 7) | 117,371 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 7) | 234,979 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 11) | 233,848 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 13) | 234,555–234,668 | 20 / 20 | 19 / 20 | 20 / 20 | 0.00 |
| **Total** | | **120 / 120** | **119 / 120** | **120 / 120** | **0.00** |

## 6. Boot time and memory

| Arm | Boot to `/health` 200 | Lowest `MemAvailable` |
|---|---:|---:|
| `ctrl-p6-mtp` (`1x`, `--prompt-cache-gib 0`) | 37 s | 71,720 MB |
| `gate-carbon-v1` (`1x`, `--prompt-cache-gib 16`, 235K ctx) | 102 s | 55,250 MB |
| `gate-carbon-v2` (`1x`, `--prompt-cache-gib 16`, 235K ctx) | 31 s | 56,449 MB |
| `gate-carbon-v3-tp2` (`2x TP=2`, `--prompt-cache-gib 16`, 235K ctx) | 69 s | 71,329 MB (`dgx-01`) / 78,051 MB (`dgx-02`) |
| **`gate-carbon-v4-tp2` (`2x TP=2`, `--prompt-cache-gib 16`, 235K ctx)** | **69 s** | **71,840 MB (`dgx-01`) / 78,227 MB (`dgx-02`)** |
