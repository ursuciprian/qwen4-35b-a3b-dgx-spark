# Benchmarks and quality gate

Qwen4-35B-A3B NVFP4 on **2x NVIDIA DGX Spark (`TP=2` over 200 GbE ConnectX-7 RoCEv2)** and **1x NVIDIA DGX Spark (`TP=1`)**: release `v1.2.0` (`carbon-v3`, measured 2026-12-09) compared against `v1.1.0` (`carbon-v2`, 2026-12-08), `v1.0.0` (`carbon-v1`, 2026-12-07), and the unpatched `ctrl-p6-mtp` baseline (`2026-12-07`). Raw CSV summary: [`data/bench.csv`](data/bench.csv).

## Summary

- **Single-stream & high-batch decode (`2x TP=2` `v1.2.0` vs `1x v1.1.0`):**
  - Code `c1` `T=0`: **`112.9` req / `111.8` agg tok/s** (`+15.3%` / `+15.5%` vs `1x v1.1.0`, `+51.1%` vs `p6`; `0.05 s` TTFT).
  - Math `c1` `T=0` / `T=0.6`: **`122.5` / `118.6` req tok/s** (`+18.9%` / `+15.3%` vs `1x v1.1.0`).
  - Code `c32` `T=0`: **`479.0` agg tok/s** (`19.3` req tok/s; `+19.5%` agg vs `1x v1.1.0`, `+80.6%` vs `p6`).
  - Plain (`--no-drafts`) code & prose `c4 / c8 / c16`: **`183 / 282 / 393–397` agg tok/s** (`+25%` to `+28%` vs `1x` plain).
- **Cold prefill (`2K / 8K / 32K / 131K`):**
  - `2x TP=2` MTP: **`4,622 / 4,598 / 4,581 / 4,378` tok/s** (`131K` in **`29.95 s`**, `+4.6%` to `+8.3%` vs `1x v1.1.0`, `+9.9%` to `+25.8%` vs `p6`).
  - `2x TP=2` `--no-drafts`: **`4,732 / 4,732 / 4,663 / 4,441` tok/s** (`131K` in **`29.49 s`**, `+5.1%` to `+7.2%` vs `1x v1.1.0`).
  - `1x` `v1.2.0` (`K1` `128x64` GDN-in + `K2b` fused prefill MXFP8 quant): **`4,384` / `4,288` / `4,055` tok/s** (`+1.8%` at `8K` vs `1x v1.1.0`).
- **Full unbroken `2x TP=2` Quality Gate (`gate-carbon-v3-tp2`, `boot_s=69 s`, `--prompt-cache-gib 16 --parallel 32`):**
  - `hardmode` **`91/100`** (`160/176` pts, responsiveness `77/100`, median turn `1.4 s`), `TC-45` **`5/5`** (`43 ms` TTFT), `straggler` worst **`1.02`** (`0` preemptions), `Retrieval Rule 2` **`T=0 120/120` exact** up to `234,979` tokens & **`T=1.0 238/240`**, lowest `MemAvailable` **`71,329 MB` (`dgx-01`) / `78,051 MB` (`dgx-02`)**, `0` HTTP 5xx, `0` `U+FFFD`.

## Setup

| Item | Value |
|---|---|
| Hardware (`2x`) | Two idle NVIDIA DGX Sparks (`dgx-01`, `dgx-02`): 2x GB10, `sm_121a`, 96 SMs total, 256 GB unified LPDDR5x, dual-rail 200 GbE ConnectX-7 RoCEv2 (`rocep1s0f1`, `roceP2p1s0f1`, MTU `9000`, `NET/IB`) |
| Hardware (`1x`) | One idle NVIDIA DGX Spark (`dgx-02`): GB10, `sm_121a`, 48 SMs, 128 GB unified LPDDR5x |
| Host software | Ubuntu kernel `6.17.0-1032-nvidia`, host driver `580.173.02`, `cuda-compat-13.3` (`libcuda.so.610.43.02`), NCCL `2.30.7`, `rdma-core` |
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0) |
| Server flags, bench arms | `--context 262144 --prompt-cache-gib 0 --parallel 32` (`--prompt-cache-gib 16` for Quality Gate) |

### Method

Each cell ran 3 times and the tables report the median. Decode cells show `per-request decode tok/s / combined end-to-end output tok/s`. Code and prose requests generate 512 tokens; math requests run until EOS. Cold prefill requests send an uncached prompt and generate 16 tokens.

## 1. Decode speed, code

Thinking off, 512 output tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.2.0 2x Spark TP=2: 112, 268, 357, 446, 479 tok/s at 1, 4, 8, 16, 32 requests. v1.1.0 1x Spark: 97, 236, 333, 443, 401. Previous build: 74, 189, 268, 366, 265." src="img/concurrency-light.svg">
</picture>

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (1x) | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x TP=2)** | `2x v1.2.0` vs `1x v1.1.0` |
|---|---:|---:|---:|---:|---:|
| `c1` | 74.7 / 74.0 | 97.9 / 96.8 | 97.2 / 96.2 | **112.9 / 111.8** | **+15.3% / +15.5%** |
| `c4` | 49.4 / 188.5 | 61.5 / 236.3 | 61.5 / 234.4 | **69.6 / 267.8** | **+13.2% / +13.3%** |
| `c8` | 36.0 / 268.4 | 45.3 / 333.3 | 46.9 / 309.6 | **48.8 / 356.5** | **+7.7% / +7.0%** |
| `c16` | 25.1 / 365.5 | 30.0 / 442.7 | 30.1 / 436.1 | **30.1 / 446.0** | **+0.3% / +0.7%** |
| `c32` | 8.9 / 265.2 | 13.1 / 400.7 | 13.0 / 397.5 | **19.3 / 479.0** | **+47.3% / +19.5%** |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x)** | `v1.2.0-1x-plain` (1x) | **`v1.2.0-2x-plain` (2x)** |
|---|---:|---:|---:|---:|---:|
| `c1` | 95.2 / 94.2 | 92.0 / 91.0 | **103.5 / 102.7** | 52.9 / 52.7 | **55.9 / 55.7** |
| `c4` | 59.7 / 230.8 | 58.3 / 226.8 | **65.4 / 243.0** | 36.4 / 144.5 | **46.1 / 182.9** |
| `c8` | 43.7 / 326.1 | 37.5 / 278.7 | **43.3 / 319.7** | 27.9 / 220.5 | **35.7 / 282.1** |
| `c16` | 29.7 / 433.0 | 28.8 / 425.7 | **27.0 / 400.2** | 19.8 / 311.5 | **25.0 / 392.7** |
| `c32` | 12.9 / 397.6 | 12.8 / 392.4 | **17.4 / 429.4** | 13.9 / 435.5 | **18.5 / 419.4** |

## 2. Decode speed, prose

Thinking off, 512 output tokens.

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (1x) | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x TP=2)** | `2x v1.2.0` vs `1x v1.1.0` |
|---|---:|---:|---:|---:|---:|
| `c1` | 60.1 / 59.7 | 74.0 / 73.4 | 72.8 / 72.2 | **81.4 / 80.9** | **+10.0% / +10.2%** |
| `c4` | 39.8 / 148.9 | 50.7 / 188.8 | 50.1 / 186.2 | **57.1 / 214.4** | **+12.6% / +13.6%** |
| `c8` | 29.8 / 223.4 | 37.6 / 281.1 | 41.4 / 273.2 | **38.9 / 291.4** | **+3.5% / +3.7%** |
| `c16` | 21.0 / 309.1 | 26.7 / 393.7 | 25.1 / 364.6 | **25.4 / 377.3** | -4.9% / -4.2% |
| `c32` | 8.6 / 255.1 | 13.5 / 421.0 | 13.4 / 417.2 | **16.2 / 391.9** | +20.0% / -6.9% |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x)** | `v1.2.0-1x-plain` (1x) | **`v1.2.0-2x-plain` (2x)** |
|---|---:|---:|---:|---:|---:|
| `c1` | 74.7 / 74.1 | 73.6 / 73.0 | **79.6 / 79.1** | 53.6 / 53.3 | **57.2 / 57.0** |
| `c4` | 48.3 / 184.4 | 48.5 / 182.3 | **52.9 / 202.1** | 36.6 / 145.0 | **46.3 / 183.5** |
| `c8` | 36.2 / 270.8 | 32.3 / 242.4 | **35.2 / 268.7** | 27.9 / 220.6 | **35.6 / 281.7** |
| `c16` | 26.0 / 382.0 | 23.2 / 350.2 | **22.3 / 333.0** | 20.2 / 318.2 | **25.2 / 397.1** |
| `c32` | 13.4 / 417.9 | 13.3 / 413.5 | **14.3 / 355.5** | 13.9 / 436.0 | **18.9 / 421.3** |

*Note:* On `2x TP=2`, `TF_FLASHNEXT_MTP_MAX_LANES=32` keeps speculative drafting enabled up to `c32`, lifting code `c32` `T=0` to `479.0 tok/s` (`+19.5%`) and code `c32` `T=1.0` to `429.4 tok/s`; for pure high-batch (`c16..c32`) low-acceptance prose workloads, `--no-drafts` reaches `397.1` (`c16`) and `421.3 tok/s` (`c32`).

## 3. Decode speed, math

Thinking off, generation runs until EOS.

| Cell | `ctrl-p6-mtp` (1x) | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x TP=2)** | `2x v1.2.0` vs `1x v1.1.0` |
|---|---:|---:|---:|---:|---:|
| `math c1 T=0` | 81.6 / 79.8 | 103.0 / 100.0 | 102.1 / 99.2 | **122.5 / 118.5** | **+18.9% / +18.5%** |
| `math c1 T=0.6` | 77.8 / 76.2 | 102.9 / 99.4 | 102.1 / 99.2 | **118.6 / 114.3** | **+15.3% / +15.0%** |
| `math c8 T=0` | 39.4 / 227.4 | 48.0 / 282.7 | 47.4 / 256.6 | **51.6 / 286.1** | **+7.5% / +1.2%** |
| `math c8 T=0.6` | 39.2 / 214.4 | 47.6 / 262.5 | 45.3 / 268.0 | **48.4 / 274.2** | **+1.7% / +4.5%** |

## 4. Cold prefill speed

Prompt cache off (`--prompt-cache-gib 0`), one request at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.svg">
  <img alt="Cold prefill speed by prompt size. v1.2.0 2x Spark TP=2: 4,622, 4,598, 4,581, 4,378 tok/s at 2K, 8K, 32K, 131K tokens. v1.1.0 1x Spark: 4,417, 4,308, 4,268, 4,044. Previous build: 4,206, 4,021, 3,899, 3,481." src="img/prefill-light.svg">
</picture>

| Cold prompt size | `ctrl-p6-mtp` (1x) | `v1.1.0-mtp` (1x) | `v1.2.0-1x-mtp` (1x) | **`v1.2.0-2x-mtp` (2x)** | **`v1.2.0-2x-plain` (2x)** | `2x MTP` vs `1x v1.1.0` |
|---|---:|---:|---:|---:|---:|---:|
| ~2K | 4,206.4 (0.49 s) | 4,417.1 (0.46 s) | 4,367.3 (0.47 s) | **4,621.6 (0.44 s)** | **4,731.7 (0.43 s)** | **+4.6%** |
| ~8K | 4,021.2 (2.04 s) | 4,308.4 (1.90 s) | 4,383.6 (1.87 s) | **4,597.9 (1.78 s)** | **4,731.7 (1.73 s)** | **+6.7%** |
| ~32K | 3,898.7 (8.40 s) | 4,267.6 (7.68 s) | 4,288.0 (7.64 s) | **4,580.5 (7.16 s)** | **4,663.3 (7.02 s)** | **+7.3%** |
| ~131K | 3,481.2 (37.64 s) | 4,043.7 (32.44 s) | 4,054.5 (32.32 s) | **4,378.3 (29.95 s)** | **4,441.0 (29.49 s)** | **+8.3%** |

Hardware IB counters (`rocep1s0f1` + `roceP2p1s0f1`) measured `9.48 GB` TX/RX on a 28.4K-token prefill with `TF_FLASHNEXT_TP_BF16=1` (an exact `2.0x` reduction from `18.96 GB` with FP32 AllReduces), transferring across dual-rail 200 GbE RoCEv2 at ~`30 GB/s` effective (`~0.32 s` total collective time per 32K prompt).

## 5. Quality gate (`v1.2.0`, `2x TP=2`)

Run on one unbroken `v1.2.0` `2x TP=2` cluster (`gate-carbon-v3-tp2` across `dgx-01` + `dgx-02`, `boot_s = 69 s`) with the shipped `2x` recipe configuration (`--context 262144 --prompt-cache-gib 16 --parallel 32`).

| Check | Pass bar | `v1.2.0` (`2x TP=2`) Measured | Verdict |
|---|---|---|---|
| `tool-eval-bench --hardmode` (88 scenarios, `T=1.0` card, thinking on) | >= 88 / 100 | **91 / 100** (`160/176` pts, responsiveness `77/100`, median turn `1.4 s`) | **PASS** |
| `TC-45` (`tool_choice="required"`, 5 trials) | 5 / 5 | **5 / 5** (`2.0 +/- 0.0`, `Pass@5 = 100.0%`, `Pass^5 = 100.0%`, **`43 ms`** TTFT) | **PASS** |
| `straggler` (`c5, c6, c7, c8, c12, c16` x 3 rounds = 18 cells) | `max/median <= 1.05` | **worst 1.02** (R1 max `1.01`, R2 max `1.01`, R3 max `1.02`, `0` preemptions, `0.00 s` queue) | **PASS** |
| `Retrieval Rule 2`, `T=0` (8K, 32K, 64K, 128K + seeds 11, 13 @ 128K) | 120 / 120 exact | **120 / 120** (`100.0%` exact up to `234,979` actual tokens, `0.00` typo rate) | **PASS** |
| `Retrieval Rule 2`, `T=1.0` (`top_p=0.95, top_k=20`, 2 full passes) | >= 232 / 240 (`misses <= 8`) | **238 / 240** (`t1a 120/120`, `t1b 118/120`, `misses = 2 <= 8`, `0.00` typo rate) | **PASS** |
| Memory floor (`MemAvailable` over 774 samples, both Sparks) | >= 5,120 MB | **`71,329 MB` (`dgx-01`) / `78,051 MB` (`dgx-02`)** (`16,384 MiB` cache verified) | **PASS** |
| Server stability (HTTP 5xx / `U+FFFD` replacement chars) | 0 / 0 | **0 HTTP 5xx, 0 `U+FFFD`** | **PASS** |

### Retrieval Rule 2 by depth (`v1.2.0` `2x TP=2`)

| Depth label | Actual prompt tokens | `T=0` Exact | `T=1.0` Pass A | `T=1.0` Pass B | Typo rate |
|---|---:|---:|---:|---:|---:|
| 8,000 (seed 7) | 14,976 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 32,000 (seed 7) | 59,082 | 20 / 20 | 20 / 20 | 19 / 20 | 0.00 |
| 64,000 (seed 7) | 117,371–127,189 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 7) | 234,979 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 11) | 233,848 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 13) | 234,555 | 20 / 20 | 20 / 20 | 19 / 20 | 0.00 |
| **Total** | | **120 / 120** | **120 / 120** | **118 / 120** | **0.00** |

## 6. Boot time and memory

| Arm | Boot to `/health` 200 | Lowest `MemAvailable` |
|---|---:|---:|
| `ctrl-p6-mtp` (`1x`, `--prompt-cache-gib 0`) | 37 s | 71,720 MB |
| `gate-carbon-v1` (`1x`, `--prompt-cache-gib 16`, 235K ctx) | 102 s | 55,250 MB |
| `gate-carbon-v2` (`1x`, `--prompt-cache-gib 16`, 235K ctx) | 31 s | 56,449 MB |
| **`gate-carbon-v3-tp2` (`2x TP=2`, `--prompt-cache-gib 16`, 235K ctx)** | **69 s** | **71,329 MB (`dgx-01`) / 78,051 MB (`dgx-02`)** |
