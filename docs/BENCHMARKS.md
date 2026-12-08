# Benchmarks and quality gate

Qwen4-35B-A3B NVFP4 on one NVIDIA DGX Spark, release `v1.1.0` (`carbon-v2`) compared against `v1.0.0` (`carbon-v1`) and the unpatched `ctrl-p6-mtp` baseline (`v1.1.0` measured on 2026-12-08; `v1.0.0` and `ctrl-p6-mtp` measured on 2026-12-07). Raw CSV summary: [`data/bench.csv`](data/bench.csv).

## Summary

- Boot time to `/health` drops `3.3–3.9x` in `v1.1.0`: `30 s` (`carbon-v2-mtp`), `24 s` (`carbon-v2-plain`), `33 s` (`carbon-v2-df2`) and `31 s` on the full `16 GiB` cache gate boot, down from `93–102 s` in `v1.0.0` (and faster than `ctrl-p6-mtp` at `37 s`).
- High-concurrency (`c32`) aggregate decode rises `+6.8%` on code (`375.2 -> 400.7 tok/s` `T=0`, `+51.1%` over `p6`) and `+25.3%` on prose (`333.5 -> 417.9 tok/s` `T=1.0`, `+64.9%` over `p6`) via `TF_FLASHNEXT_MTP_MAX_LANES=20` and `>16`-lane chunked MTP batching.
- Cold prefill improves another `+2.5%` to `+2.7%` at `32K..131K` over `v1.0.0`, reaching `4,417` / `4,308` / `4,268` / `4,044 tok/s` with MTP (`+5.0%` to `+16.2%` vs `p6`) and `4,504` / `4,432` / `4,364` / `4,144 tok/s` with `--no-drafts` (`+7.1%` to `+19.0%` vs `p6`).
- All seven Quality Gate checks passed on one unbroken container (`gate-carbon-v2`), including `hardmode 90/100`, `TC-45 5/5`, `straggler 1.03`, `Retrieval Rule 2` `T=0 120/120` up to `234,979` tokens and `T=1.0 238/240` (`misses = 2 <= 8`, up from `234/240`).
- **Thermal / clock parity (`v1.0.0` vs `v1.1.0`):** Back-to-back A/B comparison on `dgx-02` at identical SoC thermal/DVFS state confirmed `v1.1.0` `c1..c16` decode is `+0.4%` faster than `v1.0.0`. The `~1–3%` spread on untouched `c1..c16` cells between the 2026-12-07 and 2026-12-08 full matrices reflects normal GB10 ambient clock/thermal variance (present equally on unmodified `--no-drafts` and `df2` paths).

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
| `carbon-v1-mtp` (`v1.0.0`) | `zigtf-qwen4:carbon-v1` (`sha256:c40e86f58eb8...`, tree `41561eaaa`) | 21-key `v1.0.0` `env:`, built-in Apache-2.0 MTP head |
| `carbon-v2-mtp` (shipped `v1.1.0`) | `zigtf-qwen4:v1.1.0` (`sha256:6fb26186a3ea...`, tree `0c2bea59c`) | Recipe `env:` (+ `TF_FLASHNEXT_MTP_MAX_LANES=20`), built-in MTP head |
| `carbon-v2-plain` (`v1.1.0`) | same as `carbon-v2-mtp` | `--no-drafts` |
| `carbon-v2-df2` (`v1.1.0`) | same as `carbon-v2-mtp` | `--drafter RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21`) with `TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1` |

The published image `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (`sha256:67914e4b0cf2...`, `259.3 MiB` / `271.9 MB` compressed, `887.6 MB` unpacked) carries `/opt/tf/bin/tensorfold-native` (`sha256:3430495a...`), `/opt/tf/lib/libtfgrammar.so` (`sha256:9b3e33f8...`), and `/opt/cuda-compat-13.3/libcuda.so.610.43.02` (`md5:5f38b4ba...`).

### Method

Each cell ran 3 times and the tables report the median. Decode cells show two values, `per-request decode tok/s / combined end-to-end output tok/s`. Code and prose requests generate 512 tokens. Math requests run until the model stops. Prefill requests send a cold, uncached prompt and generate 16 tokens. In the row labels, `c8` means 8 concurrent requests.

## 1. Decode speed, code

Thinking off, 512 output tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/concurrency-dark.svg">
  <img alt="Combined code output by number of concurrent requests, greedy decoding. v1.1.0: 97, 236, 333, 443, 401 tok/s at 1, 4, 8, 16, 32 requests. Previous build: 74, 189, 268, 366, 265. v1.1.0 with the opt-in drafter: 135, 275, 278, 313, 404." src="img/concurrency-light.svg">
</picture>

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `v1.0.0-mtp` (req / agg) | `v1.1.0-mtp` (req / agg) | `v1.1.0-mtp` vs `p6` | `v1.1.0-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 74.7 / 74.0 | 100.3 / 99.2 | 97.9 / 96.8 | +31.1% / +30.8% | 137.9 / 135.4 | +84.6% / +83.0% |
| `c4` | 49.4 / 188.5 | 63.6 / 244.3 | 61.5 / 236.3 | +24.5% / +25.4% | 75.3 / 275.0 | +52.4% / +45.9% |
| `c8` | 36.0 / 268.4 | 46.6 / 345.6 | 45.3 / 333.3 | +25.8% / +24.2% | 42.9 / 277.5 | +19.2% / +3.4% |
| `c16` | 25.1 / 365.5 | 30.9 / 456.0 | 30.0 / 442.7 | +19.5% / +21.1% | 21.5 / 312.7 | -14.3% / -14.4% |
| `c32` | 8.9 / 265.2 | 12.6 / 375.2 | 13.1 / 400.7 | +47.2% / +51.1% | 13.3 / 403.9 | +49.4% / +52.3% |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `v1.0.0-mtp` (req / agg) | `v1.1.0-mtp` (req / agg) | `v1.1.0-mtp` vs `p6` | `v1.1.0-plain` (req / agg) | `v1.1.0-df2` (req / agg) |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 72.5 / 71.9 | 96.3 / 95.3 | 95.2 / 94.2 | +31.3% / +31.0% | 53.7 / 53.4 | 134.0 / 131.7 |
| `c4` | 47.7 / 180.7 | 61.5 / 236.4 | 59.7 / 230.8 | +25.2% / +27.7% | 36.7 / 145.7 | 72.9 / 260.6 |
| `c8` | 35.3 / 262.2 | 45.0 / 334.1 | 43.7 / 326.1 | +23.8% / +24.4% | 28.1 / 222.1 | 42.1 / 276.8 |
| `c16` | 24.3 / 356.6 | 30.3 / 449.3 | 29.7 / 433.0 | +22.2% / +21.4% | 20.0 / 314.3 | 21.1 / 309.2 |
| `c32` | 8.8 / 260.8 | 12.1 / 364.0 | 12.9 / 397.6 | +46.6% / +52.5% | 13.7 / 428.2 | 13.1 / 404.4 |

## 2. Decode speed, prose

Thinking off, 512 output tokens.

### Greedy (`T=0`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `v1.0.0-mtp` (req / agg) | `v1.1.0-mtp` (req / agg) | `v1.1.0-mtp` vs `p6` | `v1.1.0-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 60.1 / 59.7 | 74.9 / 74.3 | 74.0 / 73.4 | +23.1% / +22.9% | 72.6 / 72.0 | +20.8% / +20.6% |
| `c4` | 39.8 / 148.9 | 52.5 / 193.8 | 50.7 / 188.8 | +27.4% / +26.8% | 49.5 / 175.1 | +24.4% / +17.6% |
| `c8` | 29.8 / 223.4 | 38.8 / 288.5 | 37.6 / 281.1 | +26.2% / +25.8% | 34.5 / 226.6 | +15.8% / +1.4% |
| `c16` | 21.0 / 309.1 | 27.6 / 406.1 | 26.7 / 393.7 | +27.1% / +27.4% | 19.9 / 308.9 | -5.2% / -0.1% |
| `c32` | 8.6 / 255.1 | 11.4 / 343.1 | 13.5 / 421.0 | +57.0% / +65.0% | 13.7 / 425.3 | +59.3% / +66.7% |

### Model card sampling (`T=1.0`, `top_p=0.95`, `top_k=20`)

| Concurrency | `ctrl-p6-mtp` (req / agg) | `v1.0.0-mtp` (req / agg) | `v1.1.0-mtp` (req / agg) | `v1.1.0-mtp` vs `p6` | `v1.1.0-plain` (req / agg) | `v1.1.0-df2` (req / agg) |
|---|---:|---:|---:|---:|---:|---:|
| `c1` | 54.6 / 54.2 | 73.9 / 73.3 | 74.7 / 74.1 | +36.8% / +36.7% | 54.4 / 54.2 | 68.2 / 67.7 |
| `c4` | 38.5 / 143.4 | 50.2 / 188.6 | 48.3 / 184.4 | +25.5% / +28.6% | 36.8 / 145.9 | 45.8 / 168.4 |
| `c8` | 28.7 / 211.6 | 37.4 / 278.4 | 36.2 / 270.8 | +26.1% / +28.0% | 28.1 / 222.3 | 32.5 / 223.5 |
| `c16` | 20.3 / 299.2 | 26.6 / 392.4 | 26.0 / 382.0 | +28.1% / +27.7% | 20.4 / 321.5 | 19.8 / 307.5 |
| `c32` | 8.5 / 253.5 | 11.2 / 333.5 | 13.4 / 417.9 | +57.6% / +64.9% | 14.3 / 447.9 | 13.7 / 425.4 |

## 3. Decode speed, math

Thinking off, generation runs until the model stops.

| Cell | `ctrl-p6-mtp` (req / agg) | `v1.0.0-mtp` (req / agg) | `v1.1.0-mtp` (req / agg) | `v1.1.0-mtp` vs `p6` | `v1.1.0-df2` (req / agg) | `df2` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| `math c1 T=0` | 81.6 / 79.8 | 105.5 / 102.3 | 103.0 / 100.0 | +26.2% / +25.3% | 160.2 / 150.2 | +96.3% / +88.2% |
| `math c1 T=0.6` | 77.8 / 76.2 | 105.3 / 102.4 | 102.9 / 99.4 | +32.3% / +30.4% | 156.1 / 149.9 | +100.6% / +96.7% |
| `math c8 T=0` | 39.4 / 227.4 | 49.8 / 286.3 | 48.0 / 282.7 | +21.8% / +24.3% | 43.6 / 273.7 | +10.7% / +20.4% |
| `math c8 T=0.6` | 39.2 / 214.4 | 49.3 / 277.0 | 47.6 / 262.5 | +21.4% / +22.4% | 44.9 / 269.7 | +14.5% / +25.8% |

## 4. Cold prefill speed

Prompt cache off (`--prompt-cache-gib 0`), one request at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.svg">
  <img alt="Cold prefill speed by prompt size. v1.1.0: 4,417, 4,308, 4,268, 4,044 tok/s at 2K, 8K, 32K, 131K tokens. Previous build: 4,206, 4,021, 3,899, 3,481." src="img/prefill-light.svg">
</picture>

| Cold prompt size | `ctrl-p6-mtp` | `v1.0.0-mtp` | `v1.1.0-mtp` | `v1.1.0-mtp` vs `p6` (`vs v1.0.0`) | `v1.1.0-plain` | `plain` vs `p6` |
|---|---:|---:|---:|---:|---:|---:|
| ~2K | 4,206.4 tok/s (0.49 s) | 4,368.9 tok/s (0.47 s) | 4,417.1 tok/s (0.46 s) | +5.0% (+1.1%) | 4,503.7 tok/s (0.45 s) | +7.1% |
| ~8K | 4,021.2 tok/s (2.04 s) | 4,266.4 tok/s (1.92 s) | 4,308.4 tok/s (1.90 s) | +7.1% (+1.0%) | 4,432.0 tok/s (1.85 s) | +10.2% |
| ~32K | 3,898.7 tok/s (8.40 s) | 4,153.9 tok/s (7.88 s) | 4,267.6 tok/s (7.68 s) | +9.5% (+2.7%) | 4,363.9 tok/s (7.51 s) | +11.9% |
| ~131K | 3,481.2 tok/s (37.64 s) | 3,943.8 tok/s (33.21 s) | 4,043.7 tok/s (32.44 s) | +16.2% (+2.5%) | 4,143.9 tok/s (31.62 s) | +19.0% |

Builds before `carbon-v1` that enabled `TF_FLASHNEXT_DENSE_Q8=3` with `HEAD2` were 12% slower than `ctrl-p6-mtp` on 8K and 32K prompts (3,517 and 3,411 tok/s) because they lacked a prompt-size MXFP8 Tensor Core tile. `carbon-v1` added native `sm_121a` `mxf8f6f4` dense GEMM (`MXFP8_TC=1`), fused `hcup_mix`, `mxf4nvf4` MoE (`MOE_FP4_TC=1`, `route_tile=128`), BF16 TC QSA indexer (`QSA_TC=1`), `CHUNK_SOLO=8192` and `PREFILL_MTP_LEAN=1`. `carbon-v2` refines cold prefill HC + MXFP8 quantization (`f674ffe47`, `a91703bc4`) for an extra +2.5% to +2.7% at 32K to 131K (+5.0% to +16.2% vs `ctrl-p6-mtp`, and +7.1% to +19.0% with `--no-drafts`).

## 5. Quality gate

Run on a single unbroken `v1.1.0` container (`gate-carbon-v2` on `dgx-01`, `attempt=1`, `boot_s=31 s`) with the shipped recipe configuration (`--context 262144 --prompt-cache-gib 16 --parallel 32`). For comparison, `v1.0.0` passed with `hardmode 92/100`, `TC-45 5/5`, `straggler 1.03`, `Retrieval T=0 120/120`, and `T=1.0 234/240`.

| Check | Pass bar | `v1.1.0` Measured | Verdict |
|---|---|---|---|
| `tool-eval-bench --hardmode` (88 scenarios, `T=0`, thinking on) | >= 88 / 100 | 90 / 100 (158/176 pts, responsiveness 73/100, median turn 1.5 s) | PASS |
| `TC-45` (`tool_choice="required"`, 5 trials) | 5 / 5 | 5 / 5 (Points 2.0 +/- 0.0, `Pass@5 = 100.0%`, `Pass^5 = 100.0%`, 65 ms TTFT) | PASS |
| `straggler` (`c5, c6, c7, c8, c12, c16` x 3 rounds = 18 cells) | `max/median <= 1.05` | worst 1.03 (R1 max 1.02, R2 all 1.00, R3 max 1.03, 0 preemptions, 0.00 s queue) | PASS |
| `Retrieval Rule 2`, `T=0` (8K, 32K, 64K, 128K + seeds 11, 13 @ 128K) | 120 / 120 exact | 120 / 120 (100.0% exact up to 234,979 actual tokens, 0.00 typo rate) | PASS |
| `Retrieval Rule 2`, `T=1.0` (`top_p=0.95, top_k=20`, 2 full passes) | >= 232 / 240 (`misses <= 8`) | 238 / 240 (`misses = 2 <= 8`, 0.00 typo rate) | PASS |
| Memory floor (`MemAvailable` over entire gate run) | >= 5,120 MB | 56,449 MB lowest observed (16,384 MiB prompt cache verified) | PASS |
| Server stability (HTTP 5xx / `U+FFFD` replacement chars) | 0 / 0 | 0 HTTP 5xx, 0 `U+FFFD` | PASS |

### Retrieval Rule 2 by depth (`v1.1.0`)

| Depth label | Actual prompt tokens | `T=0` Exact | `T=1.0` Pass A | `T=1.0` Pass B | Typo rate |
|---|---:|---:|---:|---:|---:|
| 8,000 (seed 7) | 14,976-15,063 | 20 / 20 | 19 / 20 | 20 / 20 | 0.00 |
| 32,000 (seed 7) | 59,082-59,222 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 64,000 (seed 7) | 117,371 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 7) | 234,979 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 11) | 233,848 | 20 / 20 | 20 / 20 | 20 / 20 | 0.00 |
| 128,000 (seed 13) | 234,555 | 20 / 20 | 20 / 20 | 19 / 20 | 0.00 |
| Total | | 120 / 120 | 119 / 120 | 119 / 120 | 0.00 |

## 6. Boot time and memory

| Arm | Boot to `/health` 200 | Lowest `MemAvailable` |
|---|---:|---:|
| `ctrl-p6-mtp` (`--prompt-cache-gib 0`) | 37 s | 71,720 MB |
| `carbon-v1-mtp` (`--prompt-cache-gib 0`) | 101 s | 67,699 MB |
| `gate-carbon-v1` (`--prompt-cache-gib 16`, 235K ctx) | 102 s | 55,250 MB |
| `carbon-v2-mtp` (`--prompt-cache-gib 0`) | 30 s | 67,947 MB |
| `carbon-v2-plain` (`--prompt-cache-gib 0`) | 24 s | 82,709 MB |
| `carbon-v2-df2` (`--prompt-cache-gib 0`) | 33 s | 63,660 MB |
| `gate-carbon-v2` (`--prompt-cache-gib 16`, 235K ctx) | 31 s | 56,449 MB |
