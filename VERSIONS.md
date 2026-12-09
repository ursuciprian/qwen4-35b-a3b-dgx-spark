# Versions

Release history and pinned component digests for `qwen4-35b-a3b-dgx-spark`.

| Release | Date | Image Tag | Image ID / Digest | TensorFold Commit | Hardmode | Retrieval Rule 2 (`T=0` / `T=1.0`) | Code `c1` `T=0` | Cold PP `8K` / `131K` |
|---|---|---|---|---|---|---|---:|---:|
| **`v1.3.0`** (`2x TP=2` & `1x`) | 2026-12-09 | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.3.0` | `sha256:f4242dde63ef...` | `c05d9ff3` + `carbon-v4` (`2135bbf43`) | `91 / 100` | `120 / 120` / `239 / 240` | `119.0 tok/s` (`2x`) | `4,720` / `4,485 tok/s` (`2x`) |
| **`v1.2.0`** (`2x TP=2` & `1x`) | 2026-12-09 | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0` | ID `sha256:943319d0e064...` | `c05d9ff3` + `carbon-v3` (`8c6de199f`) | `91 / 100` | `120 / 120` / `238 / 240` | `112.9 tok/s` (`2x`) | `4,598` / `4,378 tok/s` (`2x`) |
| **`v1.1.0`** (`1x`) | 2026-12-08 | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` | `sha256:67914e4b0cf2...` | `c05d9ff3` + `carbon-v2` (`0c2bea59c`) | `90 / 100` | `120 / 120` / `238 / 240` | `97.9 tok/s` | `4,308` / `4,044 tok/s` |
| **`v1.0.0`** (`1x`) | 2026-12-07 | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` | `sha256:fff5a15d6e19...` | `c05d9ff3` + `carbon-v1` (`41561eaaa`) | `92 / 100` | `120 / 120` / `234 / 240` | `100.3 tok/s` | `4,266` / `3,944 tok/s` |

---

## `v1.3.0` (2026-12-09)

Unified `1x` and **`2x DGX Spark` (`TP=2` over dual-rail 200 GbE ConnectX-7 RoCEv2 RDMA)** release (`carbon-v4`, `2135bbf43`). Adds direct dual-rail RoCEv2 RDMA Verbs collectives (`RoCEnante`), fused BF16 Hyper-Connection writeback across all `n >= 1` (halving wire bytes on decode too and removing 80 `fn_bf16_to_f32` unpacks), and batched multi-stream `.keep_many` rollback. Lifts `2x` single-stream decode to `119.0 tok/s` code (`115.6` at `T=1.0`), `127.4 tok/s` math, `93.9 tok/s` prose (`+15.4%` vs `v1.2.0`), and `68.6 tok/s` plain `--no-drafts` (`+24.3%` vs `v1.2.0`); lifts `2x` `c16/c32` code aggregate to `533.7 / 564.7 tok/s` (`+19.7% / +17.9%` vs `v1.2.0`), `1x` `c32` code to `545.7 tok/s` (`+37.3%` via `TF_FLASHNEXT_MTP_MAX_LANES=32`), and `2x` `131K` cold prefill to `4,485 tok/s` (`4,543` plain, `28.84 s`).

### Pinned Components

| Component | Source / Pin | Checksum |
|---|---|---|
| Model checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` | Apache-2.0 |
| Container image | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.3.0` (also tagged `carbon-v4-2135bbf43`) | Manifest `sha256:f4242dde63ef04ba5bc21761be137c94510884bb6456c5ebb2f0aa0d854af4e6`, ID `sha256:4b500afe3edf19144bf416b29e4dc2567a2582d6cb11cf7086a42716a6506848` (`1.14 GB` / `1,144,644,329` bytes unpacked) |
| Upstream engine | `ashhart/TensorFold` @ `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0` (`1.3.8`) | Apache-2.0 |
| Patched binary | `/opt/tf/bin/tensorfold-native` (`carbon-v4` `2135bbf43`, CUDA `13.3` `sm_121a`, Zig `0.17.0`) | `sha256:ec67b4cbc7b6987b91128634fef6c4ca4216267dc3edbeb30a8e3a9b0d76bb04` |
| Entry wrapper | `/opt/tf/bin/sparkrun-serve` (`1x` solo & `2x TP=2` RoCEv2 GID auto-detect) | `sha256:a8324091a97eebf26914384e518c57d0971c7eba46c635568523360b614a801c` |
| Grammar library | `/opt/tf/lib/libtfgrammar.so` (`mlc-ai/xgrammar` `v0.2.8` `97787376` + `dlpack` `bbd2f4d3`) | `sha256:9b3e33f8baa810427548ebc04ac80f9ef98e7281298e6df8410d9d0e84c88b31` |
| CUDA compat driver | `/opt/cuda-compat-13.3/libcuda.so.610.43.02` (from `nvcr.io/nvidia/pytorch:26.07-py3`) | `md5:5f38b4ba53bff882bf86baaecb6f3c29` |
| NCCL & RDMA verbs | `libnccl.so.2.30.7`, `libibverbs.so.1.16.63.0`, `libmlx5.so.1.27.63.0`, `mlx5.driver`, `libnl-3`/`libnl-route-3` | BSD-3-Clause / GPLv2-BSD-2-Clause / LGPLv2.1 |

### Key Changes (`carbon-v4`, `8c6de199f..2135bbf43`)

- Direct dual-rail RoCEv2 RDMA Verbs collectives (`TF_ROCE=1`, `RoCEnante`: `roce_gather.cu`, `roce.zig`, `roce_launch.zig`, `cuda_collective.zig`, `cuda_rank_engine.zig`): auto-uses both active CX-7 HCAs (`rocep1s0f1` + `roceP2p1s0f1`, 2 stripes/peer, shards up to `1024 KiB`) for `roce_sum_bf16` and `roce_sum_f32`.
- Fused BF16 Hyper-Connection writeback (`flashnext_hc.cu` `MODE == 5`: `fn_hc_writeback_bf16`, `fn_hc_writeback_norm_bf16`, `fn_hc_writeback_norm_bf16_q8`) across all `n >= 1`, removing the `n >= 32` threshold and all 80 `fn_bf16_to_f32` unpacks.
- Batched multi-stream `.keep_many` rollback (`rollbackEager` in `cuda_rank_wire.zig`, `cuda_rank_engine.zig`, `cuda_lanes*.zig`, `cuda_mtp_*.zig`), collapsing up to 32 serialized GPU stream syncs and TCP round-trips per decode step into 1.
- Recipe tuning: `TF_FLASHNEXT_WINDOW_GRAPH=0` on `2x` (`TP=2`) and `TF_FLASHNEXT_MTP_MAX_LANES=32` on `1x`.
- Full unbroken `2x TP=2` Quality Gate (`gate-carbon-v4-tp2`): `hardmode 91/100` (`161/176` pts, `1.3 s` median turn), `TC-45 5/5` (`39 ms` TTFT), `straggler` worst `1.02`, `Retrieval Rule 2` `T=0 120/120` & `T=1.0 239/240`, lowest `MemAvailable` `71,840 MB` (`dgx-01`) / `78,227 MB` (`dgx-02`), `0` HTTP 5xx, `0` `U+FFFD`, `0` CUDA/nonfinite errors.

---

## `v1.2.0` (2026-12-09)

Unified `1x` and **`2x DGX Spark` (`TP=2` over dual-rail 200 GbE ConnectX-7 RoCEv2)** release (`carbon-v3`, `8c6de199f`). Lifts single-stream decode to `112.9 tok/s` on code (`+15.3%` vs `v1.1.0`) and `122.5 tok/s` on math (`+18.9%`), lifts `c32` code aggregate throughput to `479.0 tok/s` (`+19.5%` vs `v1.1.0`, `+80.6%` vs `p6`), lifts cold prefill to `4,622 / 4,598 / 4,581 / 4,378 tok/s` (`4,732 / 4,732 / 4,663 / 4,441 tok/s` plain, `131K` in `29.5–29.9 s`), and keeps `71.3–78.1 GB` `MemAvailable` per Spark under the full 262K-context + 16 GiB cache gate.

### Pinned Components

| Component | Source / Pin | Checksum |
|---|---|---|
| Model checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` | Apache-2.0 |
| Container image | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0` (local tag `zigtf-qwen4:v1.2.0`) | Image ID `sha256:943319d0e0644737bed7bcdda007538a3fae9125ff9a9773d1c8bdfc079b1ab8` (`1.14 GB` / `1,144,251,497` bytes unpacked) |
| Upstream engine | `ashhart/TensorFold` @ `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0` (`1.3.8`) | Apache-2.0 |
| Patched binary | `/opt/tf/bin/tensorfold-native` (`carbon-v3` `8c6de199f`, CUDA `13.3` `sm_121a`, Zig `0.17.0`) | `sha256:e60fdcff1f3df30a18bb982a30d0a6bb01a87a9974bb56413155ee09ca1a8ac4` |
| Entry wrapper | `/opt/tf/bin/sparkrun-serve` (`1x` solo & `2x TP=2` RoCEv2 GID auto-detect) | `sha256:a8324091a97eebf26914384e518c57d0971c7eba46c635568523360b614a801c` |
| Grammar library | `/opt/tf/lib/libtfgrammar.so` (`mlc-ai/xgrammar` `v0.2.8` `97787376` + `dlpack` `bbd2f4d3`) | `sha256:9b3e33f8baa810427548ebc04ac80f9ef98e7281298e6df8410d9d0e84c88b31` |
| CUDA compat driver | `/opt/cuda-compat-13.3/libcuda.so.610.43.02` (from `nvcr.io/nvidia/pytorch:26.07-py3`) | `md5:5f38b4ba53bff882bf86baaecb6f3c29` |
| NCCL & RDMA verbs | `libnccl.so.2.30.7`, `libibverbs.so.1.16.63.0`, `libmlx5.so.1.27.63.0`, `mlx5.driver`, `libnl-3`/`libnl-route-3` | BSD-3-Clause / GPLv2-BSD-2-Clause / LGPLv2.1 |

### Key Changes (`carbon-v3`, `0c2bea59c..8c6de199f`)

- Relaxed MXFP8 TC `128x64` alignment (`npad % 64 == 0`) for `1.14x–1.19x` faster DeltaNet `GDN in` projections (`0` mismatches on GB10) and fused prefill MXFP8 activation quant into `fn_attn_gate_q8` and `fn_gdn_fused[_h8]_q8` (removing 40 quant launches + `2.56 GB/chunk` DRAM traffic).
- Fast `2x` `TP=2` path (`TF_FLASHNEXT_TP_FAST=1`, `TF_FLASHNEXT_TP_BF16=1`): sharded `DENSE_Q8=3` MXFP8 projections, column-cut `out_proj`/`o_proj`/`shared_down` + local `sumSlots` (cutting collectives `161 -> 80`/pass and MoE volume `9x`), BF16 `ncclAllReduce` for `n >= 32` (`2.0x` less RoCEv2 wire traffic), side-stream `shared_expert` overlap on both ranks, `ROUTER_FAST` with `(EP_FIRST, EP_COUNT)`, `GDN_LANES32` `_h8` kernels, rank-1 `projectHead` skip, `TP=2` GPU `DEVICE_DRAW`/`HEAD2_COMPACT` + rank-1 `roundTo(..., false)`, and paged KV pool (`TF_FLASHNEXT_KV_PAGES=4096`) with per-rank `Heads.half` sizing.
- Full unbroken `2x TP=2` Quality Gate (`gate-carbon-v3-tp2`): `hardmode 91/100` (`160/176` pts, `1.4 s` median turn), `TC-45 5/5` (`43 ms` TTFT), `straggler` worst `1.02`, `Retrieval Rule 2` `T=0 120/120` & `T=1.0 238/240`, lowest `MemAvailable` `71,329 MB` (`dgx-01`) / `78,051 MB` (`dgx-02`), `0` HTTP 5xx, `0` `U+FFFD`.

---

## `v1.1.0` (2026-12-08)

Second quality-gated public release for 1x NVIDIA DGX Spark (GB10, `sm_121a`): `3.3–3.9x` faster boot (`24–33 s` vs `93–102 s`), `+6.8%` to `+25.3%` higher `c32` aggregate throughput via adaptive MTP lane throttling (`TF_FLASHNEXT_MTP_MAX_LANES=20`), `+2.5%` to `+2.7%` faster cold prefill (`4,432` / `4,144 tok/s` `--no-drafts`), and preserved CUDA graph capture stability under mixed workloads.

### Pinned Components

| Component | Source / Pin | Checksum |
|---|---|---|
| Model checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` | Apache-2.0 |
| Container image | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (also tagged `carbon-v2-0c2bea59c`) | Manifest `sha256:67914e4b0cf26c8fb60d48e9986e16d1807b4695d9a10d27c699eb2e3c7f9ea4`, ID `sha256:6fb26186a3ea0e9773e82bb4d27988857dc0a8ff2a5a9cfe45d8adfce5c9ce1e` (`259.3 MiB` / `271.9 MB` compressed, `887.6 MB` unpacked) |
| Upstream engine | `ashhart/TensorFold` @ `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0` (`1.3.8`) | Apache-2.0 |
| Patched binary | `/opt/tf/bin/tensorfold-native` (`carbon-v2` `0c2bea59c`, CUDA `13.3` `sm_121a`, Zig `0.17.0`) | `sha256:3430495a26a8439f91b7eac4c891dedc782304a2a06bff4bd0357a64c2d081db` |
| Grammar library | `/opt/tf/lib/libtfgrammar.so` (`mlc-ai/xgrammar` `v0.2.8` `97787376` + `dlpack` `bbd2f4d3`) | `sha256:9b3e33f8baa810427548ebc04ac80f9ef98e7281298e6df8410d9d0e84c88b31` |
| CUDA compat driver | `/opt/cuda-compat-13.3/libcuda.so.610.43.02` (from `nvcr.io/nvidia/pytorch:26.07-py3`) | `md5:5f38b4ba53bff882bf86baaecb6f3c29` |

---

## `v1.0.0` (2026-12-07)

First quality-gated public release for 1x NVIDIA DGX Spark (GB10, `sm_121a`): `carbon-v1` (`41561eaaa`), manifest `sha256:fff5a15d6e19dd2afe2ea0b3d2092835c584557fcef3d364bf58f393db1b7946` (`259.1 MB` compressed, `887 MB` unpacked), `hardmode 92/100`, `TC-45 5/5`, `straggler 1.03`, `Retrieval Rule 2` `T=0 120/120` & `T=1.0 234/240`.
