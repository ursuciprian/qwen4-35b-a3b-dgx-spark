# Versions

Release history and pinned component digests for `qwen4-35b-a3b-dgx-spark`.

| Release | Date | Image Tag | Image Digest | TensorFold Commit | Hardmode | Retrieval Rule 2 (`T=0` / `T=1.0`) | Code `c1` `T=0` | Cold PP `8K` / `131K` |
|---|---|---|---|---|---|---|---:|---:|
| **`v1.0.0`** | 2026-12-07 | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` | `sha256:fff5a15d6e19...` | `c05d9ff3` + `carbon-v1` (`41561eaaa`) | `92 / 100` | `120 / 120` / `234 / 240` | `100.3 tok/s` | `4,266` / `3,944 tok/s` |

---

## `v1.0.0` (2026-12-07)

First quality-gated public release for 1x NVIDIA DGX Spark (GB10, `sm_121a`).

### Pinned Components

| Component | Source / Pin | Checksum |
|---|---|---|
| Model checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` | Apache-2.0 |
| Container image | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` (also tagged `carbon-v1-41561eaaa`) | Manifest `sha256:fff5a15d6e19dd2afe2ea0b3d2092835c584557fcef3d364bf58f393db1b7946`, ID `sha256:63d7e0aab24295d6081fc6a05f31108143b6ede81673e687bfe629ca25354c84` (`259.1 MB` compressed, `887 MB` unpacked) |
| Upstream engine | `ashhart/TensorFold` @ `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0` (`1.3.8`) | Apache-2.0 |
| Patched binary | `/opt/tf/bin/tensorfold-native` (`carbon-v1` `41561eaaa`, CUDA `13.3` `sm_121a`, Zig `0.17.0`) | `sha256:f765f8115773cd6ac975791e736b25d9ba72ecb7ca888f1718d2fd0e681d49bf` |
| Grammar library | `/opt/tf/lib/libtfgrammar.so` (`mlc-ai/xgrammar` `v0.2.8` `97787376` + `dlpack` `bbd2f4d3`) | `sha256:9b3e33f8baa810427548ebc04ac80f9ef98e7281298e6df8410d9d0e84c88b31` |
| CUDA compat driver | `/opt/cuda-compat-13.3/libcuda.so.610.43.02` (from `nvcr.io/nvidia/pytorch:26.07-py3`) | `md5:5f38b4ba53bff882bf86baaecb6f3c29` |

### Key Changes (`carbon-v1`)

- Native Blackwell `sm_121a` CUDA 13.3 build (`-gencode=arch=compute_121a,code=sm_121a`, `-DTF_NATIVE_FP_DECODE`) with slim `ubuntu:24.04` runtime (`887 MB` unpacked vs `8.04 GB` devel image).
- Decode: fused 2-kernel PDL MXFP8 HC decode (`TF_FLASHNEXT_HC_Q8_FUSE=1`), single-launch bit-exact MoE router (`TF_FLASHNEXT_ROUTER_FAST=1`), MoE wave PDL (`TF_FLASHNEXT_MOE_PDL=1`), compact `HEAD2` (`TF_FLASHNEXT_HEAD2_COMPACT=1`) + `round_rows=128`, `DENSE_Q8=3`, multi-stream lanes (`GDN_LANES32=1`, `ATTN_LANES_PAGED=1`, `DEVICE_DRAW=1`).
- Prefill: W8A8 `mxf8f6f4` dense GEMM (`TF_FLASHNEXT_MXFP8_TC=1`) with exact `m16n8k32` `SFA` lane mapping (`41561eaaa`), vectorized MXFP8 quant + fused `tf_gemm_mxfp8_tc_hcup_mix`, W4A4 `mxf4nvf4` `BM=128` grouped MoE (`TF_FLASHNEXT_MOE_FP4_TC=1`, `route_tile=128`), BF16 TC `m16n8k16` QSA indexer (`TF_FLASHNEXT_QSA_TC=1`), `PREFILL_MTP_LEAN=1`, and `CHUNK_SOLO=8192`.
- Full benchmarks and Quality Gate verdict: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
