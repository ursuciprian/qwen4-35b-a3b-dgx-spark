# TensorFold Patch Series (`carbon-v1`, `carbon-v2`, `carbon-v3` & `carbon-v4`)

Applied on top of upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) commit `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`.

## `qwen4-base/`

Base Qwen4-35B-A3B checkpoint shape, MTP FP8 expert loading, DFlash2 optional drafter plumbing, and xgrammar/p8 runtime base:

1. `0001-flashnext-cuda-a-build-time-checkpoint-shape-with-Qw.patch`
2. `0002-flashnext-cuda-the-MTP-head-s-fused-BF16-experts-loa.patch`
3. `0003-flashnext-cuda-fused-BF16-experts-only-from-the-weig.patch`
4. `0004-flashnext-cuda-drafter-runs-a-DFlash2-draft-over-the.patch`
5. `0005-carbon-base-merged-p8-baseline.patch`

## `carbon-v1/`

Native Blackwell `sm_121a` decode and prefill kernel optimizations for DGX Spark (GB10):

1. `0001-carbon-v1-native-sm_121a-MXFP8-NVFP4-TC-prefill-pipe.patch`
   - Enables `-gencode=arch=compute_121a,code=sm_121a` and hardware `-DTF_NATIVE_FP_DECODE` (`cvt.rn.bf16x2.e2m1x2` / `.e4m3x2`)
   - Native `sm_121a` W8A8 `mxf8f6f4` dense prefill GEMM (`flashnext_mxfp8_tc.cu`)
   - Native `sm_121a` W4A4 `mxf4nvf4` grouped MoE prefill GEMM (`nvfp4_tc_experts.cu`)
   - BF16 Tensor Core `m16n8k16` QSA indexer scorer (`fn_qsa_scores_tc` / `_paged`)
   - Fused 2-kernel PDL MXFP8 hyper-connection decode (`flashnext_hc_q8_decode.cu`)
   - Single-launch bit-exact MoE router + execution planner (`tf_route_fused_plan`)
   - MoE wave PDL overlap (`.pdl = true`)
   - Compact `HEAD2` proposal/top-k path (`fn_head2_score_compact` + `fn_head2_topk`) and `round_rows = 128`
2. `0002-flashnext-fix-HC-Q8-decode-scaling-route_tile-128-NV.patch`
   - Fixes `/ STREAMS` and `2.0f * bsig(v)` scaling in fused HC Q8 decode
   - Sets `route_tile = 128` for NVFP4 TC MoE (eliminating double weight reads from `pt=64` splits)
   - Vectorizes `tf_mxfp8_quant_fast` (128B coalesced) and adds fused `tf_gemm_mxfp8_tc_hcup_mix` (eliminating `8.04 GB/chunk` of `s.hc_up` traffic and 80 `fn_hc_dense_mix8` launches)
   - Routes `cuda_shared_split.zig` through `nativeMatmul`
3. `0003-flashnext_mxfp8_tc-fix-m16n8k32-SFA-lane-mapping-for.patch`
   - Fixes `mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` `SFA` lane mapping so `r_hi` rows read their scale from `t == 1` (`lane % 4 == 1`) byte 0 instead of `s_hi << 8` on `t == 0`, restoring cosine similarity from `0.31–0.52` to `0.99964` across all Qwen4 GEMM shapes

## `carbon-v2/`

Boot-time, high-concurrency MTP, and prefill/graph-cache refinements (`41561eaaa..0c2bea59c`):

1. `0001-flashnext-fast-LUT-dense-q8-boot-greedy-GPU-top-k-ad.patch` (`f674ffe47`)
   - Fast 64 KB BF16-to-FP32 LUT + row-major `dense-q8` MXFP8 boot quantization (`3.3x` faster cold boot: `93–102 s` down to `24–33 s`)
   - Greedy/mixed GPU top-k sampling (`cuda_device_draw.zig`)
   - Adaptive high-concurrency MTP throttling via `TF_FLASHNEXT_MTP_MAX_LANES` and `>16`-lane chunked MTP batching (`c32` aggregate throughput `+6.8%` to `+25.3%` over `v1.0.0`)
   - Cold prefill HC + MXFP8 quantization path refinements (`+2.5%` to `+2.7%` cold prefill over `v1.0.0`)
2. `0002-flashnext-restore-late-log-cadence-and-isolate-decod.patch` (`a91703bc4`)
   - Restores late-log cadence and isolates the decode path from prefill HC Q8 fusion
3. `0003-flashnext-preserve-captured-CUDA-graphs-on-seen-set-.patch` (`0c2bea59c`)
   - Preserves captured `c.map` CUDA graphs when clearing `c.seen` at `4 * max_graphs` (`cuda_window_graph.zig`)
   - Skips `HeadManyKey` CUDA graph capture on heterogeneous `> 8`-lane absorb passes (`cuda_mtp_pieces.zig`) to prevent graph re-capture thrashing

## `carbon-v3/`

`sm_121a` prefill fusions and fast native `2x DGX Spark` (`TP=2` RoCEv2) serving (`0c2bea59c..8c6de199f`):

1. `0001-carbon-v3-sm_121a-prefill-fusions-and-fast-2x-DGX-Sp.patch` (`8c6de199f`)
   - **MXFP8 TC `128x64` N-alignment relaxation (`cuda_mxfp8_tc.zig`):** Relaxes `use_128` from `npad % 128 == 0` to `npad % 64 == 0`, enabling the `128x64` tile on all 30 DeltaNet `GDN in` projections (`1.14x–1.19x` faster on GB10, `0` mismatches).
   - **Fused prefill MXFP8 activation quantization (`flashnext_attn.cu`, `flashnext_gdn_fused.cuh`, `cuda_batch.zig`, `cuda_split_lane.zig`):** Fuses `fn_attn_gate_q8` and `fn_gdn_fused[_h8]_q8` to emit `(aq, as)` directly for `outPreQuant`, eliminating 40 `tf_mxfp8_quant_fast` launches and `2.56 GB/chunk` of DRAM traffic on prefill (`n >= 128`).
   - **Fast `2x` `TP=2` path (`TF_FLASHNEXT_TP_FAST=1`, `TF_FLASHNEXT_TP_BF16=1`):**
     - Sharded `DENSE_Q8=3` MXFP8 projections (`q8.stitchedCut` / `q8.cut`) with column-cut `out_proj`/`o_proj`/`shared_expert.down_proj` and local MoE `sumSlots`, reducing collectives per 40-layer pass from **161 to 80** and MoE collective volume by **9x** (`[n, 2048]` instead of `[n, 9, 2048]`).
     - Direct BF16 `ncclAllReduce` (`Collective.sumBf16`, `fn_moe_sum_bf16`, vectorized `fn_bf16_to_f32`) for `n >= 32`, halving RoCEv2 wire bytes (`18.96 GB -> 9.48 GB` on 32K prefill).
     - Side-stream `shared_expert` overlap on both ranks (`cuda_batch_side.zig`), single-launch `ROUTER_FAST` with `(EP_FIRST, EP_COUNT)` (`route_rows.cu`), templated `GDN_LANES32` `_h8` kernels (`flashnext_gdn_lanes.cuh`), rank-1 `projectHead` skip (`cuda_batch_head.zig`), and `TP=2` GPU `DEVICE_DRAW` + `HEAD2_COMPACT` + rank-1 `roundTo(..., false)` (`cuda_lanes.zig`, `cuda_rank_engine.zig`).
     - Paged KV pool (`TF_FLASHNEXT_KV_PAGES=4096`) enabled on `TP=2` with per-rank `Heads.half` seq/draft sizing (`cuda_lanes_load.zig`, `cuda_pages.zig`, `cuda_snap.zig`, `cuda_kv_lanes.zig`, `cuda_mtp_draft.zig`), holding model memory to `17.97 GiB` per Spark and supporting `--parallel 32 --context 262144 --prompt-cache-gib 16`.

## `carbon-v4/`

Direct dual-rail RoCEv2 RDMA Verbs collectives, fused BF16 Hyper-Connection writeback across all `n >= 1`, and batched multi-stream `.keep_many` rollback (`8c6de199f..2135bbf43`, 24 files, `+361/-30` lines):

1. `0001-carbon-v4-dual-rail-RoCEv2-RDMA-collectives-fused-BF.patch` (`2135bbf43`)
   - **Direct dual-rail RoCEv2 RDMA Verbs (`RoCEnante`, `roce_gather.cu`, `roce.zig`, `roce_launch.zig`, `cuda_collective.zig`, `cuda_rank_engine.zig`):** Adds `roce_sum_bf16` (`MODE == 2`) and `roce_sum_f32` (`MODE == 3`) with `initAny` and `roce_max_bytes = 1 MiB`, striping RDMA writes across both active ConnectX-7 HCAs (`rocep1s0f1` + `roceP2p1s0f1`, 2 stripes/peer) to bypass NCCL launch latency on small and medium AllReduces.
   - **Fused BF16 HC writeback across all `n >= 1` (`flashnext_hc.cu`, `cuda_glue.zig`, `cuda_batch*.zig`, `cuda_dense_split.zig`, `cuda_split_lane.zig`, `cuda_moe_native.zig`):** Adds `fn_hc_writeback_bf16`, `fn_hc_writeback_norm_bf16`, and `fn_hc_writeback_norm_bf16_q8` (`MODE == 5`), eliminating the `n >= 32` threshold and all 80 `fn_bf16_to_f32` unpacks so decode collectives also halve wire bytes.
   - **Batched multi-stream `.keep_many` rollback (`cuda_rank_wire.zig`, `cuda_rank_engine.zig`, `cuda_lanes*.zig`, `cuda_mtp_ops.zig`, `cuda_mtp_roll.zig`):** Collapses up to 32 serialized GPU stream syncs and TCP round-trips per decode step into a single `.keep_many` RPC (`rollbackEager`).
