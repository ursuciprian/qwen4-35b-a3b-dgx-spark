# TensorFold Patch Series (`carbon-v1`)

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
