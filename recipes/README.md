# Recipes

Recipes exposed by `sparkrun recipe list` for the `qwen4-35b-a3b` registry. All recipes pin checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` by revision, pull a public GHCR image, and require no mods, no host volumes, and no `--trust-remote-code`.

| recipe | nodes | release | checkpoint revision | image | notes |
|---|---|---|---|---|---|
| [`qwen4-35b-a3b-tensorfold-2x-dgx-spark`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-2x-dgx-spark.yaml) | `2x` (`TP=2`) | `v1.2.0` | `7d83fac3` | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0` (`1.14 GB` unpacked) | Quality-gated TensorFold native `sm_121a` (`carbon-v3`) over 200 GbE RoCEv2 (`c1` `112.9 tok/s`, `c32` `479.0 tok/s`, `131K` PP `4,378–4,441 tok/s`, `hardmode 91/100`, `71+ GB` free/Spark). |
| [`qwen4-35b-a3b-tensorfold-1x-dgx-spark`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml) | `1x` (`TP=1`) | `v1.2.0` | `7d83fac3` | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0` (`1.14 GB` unpacked) | Unified `carbon-v3` single-Spark recipe with `128x64` GDN-in + fused prefill MXFP8 quant (`8K` PP `4,384–4,454 tok/s`), built-in MTP head, 262K context, 16 GiB prompt cache. |
| [`qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous.yaml) | `1x` (`TP=1`) | `v1.1.0` | `7d83fac3` | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (`259.3 MiB` download) | Previous `1x` release (`carbon-v2`) kept for quick rollback. |

## Launch with `sparkrun`

### 2x DGX Spark (`TP=2` over 200 GbE RoCEv2 — fastest)

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-2x-dgx-spark --hosts <spark1-cx7-ip>,<spark2-cx7-ip>
```

The `/opt/tf/bin/sparkrun-serve` entry point auto-detects each Spark's RoCEv2 IPv4 GID index from `/sys/class/infiniband`, configures `TF_RANK_SECRET_FILE`, and computes a fast metadata `TENSORFOLD_CHECKPOINT_SHA256` so cold `TP=2` boot completes in ~69 seconds without hashing 43.7 GB on every restart. If your ConnectX-7 interface or HCA names differ from `enp1s0f1np1` / `rocep1s0f1,roceP2p1s0f1`, override them with `-e NCCL_SOCKET_IFNAME=... -e NCCL_IB_HCA=...` (and `-e QWEN4_MASTER=<head-cx7-ip>` if `--hosts` uses management IPs).

### 1x DGX Spark (`TP=1`)

```sh
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

To pre-fetch the checkpoint (`43.7 GB`) beforehand on each Spark:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
```

## Optional Local DFlash2 Drafter

The shipped recipes use the Apache-2.0 built-in MTP head (`112.9 tok/s` `c1` code / `479.0 tok/s` `c32` code on `2x`, `97.2 tok/s` `c1` code on `1x`). For single-stream code/math local testing, `tensorfold-native` also supports `RadixArk/Qwen4-35B-A3B-Dflash2` (no upstream license file is published on Hugging Face, so it is kept out of the shipped recipes):

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
```

Pass the local snapshot path via `--drafter <snapshot_dir>` with `TF_DFLASH_GRAPH=1` and `TF_Q35_DFLASH_ABSORB_BATCH=1`.
