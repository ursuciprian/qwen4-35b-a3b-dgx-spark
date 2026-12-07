# Recipes

Recipes exposed by `sparkrun recipe list` for the `qwen4-35b-a3b-1x` registry.

| recipe | checkpoint revision | image | notes |
|---|---|---|---|
| [`qwen4-35b-a3b-tensorfold-1x-dgx-spark`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml) | `7d83fac3` | `zigtf-qwen4:carbon-v1` (local build) | TensorFold native `sm_121a` (`carbon-v1`, Apache-2.0) with built-in MTP head, 262K context, 16 GiB prompt cache, `--parallel 32`. |

## Launch with `sparkrun`

1. Build `zigtf-qwen4:carbon-v1` locally on the DGX Spark (see [`docker/README.md`](../docker/README.md) and [`patches/README.md`](../patches/README.md)).
2. Pre-fetch the pinned Apache-2.0 checkpoint:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
```

3. Register this repo and launch:

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

## Optional Local DFlash2 Drafter

The default recipe uses the Apache-2.0 built-in MTP head. If you want higher single-stream code/math decode throughput for local testing, `tensorfold-native` also supports `RadixArk/Qwen4-35B-A3B-Dflash2` (note: no upstream license file is published on Hugging Face, so it is kept out of the default recipe):

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
```

Pass the local snapshot path via `--drafter <snapshot_dir>` with `TF_DFLASH_GRAPH=1` and `TF_Q35_DFLASH_ABSORB_BATCH=1`.
