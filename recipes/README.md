# Recipes

Recipes exposed by `sparkrun recipe list` for the `qwen4-35b-a3b-1x` registry. All recipes pin checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` by revision, pull a public GHCR image, and require no mods, no host volumes, and no `--trust-remote-code`.

| recipe | release | checkpoint revision | image | notes |
|---|---|---|---|---|
| [`qwen4-35b-a3b-tensorfold-1x-dgx-spark`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark.yaml) | `v1.1.0` | `7d83fac3` | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (`259.3 MiB` download) | Quality-gated TensorFold native `sm_121a` (`carbon-v2`), `31 s` boot, built-in MTP head, 262K context, 16 GiB prompt cache, `--parallel 32`. |
| [`qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous`](qwen4-35b-a3b/qwen4-35b-a3b-tensorfold-1x-dgx-spark-previous.yaml) | `v1.0.0` | `7d83fac3` | `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0` (`259.1 MB` download) | Previous release (`carbon-v1`) kept for quick rollback. |

## Launch with `sparkrun`

```sh
sparkrun registry add https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark
sparkrun run qwen4-35b-a3b-tensorfold-1x-dgx-spark --hosts <spark> --solo
```

`sparkrun` pulls `ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.1.0` (`259.3 MiB` / `271.9 MB` compressed, `887.6 MB` unpacked) and downloads `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.7 GB`) automatically on first run. To pre-fetch the checkpoint beforehand:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
```

## Optional Local DFlash2 Drafter

The default recipe uses the Apache-2.0 built-in MTP head (`97.9 tok/s` `c1` code, `442.7 tok/s` `c16` code, `400.7 tok/s` `c32` code, `417.9 tok/s` `c32` prose `T=1.0`). If you want higher single-stream code/math decode (`137.9 tok/s` `c1` code, `160.2 tok/s` `c1` math) for local testing, `tensorfold-native` also supports `RadixArk/Qwen4-35B-A3B-Dflash2` (note: no upstream license file is published on Hugging Face, so it is kept out of the shipped recipe):

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
```

Pass the local snapshot path via `--drafter <snapshot_dir>` with `TF_DFLASH_GRAPH=1` and `TF_Q35_DFLASH_ABSORB_BATCH=1`.
