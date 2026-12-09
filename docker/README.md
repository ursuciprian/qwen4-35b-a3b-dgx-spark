# Container Image (`ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark`)

## Prebuilt Image (Unified `1x` & `2x TP=2`)

Both the `2x` (`TP=2` RoCEv2) and `1x` (`TP=1`) `sparkrun` recipes use the same unified slim runtime image:

```sh
docker pull ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.2.0
```

- **Size:** `1.14 GB` (`1,144,251,497` bytes) unpacked (`~350 MB` compressed)
- **Image ID:** `sha256:943319d0e0644737bed7bcdda007538a3fae9125ff9a9773d1c8bdfc079b1ab8`
- **Contents:** `ubuntu:24.04` + `/opt/tf/bin/tensorfold-native` (`carbon-v3` `8c6de199f`, `sha256:e60fdcff...`) + `/opt/tf/bin/sparkrun-serve` (`sha256:a8324091...`) + `/opt/tf/lib/libtfgrammar.so` (`xgrammar v0.2.8` `97787376`, `sha256:9b3e33f8...`) + `/opt/cuda-compat-13.3/` (`610.43.02`) + NVIDIA NCCL `2.30.7` (`libnccl.so.2.30.7`) + `rdma-core` (`libibverbs.so.1.16.63.0`, `libmlx5.so.1.27.63.0`, `mlx5.driver`, `libnl-3`/`libnl-route-3`) + upstream license/notice files (`/src/TensorFold/`, `/opt/tf/LICENSES/`, `/workspace/license.txt`). See [`NOTICE`](../NOTICE).

## Building From Source on DGX Spark

To rebuild the binary and unified slim runtime image offline on a DGX Spark (`aarch64`, GB10 `sm_121a`, Zig `0.17.0`, CUDA `13.3` `nvcc 13.3.73`):

1. Clone upstream TensorFold and apply the patch series in order:

```sh
git clone https://github.com/ashhart/TensorFold tf
cd tf
git checkout c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0
git am ../patches/qwen4-base/*.patch
git am ../patches/carbon-v1/*.patch
git am ../patches/carbon-v2/*.patch
git am ../patches/carbon-v3/*.patch
```

2. Build `tensorfold-native` offline inside the CUDA 13.3 + Zig 0.17.0 builder container (`docker/Dockerfile.builder`, `--network none`, CPU-only):

```sh
docker run --rm --network none \
  -u "$(id -u):$(id -g)" \
  -v "$PWD/..:/work" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/zigcache/global \
  -e ZIG_LOCAL_CACHE_DIR=/work/zigcache/local \
  -w /work/tf \
  zigtf-builder:0.17.0-cu13.3 \
  zig build native -j12 \
    -Doptimize=ReleaseFast \
    -Dnvcc=/usr/local/cuda/bin/nvcc \
    -Dsm=121 \
    -Dnative-fp-decode=true \
    -Dflashnext-shape=a3b \
    --prefix zig-out-a3b
```

3. Stage `tensorfold-native`, `docker/sparkrun-serve`, `libtfgrammar.so` (built via `zig build grammar -Dxgrammar=<xgrammar v0.2.8>`), `cuda-compat-13.3` (`/usr/local/cuda-13.3/compat/lib.real` from `nvcr.io/nvidia/pytorch:26.07-py3`), NCCL `2.30.7` + `rdma-core`/`mlx5` + `libnl-3`/`libnl-route-3` runtime libraries, CA certificates, and license files, then package with `docker/Dockerfile.runtime`:

```sh
docker build -f docker/Dockerfile.runtime -t zigtf-qwen4:v1.2.0 img-slim-v120/
```
