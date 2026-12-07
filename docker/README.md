# Container Image (`ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark`)

## Prebuilt Image (Default)

The shipped `sparkrun` recipe pulls the public slim runtime image automatically:

```sh
docker pull ghcr.io/ursuciprian/qwen4-35b-a3b-dgx-spark:v1.0.0
```

- **Size:** `259.1 MB` compressed download (`887 MB` unpacked)
- **Manifest digest:** `sha256:fff5a15d6e19dd2afe2ea0b3d2092835c584557fcef3d364bf58f393db1b7946`
- **Contents:** `ubuntu:24.04` + `/opt/tf/bin/tensorfold-native` (`carbon-v1` `41561eaaa`) + `/opt/tf/lib/libtfgrammar.so` (`xgrammar v0.2.8` `97787376`) + `/opt/cuda-compat-13.3/` (`610.43.02`) + upstream license/notice files (`/src/TensorFold/`, `/opt/tf/LICENSES/`, `/workspace/license.txt`). See [`NOTICE`](../NOTICE).

## Building From Source on DGX Spark

To rebuild the binary and slim runtime image offline on a DGX Spark (`aarch64`, GB10 `sm_121a`, Zig `0.17.0`, CUDA `13.3` `nvcc 13.3.73`):

1. Clone upstream TensorFold and apply the patch series in order:

```sh
git clone https://github.com/ashhart/TensorFold tf
cd tf
git checkout c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0
git am ../patches/qwen4-base/*.patch
git am ../patches/carbon-v1/*.patch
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
  zig build native -j8 \
    -Doptimize=ReleaseFast \
    -Dnvcc=/usr/local/cuda/bin/nvcc \
    -Dsm=121 \
    -Dnative-fp-decode=true \
    -Dflashnext-shape=a3b \
    --prefix zig-out-a3b
```

3. Stage `tensorfold-native`, `libtfgrammar.so` (built via `zig build grammar -Dxgrammar=<xgrammar v0.2.8>`), `cuda-compat-13.3` (`/usr/local/cuda-13.3/compat/lib.real` from `nvcr.io/nvidia/pytorch:26.07-py3`), CA certificates, and license files, then package with `docker/Dockerfile.runtime`:

```sh
docker build -f docker/Dockerfile.runtime -t zigtf-qwen4:v1.0.0 img-slim/
```
