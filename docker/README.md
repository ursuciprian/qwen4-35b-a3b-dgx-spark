# Building `zigtf-qwen4:carbon-v1` Locally on DGX Spark

The `zigtf-qwen4:carbon-v1` container image is built locally on the DGX Spark from upstream [TensorFold](https://github.com/ashhart/TensorFold) commit `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0` plus the patch stack in [`patches/`](../patches/).

## Prerequisites

- NVIDIA DGX Spark (`aarch64`, GB10 `sm_121a`, Ubuntu 24.04, CUDA host driver 580.x)
- Zig `0.17.0` and CUDA `13.3` toolkit (`nvcc 13.3.73`) for native `sm_121a` block-scaled MMA PTX (`mxf8f6f4`, `mxf4nvf4`, `cvt.rn.bf16x2.e2m1x2`)
- `cuda-compat-13.3` (`libcuda.so.610.43.02`) and `libtfgrammar.so` (xgrammar v0.2.8)

## Build Steps

1. Clone upstream TensorFold and apply the patch series in order:

```sh
git clone https://github.com/ashhart/TensorFold tf
cd tf
git checkout c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0
git am ../patches/qwen4-base/*.patch
git am ../patches/carbon-v1/*.patch
```

2. Build `tensorfold-native` offline inside the CUDA 13.3 + Zig 0.17.0 builder container (`--network none`, CPU-only):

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

3. Package the runtime container:

```sh
cp zig-out-a3b/native/bin/tensorfold-native img/tensorfold-native
docker build -f docker/Dockerfile.runtime -t zigtf-qwen4:carbon-v1 img/
```

The resulting image (`zigtf-qwen4:carbon-v1`) exposes `/opt/tf/bin/tensorfold-native` with `LD_LIBRARY_PATH` prefixed by `/opt/cuda-compat-13.3:/opt/tf/lib`.
