# Offline CUDA 13.3 + Zig 0.17.0 builder for TensorFold native (sm_121a / GB10)
#
# Extracts the CUDA 13.3 toolkit (nvcc 13.3.73, required for sm_121a native
# mxf8f6f4 / mxf4nvf4 block-scaled tensor-core PTX) from nvcr.io/nvidia/pytorch:26.07-py3,
# plus cuda-compat-13.3 (libcuda.so.610.43.02) and libtfgrammar.so (xgrammar v0.2.8).

FROM nvcr.io/nvidia/pytorch:26.07-py3 AS cu133
FROM zigtf-qwen4:c05d9ff3-p8 AS p8src
FROM zigtf-builder:0.17.0-cu13.0.2

RUN rm -rf /usr/local/cuda /usr/local/cuda-13.0 /usr/local/cuda-13
COPY --from=cu133 /usr/local/cuda-13.3 /usr/local/cuda-13.3
RUN ln -s /usr/local/cuda-13.3 /usr/local/cuda && ln -s /usr/local/cuda-13.3 /usr/local/cuda-13
COPY compat /opt/cuda-compat-13.3
COPY --from=p8src /opt/tf/lib /opt/tf/lib

ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/opt/cuda-compat-13.3:/opt/tf/lib:/usr/local/cuda/lib64"
