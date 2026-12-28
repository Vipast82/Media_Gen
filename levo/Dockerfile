# foundry/levo:local - LeVo 2 (SongGeneration 2) song generation via LeVo2.cpp (C++/GGML, CUDA), with a tiny HTTP API.
# Personal use only: the LeVo 2 weights are licensed for research/academic/education use, not commercial use.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG LEVO_REF=main
RUN git clone --recurse-submodules https://github.com/ckadirt/LeVo2.cpp.git /src \
    && cd /src && git checkout "$LEVO_REF" && git submodule update --init --recursive \
    && git rev-parse HEAD > /src/LEVO_COMMIT
WORKDIR /src
# LEVO_CUDA_ARCH: 86 = RTX 30, 89 = RTX 40 (Ada, the default), 120 = RTX 50. Tests off: they need the real model files.
# The build container has no GPU driver, so libcuda.so.1 is linked against the CUDA stub library
# (the real driver library is injected by the NVIDIA runtime when the container runs).
ARG LEVO_CUDA_ARCH=89
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && export LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="$LEVO_CUDA_ARCH" -DLEVO_BUILD_TESTS=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build build -j"$(nproc)"
RUN mkdir -p /out/bin /out/lib \
    && cp build/bin/levo-cli build/bin/levo-render /out/bin/ \
    && (find build -name "*.so*" -not -path "*stubs*" -exec cp -P {} /out/lib/ \; || true) \
    && cp /src/LEVO_COMMIT /out/

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 ffmpeg ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/bin/ /opt/levo/bin/
COPY --from=build /out/lib/ /opt/levo/lib/
COPY --from=build /out/LEVO_COMMIT /opt/levo/LEVO_COMMIT
ENV LD_LIBRARY_PATH=/opt/levo/lib \
    PYTHONUNBUFFERED=1
COPY levo_api.py /opt/levo/levo_api.py
EXPOSE 8191
CMD ["python3", "/opt/levo/levo_api.py"]
