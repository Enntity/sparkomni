# SPDX-License-Identifier: Apache-2.0
# Context: build.sh's pinned public Glitter core checkout (engine/), out-of-tree
# SparkOmni Sparkle (sparkle/), gateway/, web/, clients/, and install/.
# Pure C++20 + CUDA 13.5 SM121 build (zero TensorRT, zero CUTLASS, zero Python in inference).
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS builder
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates build-essential cmake ninja-build \
    zlib1g-dev libjpeg-turbo8-dev \
    cuda-compiler-13-5=13.5.1-1 \
    cuda-cudart-dev-13-5=13.5.76-1 \
    cuda-driver-dev-13-5=13.5.76-1 \
    libcublas-dev-13-5=13.11.0.59-1 \
    libcublas-13-5=13.11.0.59-1 \
    cuda-cudart-13-5=13.5.76-1 && \
    ln -sfn /usr/local/cuda-13.5 /usr/local/cuda && \
    rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda-13.5/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64:${LD_LIBRARY_PATH}
WORKDIR /build
COPY engine/ /build/engine/
COPY sparkle/ /build/sparkle/
ARG BUILD_JOBS=8
# 1. Build & install public Apache-2.0 Glitter core runtime + CMake SDK.
RUN cmake -S /build/engine -B /build/core-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
      -DGLITTER_CUDA=ON \
      -DGLITTER_TRT=OFF \
      -DGLITTER_CUDA_ARCH=sm_121a && \
    cmake --build /build/core-out --target glitter glitter_runtime glitter_trt -j "$BUILD_JOBS" && \
    cmake --install /build/core-out
# 2. Build & install out-of-tree SparkOmni Sparkle + sparkomni-server against Glitter::runtime.
RUN cmake -S /build/sparkle -B /build/sparkle-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
      -DCMAKE_PREFIX_PATH=/usr/local \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build /build/sparkle-out -j "$BUILD_JOBS" && \
    cmake --install /build/sparkle-out

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:95318efecfd68ab3d109da5277863257b06137c84f34a87f38de970d5cd035d3
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    python3 ca-certificates curl zlib1g libjpeg-turbo8 \
    cuda-cudart-13-5=13.5.76-1 \
    libcublas-13-5=13.11.0.59-1 && \
    ln -sfn /usr/local/cuda-13.5 /usr/local/cuda && \
    rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/bin/glitter /usr/local/bin/glitter
COPY --from=builder /usr/local/bin/sparkomni-server /usr/local/bin/sparkomni-server
COPY --from=builder /usr/local/lib/libglitter_runtime.so /usr/local/lib/libglitter_runtime.so
COPY --from=builder /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so
COPY --from=builder /build/engine/LICENSE /opt/sparkomni/notices/GLITTER-LICENSE
COPY gateway/ /opt/sparkomni/gateway/
COPY web/ /opt/sparkomni/web/
COPY clients/ /opt/sparkomni/clients/
COPY install/glitter-source.json install/checkpoints.json install/smoke.py /opt/sparkomni/
COPY LICENSE NOTICE /opt/sparkomni/
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.5/lib64:/usr/local/lib:/usr/local/lib/glitter/sparkles
ENV GLITTER_SPARKLE_PATH=/usr/local/lib/glitter/sparkles
ENV PYTHONDONTWRITEBYTECODE=1
EXPOSE 8018 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s CMD curl -sf http://127.0.0.1:8018/health || exit 1
ARG SOURCE_TREE=dev
LABEL org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/Enntity/sparkomni" \
      io.enntity.sparkomni.source-tree="$SOURCE_TREE"
WORKDIR /opt/sparkomni
ENTRYPOINT ["/usr/local/bin/sparkomni-server"]
CMD ["--model", "/model", "--host", "0.0.0.0", "--port", "8018", "--web-dir", "/opt/sparkomni/web"]
