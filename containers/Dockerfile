# Build with the repository root as the Docker context.
ARG CUDA_VERSION=12.4.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS builder
ARG CMAKE_CUDA_ARCHITECTURES="80;86;89"
ARG JOBS=4
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl libboost-dev libeigen3-dev \
        ninja-build patch zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY patches/0[1-6]-*.patch patches/resident-source.sha256 patches/
COPY scripts/install_resident.sh scripts/iqtree-gpu scripts/
# Use the same pinned download, six patches and patched-source manifest as on the host.
RUN bash scripts/install_resident.sh --prefix /opt/iqtree-gpu \
        --cuda-arch "$CMAKE_CUDA_ARCHITECTURES" --jobs "$JOBS"

FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bash libgomp1 libstdc++6 mawk zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/iqtree-gpu/ /opt/iqtree-gpu/
COPY LICENSE /opt/iqtree-gpu/LICENSE
ENV PATH="/opt/iqtree-gpu/bin:${PATH}"
RUN iqtree3 --version && iqtree-gpu --help
WORKDIR /work
ENTRYPOINT ["/opt/iqtree-gpu/bin/iqtree-gpu"]
CMD ["--help"]
