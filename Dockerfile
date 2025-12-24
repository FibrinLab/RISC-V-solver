FROM ghcr.io/tenstorrent/tt-xla/tt-xla-ird-ubuntu-22-04:latest

# Set environment variables for Tenstorrent drivers (typical defaults)
ENV TT_METAL_HOME=/opt/tenstorrent/tt-metal
ENV ARCH_NAME=grayskull 

# Install any additional build utilities if missing
USER root
RUN apt-get update && apt-get install -y \
    cmake \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy source code
COPY . .

# Build the application
# We use -O3 for maximum optimization on the RISC-V cores
RUN mkdir build && cd build && \
    cmake -DCMAKE_BUILD_TYPE=Release .. && \
    make -j$(nproc)

# Entrypoint to run the benchmark
ENTRYPOINT ["./build/ama_kernel"]