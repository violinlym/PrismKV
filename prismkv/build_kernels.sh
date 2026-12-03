#!/usr/bin/env bash
# Build all PrismKV native CUDA (.cu) and C++ OpenMP (.cpp) shared libraries.
# Usage:
#   bash prismkv/build_kernels.sh            # defaults to sm_80 (A100)
#   CUDA_ARCH=sm_90 bash prismkv/build_kernels.sh   # for H100
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_ARCH="${CUDA_ARCH:-sm_80}"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda-12.4/bin/nvcc)}"

echo "[PrismKV] Building CUDA kernels (arch=${CUDA_ARCH}, nvcc=${NVCC})..."
for name in a2kv_bf16_cuda a2kv_head_cuda a2kv_huginn_cuda prismkv_gpu_solver; do
  echo "  -> lib${name}.so"
  "$NVCC" -O3 "-arch=${CUDA_ARCH}" --shared -Xcompiler -fPIC \
    -o "${DIR}/lib${name}.so" "${DIR}/${name}.cu"
done

echo "[PrismKV] Building C++ OpenMP kernels..."
for name in a2kv_cpu_ops a2kv_centroid_ops a2kv_v4_ops a2kv_v4_k0_ops; do
  echo "  -> lib${name}.so"
  g++ -O3 -march=native -fopenmp -shared -fPIC \
    -o "${DIR}/lib${name}.so" "${DIR}/${name}.cpp"
done

echo "[PrismKV] All 8 native shared libraries built successfully."
ls -lh "${DIR}"/lib*.so
