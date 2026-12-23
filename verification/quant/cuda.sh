#!/usr/bin/env bash
# Minimal NVIDIA CUDA 12.8.0 components for offline sm_120a compilation on Linux x86_64.
set -euo pipefail
dst="${1:?choose an empty directory}"
mkdir -p "$dst"
test -z "$(ls -A "$dst")"
cd "$dst"
fetch() {
  curl -fsSL --retry 3 "https://developer.download.nvidia.com/compute/cuda/redist/$1" -o pkg.tar.xz
  echo "$2  pkg.tar.xz" | sha256sum -c -
  tar -xJf pkg.tar.xz --strip-components=1
}
fetch cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.61-archive.tar.xz 145f8779bd56bdfa214447e5cb1b3a206ec1b7398da460e257f2898fd8604c54
fetch cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.55-archive.tar.xz dce4f2e7720d4432ab0861ede2243f9cbd46bc675008932bc9dcdb871fc7d60b
fetch cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.57-archive.tar.xz 5bd3ac35ea8e8ab880e595d5054ee373abf6d9e53dcb8cef0a5c75358dbc0ae2
