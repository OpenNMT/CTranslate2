#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
f=src/ops/moe_experts_gpu.cu

# Keep the original routing kernels as the baseline. Only the
# standalone benchmark compiles the new CUDA implementation for HIP.
git show "5889d4f8:$f" | sed -n '45,50p;105,135p;274,294p' > "$tmp/kernels.h"
sed -e 's/^#ifndef CT2_USE_HIP/#if 1/' \
    -e 's/__shfl_down_sync(0xffffffffu, value, offset)/__shfl_down(value, offset, 32)/' \
    "$f" > "$tmp/current.hip"

flags=(-O3 -std=c++20 -DCT2_WITH_CUDA -Wno-deprecated-literal-operator -Iinclude -Ithird_party -Isrc)
clang++ "${flags[@]}" -c src/ops/moe_experts.cc -o "$tmp/moe.o"
clang++ "${flags[@]}" -DCT2_USE_HIP -D__HIP_PLATFORM_AMD__ --offload-arch=gfx1151 \
  --rocm-device-lib-path=/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode \
  -I"$tmp" "$tmp/current.hip" "$d/bench.hip" "$tmp/moe.o" \
  -Lbuild/amd -Wl,-rpath,"$PWD/build/amd" -lctranslate2 -lamdhip64 -o "$d/bench"
