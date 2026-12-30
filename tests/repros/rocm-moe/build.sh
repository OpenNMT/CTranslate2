set -eu
d=$(dirname "$0")
f=src/ops/moe_experts_gpu.cu
sed -n '45,50p;105,135p;274,294p' "$f" > "$d/kernels.h"
clang++ -x hip --offload-arch=gfx1151 --rocm-device-lib-path=/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode -O3 -std=c++20 -Wno-deprecated-literal-operator -Iinclude -Ithird_party "$d/bench.hip" -Lbuild/amd -Wl,-rpath,$PWD/build/amd -lctranslate2 -lamdhip64 -o "$d/bench"
