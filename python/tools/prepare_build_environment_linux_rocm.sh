#! /bin/bash

set -e
set -x

rm -rf /host/usr/local/lib/{android,node_modules}
rm -rf /host/usr/local/.ghcup
rm -rf /host/usr/local/share/{powershell,chromium}
rm -rf /host/usr/local/julia*
rm -rf /host/usr/share/{dotnet,swift}
rm -rf /host/usr/share/az_*
rm -rf /host/usr/lib/{jvm,google-cloud-sdk}
rm -rf /host/opt/hostedtoolcache/{CodeQL,go,node,Ruby}
rm -rf /host/opt/{microsoft,az,google}
df -h

# ccache is optional: use it when it can be installed (the cache directory is
# mounted at /ccache by the CI workflow).
dnf install -y epel-release ccache || echo "ccache not available"
CMAKE_LAUNCHER_OPTIONS=''
if command -v ccache > /dev/null; then
    CMAKE_LAUNCHER_OPTIONS='-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache'
    ccache --zero-stats
fi

export LIBRARY_PATH="/opt/rh/gcc-toolset-14/root/usr/lib/gcc/x86_64-redhat-linux/14:${LIBRARY_PATH:-}"

tee /etc/yum.repos.d/rocm.repo <<EOF
[rocm]
name=ROCm 7.2.0 repository
baseurl=https://repo.radeon.com/rocm/el8/7.2/main
enabled=1
priority=50
gpgcheck=1
gpgkey=https://repo.radeon.com/rocm/rocm.gpg.key

[amdgraphics]
name=AMD Graphics 7.2.0 repository
baseurl=https://repo.radeon.com/graphics/7.2/el/8/main/x86_64/
enabled=1
priority=50
gpgcheck=1
gpgkey=https://repo.radeon.com/rocm/rocm.gpg.key
EOF
dnf clean all
dnf install -y rocm-hip-sdk

export HIP_PLATFORM=amd
export HIP_PATH=$ROCM_PATH
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/amdgcn/bitcode
export HIP_CLANG_ROOT=$ROCM_PATH/lib/llvm
export PYTORCH_ROCM_ARCH="gfx1030;gfx1031;gfx1032;gfx1035;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"

pip install "cmake==3.24.*"

"$(dirname "$0")/install_mkl.sh" 2025.3
"$(dirname "$0")/build_onednn.sh" 3.10.2 uxlfoundation/oneDNN
"$(dirname "$0")/build_openmpi.sh" 4.1.6
export LD_LIBRARY_PATH="/usr/local/lib/:$LD_LIBRARY_PATH"

mkdir build-release && cd build-release

cmake -DCMAKE_C_COMPILER=amdclang -DCMAKE_CXX_COMPILER=amdclang++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-msse4.1 -Wno-deprecated-literal-operator" -DCMAKE_HIP_FLAGS="-Wno-deprecated-literal-operator" -DBUILD_CLI=OFF -DWITH_DNNL=ON -DOPENMP_RUNTIME=COMP -DWITH_HIP=ON -DCMAKE_HIP_ARCHITECTURES="$PYTORCH_ROCM_ARCH" $CMAKE_LAUNCHER_OPTIONS ..

VERBOSE=1 make -j$(nproc) install
cd ..
if command -v ccache > /dev/null; then ccache --show-stats; fi
rm -r build-release

cp README.md python/
