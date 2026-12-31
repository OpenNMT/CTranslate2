#!/bin/bash
set -e
set -x

brew install libomp

# Get the actual libomp path
LIBOMP_PREFIX=$(brew --prefix libomp)

# Set environment variables
export LDFLAGS="-L${LIBOMP_PREFIX}/lib"
export CPPFLAGS="-I${LIBOMP_PREFIX}/include"
export CMAKE_PREFIX_PATH="${LIBOMP_PREFIX}"

# Critical: Set OpenMP flags explicitly for CMake
export OpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include"
export OpenMP_C_LIB_NAMES="omp"
export OpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include"
export OpenMP_CXX_LIB_NAMES="omp"
export OpenMP_omp_LIBRARY="${LIBOMP_PREFIX}/lib/libomp.dylib"

mkdir build-release && cd build-release

CMAKE_EXTRA_OPTIONS=''

if [ "$CIBW_ARCHS" == "arm64" ]; then

    CMAKE_EXTRA_OPTIONS='-DCMAKE_OSX_ARCHITECTURES=arm64 -DWITH_ACCELERATE=ON -DWITH_MKL=OFF -DOPENMP_RUNTIME=NONE -DWITH_RUY=ON -DWITH_MPS=ON'

else

    # Install OneAPI MKL
    # See https://github.com/oneapi-src/oneapi-ci for installer URLs
    ONEAPI_INSTALLER_URL=https://registrationcenter-download.intel.com/akdlm/IRC_NAS/cd013e6c-49c4-488b-8b86-25df6693a9b7/m_BaseKit_p_2023.2.0.49398.dmg
    wget --no-verbose --tries=3 --retry-on-host-error --retry-connrefused \
        --waitretry=30 --timeout=60 "$ONEAPI_INSTALLER_URL"
    ONEAPI_INSTALLER=$(basename "$ONEAPI_INSTALLER_URL")
    ONEAPI_SHA256=7dcb9819649e9636e3468040acc164fe5b5413334ec3f4c50f02f7a77e5488d0
    echo "$ONEAPI_SHA256  $ONEAPI_INSTALLER" | shasum -a 256 -c -
    hdiutil attach -noautofsck "$ONEAPI_INSTALLER"
    # Only run an installer signed with Intel's Developer ID.
    codesign --verify --deep --strict --verbose=2 \
        -R='anchor apple generic and certificate leaf[subject.OU] = "Z3L495V9L4"' \
        "/Volumes/${ONEAPI_INSTALLER%.dmg}/bootstrapper.app"
    sudo "/Volumes/${ONEAPI_INSTALLER%.dmg}/bootstrapper.app/Contents/MacOS/bootstrapper" --silent --eula accept --components intel.oneapi.mac.mkl.devel

    ONEDNN_VERSION=3.5.3
    ONEDNN_SHA256=ddbc26c75978c5e864050f699dbefbf5bff9c0b8d2af827845708e1376471f17
    wget -q https://github.com/oneapi-src/oneDNN/archive/refs/tags/v${ONEDNN_VERSION}.tar.gz
    echo "$ONEDNN_SHA256  v${ONEDNN_VERSION}.tar.gz" | shasum -a 256 -c -
    tar xf "v${ONEDNN_VERSION}.tar.gz" && rm "v${ONEDNN_VERSION}.tar.gz"
    cd "oneDNN-${ONEDNN_VERSION}"
    cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
          -DCMAKE_BUILD_TYPE=Release \
          -DONEDNN_LIBRARY_TYPE=STATIC \
          -DONEDNN_BUILD_EXAMPLES=OFF \
          -DONEDNN_BUILD_TESTS=OFF \
          -DONEDNN_ENABLE_WORKLOAD=INFERENCE \
          -DONEDNN_ENABLE_PRIMITIVE="CONVOLUTION;REORDER" \
          -DONEDNN_BUILD_GRAPH=OFF \
          -DONEDNN_ENABLE_JIT_PROFILING=OFF \
          -DONEDNN_ENABLE_ITT_TASKS=OFF \
          -DOpenMP_C_FLAGS="${OpenMP_C_FLAGS}" \
          -DOpenMP_CXX_FLAGS="${OpenMP_CXX_FLAGS}" \
          -DOpenMP_omp_LIBRARY="${OpenMP_omp_LIBRARY}" \
          -DCMAKE_C_FLAGS="${CPPFLAGS}" \
          -DCMAKE_CXX_FLAGS="${CPPFLAGS}" .
    sudo make -j$(sysctl -n hw.physicalcpu_max) install
    cd ..
    rm -r "oneDNN-${ONEDNN_VERSION}"

    CMAKE_EXTRA_OPTIONS='-DWITH_DNNL=ON'

fi

cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_CLI=OFF \
      -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
      -DOpenMP_C_FLAGS="${OpenMP_C_FLAGS}" \
      -DOpenMP_CXX_FLAGS="${OpenMP_CXX_FLAGS}" \
      -DOpenMP_omp_LIBRARY="${OpenMP_omp_LIBRARY}" \
      $CMAKE_EXTRA_OPTIONS ..

sudo VERBOSE=1 make -j$(sysctl -n hw.physicalcpu_max) install
cd ..
rm -r build-release

cp README.md python/
