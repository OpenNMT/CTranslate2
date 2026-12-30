#! /bin/bash
set -eux

MKL_VERSION=${1:?MKL version required (e.g. 2025.3.0)}

mkl_as_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    else
        sudo "$@"
    fi
}

if command -v apt-get >/dev/null 2>&1; then
    curl -L https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | mkl_as_root gpg --batch --yes --dearmor -o /usr/share/keyrings/intel-oneapi.gpg
    echo "deb [signed-by=/usr/share/keyrings/intel-oneapi.gpg] https://apt.repos.intel.com/oneapi all main" \
        | mkl_as_root tee /etc/apt/sources.list.d/oneAPI.list >/dev/null
    if mkl_as_root apt-get update && mkl_as_root apt-get install -y --no-install-recommends "intel-oneapi-mkl-devel-$MKL_VERSION"; then
        exit 0
    fi
    # Intel's APT index can be malformed even when its signature is valid.
    # Use Intel's version-matched wheels, including the static archives CT2 links.
    # Remove our broken source so later APT steps (e.g. installing Clang) can run.
    mkl_as_root rm -f /etc/apt/sources.list.d/oneAPI.list
    mkl_as_root rm -f /var/lib/apt/lists/apt.repos.intel.com_oneapi_*
    mkl_wheel_prefix=$(mktemp -d)
    python3 -m pip install --only-binary=:all: \
        --ignore-installed --no-cache-dir --prefix="$mkl_wheel_prefix" \
        "mkl-static==${MKL_VERSION}.*" "mkl-include==${MKL_VERSION}.*" \
        "intel-openmp==${MKL_VERSION}.*"
    # Debian's pip adds another "local" directory to an explicit prefix.
    mkl_wheel_data="$mkl_wheel_prefix"
    if [ -f "$mkl_wheel_prefix/local/include/mkl.h" ]; then
        mkl_wheel_data="$mkl_wheel_prefix/local"
    fi
    mkl_as_root mkdir -p /usr/local/include /usr/local/lib
    mkl_as_root cp -a "$mkl_wheel_data/include/." /usr/local/include/
    mkl_as_root cp -a "$mkl_wheel_data/lib/." /usr/local/lib/
    rm -rf "$mkl_wheel_prefix"
    mkl_as_root ldconfig
elif command -v dnf >/dev/null 2>&1; then
    dnf config-manager --add-repo https://yum.repos.intel.com/oneapi
    rpm --import https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
    dnf install -y "intel-oneapi-mkl-devel-$MKL_VERSION"
else
    echo "No supported package manager found (apt-get or dnf)" >&2
    exit 1
fi
