#! /bin/bash
set -eux

ONEDNN_VERSION=${1:?oneDNN version required (e.g. 3.5.3)}
ONEDNN_REPO=${2:-oneapi-src/oneDNN}
ONEDNN_INSTALL_PREFIX=${3:-/usr/local}

# SHA-256 of the source archive: update it together with the oneDNN version.
ONEDNN_SHA256=ddbc26c75978c5e864050f699dbefbf5bff9c0b8d2af827845708e1376471f17

workdir=$(mktemp -d)
trap "rm -rf $workdir" EXIT

curl -fL -o "$workdir/onednn.tar.gz" https://github.com/${ONEDNN_REPO}/archive/refs/tags/v${ONEDNN_VERSION}.tar.gz
echo "$ONEDNN_SHA256  $workdir/onednn.tar.gz" | sha256sum -c -
tar xzf "$workdir/onednn.tar.gz" -C "$workdir"
cmake -S "$workdir/oneDNN-${ONEDNN_VERSION}" -B "$workdir/build" -DCMAKE_INSTALL_PREFIX="$ONEDNN_INSTALL_PREFIX" -DCMAKE_BUILD_TYPE=Release -DONEDNN_LIBRARY_TYPE=STATIC -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF -DONEDNN_ENABLE_WORKLOAD=INFERENCE -DONEDNN_ENABLE_PRIMITIVE="CONVOLUTION;REORDER" -DONEDNN_BUILD_GRAPH=OFF
cmake --build "$workdir/build" -j "$(nproc)" --target install
