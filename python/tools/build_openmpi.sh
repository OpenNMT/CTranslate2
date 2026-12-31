#! /bin/bash
set -eux

OPENMPI_VERSION=${1:?Open MPI version required (e.g. 4.1.6)}
major_minor=${OPENMPI_VERSION%.*}

# SHA-256 of the source archive: update it together with the Open MPI version.
OPENMPI_SHA256=f740994485516deb63b5311af122c265179f5328a0d857a567b85db00b11e415

workdir=$(mktemp -d)
trap "rm -rf $workdir" EXIT

curl -fL -o "$workdir/openmpi.tar.bz2" https://download.open-mpi.org/release/open-mpi/v${major_minor}/openmpi-${OPENMPI_VERSION}.tar.bz2
echo "$OPENMPI_SHA256  $workdir/openmpi.tar.bz2" | sha256sum -c -
tar xjf "$workdir/openmpi.tar.bz2" -C "$workdir"
cd "$workdir/openmpi-${OPENMPI_VERSION}"
./configure
make -j"$(nproc)" install
