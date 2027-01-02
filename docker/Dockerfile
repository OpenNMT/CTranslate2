FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS builder

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3-dev \
        python3-pip \
        wget \
        && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /root

ENV ONEAPI_VERSION=2025.3
RUN wget -q https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB && \
    apt-key add *.PUB && \
    rm *.PUB && \
    echo "deb https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneAPI.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        intel-oneapi-mkl-devel-$ONEAPI_VERSION \
        && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip --no-cache-dir install cmake==3.24.*

ENV ONEDNN_VERSION=3.5.3
ENV ONEDNN_SHA256=ddbc26c75978c5e864050f699dbefbf5bff9c0b8d2af827845708e1376471f17
RUN wget -q https://github.com/oneapi-src/oneDNN/archive/refs/tags/v${ONEDNN_VERSION}.tar.gz && \
    echo "${ONEDNN_SHA256}  v${ONEDNN_VERSION}.tar.gz" | sha256sum -c - && \
    tar xf "v${ONEDNN_VERSION}.tar.gz" && \
    rm "v${ONEDNN_VERSION}.tar.gz" && \
    cd "oneDNN-${ONEDNN_VERSION}" && \
    cmake -DCMAKE_BUILD_TYPE=Release -DONEDNN_LIBRARY_TYPE=STATIC -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF -DONEDNN_ENABLE_WORKLOAD=INFERENCE -DONEDNN_ENABLE_PRIMITIVE="CONVOLUTION;REORDER" -DONEDNN_BUILD_GRAPH=OFF . && \
    make -j$(nproc) install && \
    cd .. && \
    rm -r "oneDNN-${ONEDNN_VERSION}"

ENV OPENMPI_VERSION=4.1.6
ENV OPENMPI_SHA256=f740994485516deb63b5311af122c265179f5328a0d857a567b85db00b11e415
RUN wget -q https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-${OPENMPI_VERSION}.tar.bz2 && \
    echo "${OPENMPI_SHA256}  openmpi-${OPENMPI_VERSION}.tar.bz2" | sha256sum -c - && \
    tar xf "openmpi-${OPENMPI_VERSION}.tar.bz2" && \
    rm "openmpi-${OPENMPI_VERSION}.tar.bz2" && \
    cd "openmpi-${OPENMPI_VERSION}" && \
    ./configure && \
    make -j$(nproc) install && \
    cd .. && \
    rm -r "openmpi-${OPENMPI_VERSION}"

COPY third_party third_party
COPY cli cli
COPY include include
COPY src src
COPY cmake cmake
COPY python python
COPY CMakeLists.txt .

ARG CXX_FLAGS
ENV CXX_FLAGS=${CXX_FLAGS:-"-msse4.1"}
ARG CMAKE_CUDA_FLAGS
ENV CMAKE_CUDA_FLAGS=${CMAKE_CUDA_FLAGS:-"-Xfatbin=-compress-all"}
ARG CMAKE_CUDA_ARCHITECTURES="53-real;60-real;61-real;70-real;75-real;80-real;86;100-real;120-real"
ENV CTRANSLATE2_ROOT=/opt/ctranslate2
ENV LD_LIBRARY_PATH=/usr/local/lib/:${LD_LIBRARY_PATH}

RUN mkdir build_tmp && \
    cd build_tmp && \
    cmake -DCMAKE_INSTALL_PREFIX=${CTRANSLATE2_ROOT} \
          -DWITH_CUDA=ON -DWITH_CUDNN=ON -DWITH_MKL=ON -DWITH_DNNL=ON -DOPENMP_RUNTIME=COMP \
          -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" \
          -DCMAKE_CUDA_FLAGS="${CMAKE_CUDA_FLAGS}" \
          -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" -DWITH_TENSOR_PARALLEL=ON .. && \
    VERBOSE=1 make -j$(nproc) install

ENV LANG=en_US.UTF-8
COPY README.md .

RUN cd python && \
    python3 -m pip --no-cache-dir install -r install_requirements.txt && \
    python3 setup.py bdist_wheel --dist-dir $CTRANSLATE2_ROOT

FROM nvidia/cuda:12.8.1-base-ubuntu22.04

# We remove the cuda-compat package because it conflicts with the CUDA Enhanced Compatibility.
# See e.g. https://github.com/NVIDIA/nvidia-docker/issues/1515
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libcublas-12-8=12.8.4.1-1 \
        libcudnn9-cuda-12=9.10.2.21-1 \
        libnccl2=2.26.2-1+cuda12.8 \
        libopenmpi3=4.1.2-2ubuntu1 \
        openmpi-bin \
        libgomp1 \
        python3-pip \
        && \
    apt-get purge -y cuda-compat-12-8 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV CTRANSLATE2_ROOT=/opt/ctranslate2
ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CTRANSLATE2_ROOT/lib

COPY --from=builder $CTRANSLATE2_ROOT $CTRANSLATE2_ROOT
RUN python3 -m pip --no-cache-dir install $CTRANSLATE2_ROOT/*.whl && \
    rm $CTRANSLATE2_ROOT/*.whl

ENTRYPOINT ["/opt/ctranslate2/bin/ct2-translator"]
