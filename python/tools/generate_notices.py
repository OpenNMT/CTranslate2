"""Collect notices for the native build shared by the cibuildwheel jobs."""

import argparse
import configparser
import hashlib
import re
import subprocess
import sys

from pathlib import Path

LICENSES = Path(__file__).parent / "licenses"


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Some Intel license files use Windows encoding.
        return Path(path).read_text(encoding="cp1252")


def match(path, pattern):
    result = re.search(pattern, read(path))
    if not result:
        raise ValueError(f"Could not find {pattern} in {path}")
    return result.group(1)


def kernel_notice(op):
    source = read(f"src/ops/{op}_gpu.cu")
    start = source.index("// https://github.com/")
    # topk has two consecutive license blocks (FasterTransformer and Marian).
    end = source.index("*/", start) + 2
    if op == "topk":
        end = source.index("*/", end) + 2
    return source[start:end]


def submodule_revisions():
    # Record revisions on the runner, before copying sources into manylinux.
    submodules = Path("python/submodules.txt")
    if submodules.exists():
        status = read(submodules)
    else:
        command = ["git", "submodule", "status", "--recursive"]
        status = subprocess.check_output(command, text=True)
    revisions = {}
    for line in status.splitlines():
        if line.strip():
            sha, path, *_ = line.split()
            revisions[path] = sha.lstrip("+")
    return revisions


def generate(build, oneapi=None, rocm=None, cudnn=None, cudnn_root=None):
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", read(build / "CMakeCache.txt"), re.M))
    entries = []
    notices = []

    def add(name, *lines):
        entries.append(name)
        notices.append("\n".join((name, *lines)).strip())

    revisions = submodule_revisions()
    modules = configparser.ConfigParser()
    modules.read([".gitmodules", "third_party/ruy/.gitmodules"])

    def module(name, path, license_file="LICENSE"):
        path = "third_party/" + path
        revision = revisions[path]
        if revision.startswith(("-", "U")):
            raise ValueError(f"Uninitialized or conflicted submodule: {path}")
        key = "cpuinfo" if name == "cpuinfo" else path
        repo = modules[f'submodule "{key}"']["url"].split(".git")[0]
        url = f"{repo}/tree/{revision}"
        add(f"{name} {revision}", url, read(Path(path) / license_file))

    module("spdlog", "spdlog")
    fmt = Path("third_party/spdlog/include/spdlog/fmt/bundled")
    version = match(fmt / "core.h", r"FMT_VERSION (\d+)")
    add(f"fmt (FMT_VERSION {version})", read(fmt / "format.h").split("*/", 1)[0] + "*/")
    pybind = match("python/pyproject.toml", r"pybind11==([\d.]+)")
    url = f"https://github.com/pybind/pybind11/blob/v{pybind}"
    add(
        f"pybind11 {pybind} (BSD-3-Clause)",
        f"{url}/LICENSE",
        read(LICENSES / f"pybind11-{pybind}.txt"),
    )

    pool = "third_party/BS_thread_pool.hpp"
    json = "include/nlohmann/json.hpp"
    half = "include/half_float/half.hpp"
    pool_version = match(pool, r"@version ([\d.]+)")
    json_version = match(json, r"version ([\d.]+)")
    half_version = match(half, r"Version ([\d.]+)")
    add(
        f"BS::thread_pool {pool_version}, nlohmann/json {json_version}, half {half_version} (MIT)",
        match(pool, r"@copyright (.*)"),
        match(json, r"SPDX-FileCopyrightText: (.*)"),
        read(half).split("// Version")[0],
    )

    # The CPU adaptations share the license embedded in the CUDA source.
    pytorch = kernel_notice("layer_norm")
    add(
        "Adapted PyTorch CPU code (vec.h, vec_avx.h, parallel.h)",
        pytorch[pytorch.index("/*") :],
    )
    add(
        "oneDNN bfloat16 adaptation (Apache-2.0)",
        "Copyright 2019-2021 Intel Corporation",
        "https://github.com/oneapi-src/oneDNN/blob/v3.0.1/src/common/bfloat16.hpp",
    )

    if cache.get("WITH_RUY") == "ON":
        module("ruy", "ruy")
        module("cpuinfo", "ruy/third_party/cpuinfo")
    if cache.get("WITH_MPS") == "ON":
        add(
            "Apple MLX Steel adaptations",
            "Copyright (c) 2023-2024 Apple Inc. Apache-2.0\n"
            "https://github.com/ml-explore/mlx/blob/main/LICENSE",
        )
    if cache.get("WITH_OPENBLAS") == "ON":
        header = Path(cache["OPENBLAS_INCLUDE_DIR"]) / "openblas_config.h"
        version = match(header, r'OPENBLAS_VERSION\s+"\s*OpenBLAS ([\d.]+)')
        linkage = "static" if cache["OPENBLAS_LIBRARY"].endswith(".a") else "shared"
        if sys.platform == "win32":
            linkage = "openblas.dll"
        url = f"https://github.com/OpenMathLib/OpenBLAS/blob/v{version}/LICENSE"
        add(
            f"OpenBLAS {version} ({linkage}, BSD-3-Clause)",
            url,
            read(build / "OpenBLAS-LICENSE"),
        )

    if cache.get("WITH_MKL") == "ON":
        include = Path(cache["MKL_INCLUDE_DIR"])
        version = match(include / "mkl_version.h", r"INTEL_MKL_VERSION\s+(\d+)")
        source = oneapi
        if not source:
            library = Path(cache["MKL_CORE_LIBRARY"]).resolve()
            source = subprocess.check_output(["rpm", "-qf", library], text=True).strip()
        intel = f"Intel oneMKL (static, INTEL_MKL_VERSION {version})"
        components = ["mkl"]
        if cache["OPENMP_RUNTIME"] == "INTEL":
            components.append("compiler")
            lib = "libiomp5md.dll" if sys.platform == "win32" else "libiomp5.dylib"
            intel += f", Intel OpenMP ({lib}) from {Path(source).name}"
        add(
            intel,
            f"Intel oneAPI source: {source}\n"
            "https://www.intel.com/content/www/us/en/developer/articles/license/"
            "end-user-license-agreement.html\n"
            "Redistribution references: see the toolkit's component documentation "
            "(redist.txt or equivalent) and third-party notices.",
        )
        root = include.parents[2]
        for component in components:
            for path in sorted((root / component / "latest").rglob("*")):
                if path.is_file() and re.fullmatch(
                    r"(license|redist[^.]*|third.party[^.]*)(\.txt)?", path.name, re.I
                ):
                    notices.append(f"{path.relative_to(root)}\n{read(path)}")

    if cache.get("WITH_DNNL") == "ON":
        header = Path(cache["DNNL_INCLUDE_DIR"]) / "oneapi/dnnl/dnnl_version.h"
        version = ".".join(
            match(header, rf"DNNL_VERSION_{part}\s+(\d+)")
            for part in ("MAJOR", "MINOR", "PATCH")
        )
        url = f"https://github.com/uxlfoundation/oneDNN/blob/v{version}"
        name = f"oneDNN {version} (static, Apache-2.0)"
        prefix = Path(cache["DNNL_INCLUDE_DIR"]).parent
        docs = prefix / "share/doc/dnnl"
        if not docs.is_dir():  # oneDNN BUNDLE installation
            docs = prefix
        add(
            name,
            f"{url}/LICENSE",
            read(docs / "LICENSE"),
            f"{url}/THIRD-PARTY-PROGRAMS",
            read(docs / "THIRD-PARTY-PROGRAMS"),
        )

    def cmake(file, key):
        path = next(build.glob(f"CMakeFiles/*/CMake{file}.cmake"))
        return match(path, rf'{key} "([^"]+)"')

    arch = cache.get("CMAKE_OSX_ARCHITECTURES") or cmake(
        "System", "CMAKE_SYSTEM_PROCESSOR"
    )
    if arch.lower() in ("arm64", "aarch64"):
        # cpu_features and ruy already include the Apache 2.0 text on other builds.
        if cache.get("WITH_RUY") != "ON" and cache.get("WITH_DNNL") != "ON":
            add("Apache License 2.0", read("third_party/cpu_features/LICENSE"))
        add("NEON mathfun", read("third_party/neon_mathfun.h").split("#include")[0])
    else:
        module("cpu_features", "cpu_features")
        for name in ("avx_mathfun.h", "avx512_mathfun.h"):
            add(name, read("third_party/" + name).split("#include")[0])

        add(
            "SIMD_Utils (avx512_mathfun.h)",
            "https://github.com/JishinMaster/simd_utils",
            read(LICENSES / "simd_utils.txt"),
        )

    if sys.platform == "darwin" and cache.get("OPENMP_RUNTIME") != "NONE":
        add("LLVM OpenMP headers (Homebrew libomp)", read(LICENSES / "llvm-openmp.txt"))
    if sys.platform == "linux":
        if rocm:
            add(
                f"LLVM OpenMP (libomp.so, ROCm {rocm})",
                read(LICENSES / "llvm-openmp.txt"),
            )
        else:
            version = cmake("CXXCompiler", "CMAKE_CXX_COMPILER_VERSION")
            add(
                f"GNU OpenMP (GCC {version}, libgomp.so)",
                "GPLv3 with GCC Runtime Library Exception\n"
                "https://gcc.gnu.org/onlinedocs/libgomp/Copying.html\n"
                "https://www.gnu.org/licenses/gcc-exception-3.1.html",
            )
    if rocm:
        add(
            f"ROCm {rocm} (HIP, hipCUB, rocPRIM, rocThrust headers)",
            "https://rocm.docs.amd.com/en/latest/about/license.html",
        )
    if cache.get("WITH_CUDA") == "ON":
        module("NVIDIA CCCL (Thrust, CUB, libcu++)", "thrust")
        version = cmake("CUDACompiler", "CMAKE_CUDA_COMPILER_VERSION")
        add(
            f"NVIDIA CUDA runtime (static, toolkit compiler {version})",
            "https://docs.nvidia.com/cuda/eula/index.html",
        )
        if cache.get("WITH_TENSOR_PARALLEL") == "ON":
            add("Open MPI headers", read(build / "OpenMPI-LICENSE"))
            add(
                "NVIDIA NCCL headers",
                "https://github.com/NVIDIA/nccl/blob/v2.26.2-1/LICENSE.txt",
                read(LICENSES / "nccl-2.26.2.txt"),
            )
        if cache.get("WITH_FLASH_ATTN") == "ON":
            module("NVIDIA CUTLASS", "cutlass", "LICENSE.txt")
            add(
                "FlashAttention-2 kernels",
                "https://github.com/Dao-AILab/flash-attention",
                "Copyright (c) 2023-2024, Tri Dao.",
                read(LICENSES / "flash-attention.txt"),
            )
    if cudnn:
        add(f"NVIDIA cuDNN {cudnn} (cudnn64_9.dll)", read(cudnn_root / "LICENSE"))
    if rocm or cache.get("WITH_CUDA") == "ON":
        for op, project in (
            ("layer_norm", "PyTorch"),
            ("softmax", "PyTorch"),
            ("topk", "FasterTransformer and MarianNMT"),
        ):
            add(f"Adapted {project} {op} kernels", kernel_notice(op))

    for dll in sorted(Path("python/ctranslate2").glob("*.dll")):
        if dll.name != "ctranslate2.dll":
            digest = hashlib.sha256(dll.read_bytes()).hexdigest()
            entries.append(f"{dll.name} SHA-256 {digest}")

    summary = "\n".join(entries)
    return "\n\n".join(["Third-party components", summary, *notices]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--oneapi")
    parser.add_argument("--rocm")
    parser.add_argument("--cudnn")
    parser.add_argument("--cudnn-root", type=Path)
    text = generate(**vars(parser.parse_args()))
    Path("python/THIRD_PARTY_NOTICES.txt").write_text(text, encoding="utf-8")
