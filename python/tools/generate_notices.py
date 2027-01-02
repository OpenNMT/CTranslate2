"""Collect notices for the native build shared by the cibuildwheel jobs."""

import argparse
import configparser
import hashlib
import os
import re
import subprocess
import sys

from pathlib import Path

NOTICES = Path("python/THIRD_PARTY_NOTICES.txt")


def upstream(path):
    url = "https://raw.githubusercontent.com/" + path
    text = subprocess.check_output(
        ["curl", "-fsSL", "--retry", "3", url], encoding="utf-8"
    )
    if "copyright" not in text.lower():
        raise ValueError(f"Missing license text at {url}")
    return text


def openmp_license(path):
    # The generic LLVM license lacks the OpenMP-specific Intel terms.
    if path.is_file():
        text = read(path)
        if "LLVM Exceptions" in text and "1997-2019 Intel Corporation" in text:
            return text
    return upstream("llvm/llvm-project/llvmorg-21.1.0/openmp/LICENSE.TXT")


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
    # topk credits both FasterTransformer and Marian.
    end = source.index("*/", start)
    if op == "topk":
        end = source.index("*/", end + 2)
    return source[start : end + 2]


def submodule_revision(status, path):
    for line in status.splitlines():
        if not line.strip():
            continue
        sha, module, *_ = line.split()
        if module == path and not sha.startswith(("-", "U")):
            return sha.lstrip("+")
    raise ValueError(f"Missing, uninitialized or conflicted submodule: {path}")


def is_intel_manifest(path):
    return re.fullmatch(r"redist[^.]*(\.txt)?", path.name, re.I) and path.is_file()


def generate(
    build,
    oneapi=None,
    rocm=None,
    cudnn=None,
    cudnn_root=None,
    nccl=None,
    oneapi_toolkit=None,
):
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", read(build / "CMakeCache.txt"), re.M))
    entries = []
    notices = []

    def add(name, *lines):
        entries.append(name)
        notices.append("\n".join((name, *lines)).strip())

    # manylinux receives the checkout without its Git metadata.
    recorded = Path("python/submodules.txt")
    command = ["git", "submodule", "status", "--recursive"]
    status = (
        read(recorded)
        if recorded.exists()
        else subprocess.check_output(command, text=True)
    )
    modules = configparser.ConfigParser()
    modules.read([".gitmodules", "third_party/ruy/.gitmodules"])

    def module(path, name=None, license_file="LICENSE"):
        name = name or path
        path = "third_party/" + path
        revision = submodule_revision(status, path)
        key = "cpuinfo" if name == "cpuinfo" else path
        repo = modules[f'submodule "{key}"']["url"].split(".git")[0]
        url = f"{repo}/tree/{revision}"
        add(f"{name} {revision}", url, read(Path(path) / license_file))

    module("spdlog")
    fmt = Path("third_party/spdlog/include/spdlog/fmt/bundled")
    version = match(fmt / "core.h", r"FMT_VERSION (\d+)")
    add(f"fmt (FMT_VERSION {version})", read(fmt / "format.h").split("*/", 1)[0] + "*/")

    pybind = match("python/pyproject.toml", r"pybind11==([\d.]+)")
    add(f"pybind11 {pybind} (BSD-3-Clause)", "@PYBIND11_LICENSE@")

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

    # Include the shared PyTorch license once, retaining both CUDA source links.
    pytorch = kernel_notice("layer_norm")
    name = "Adapted PyTorch CPU code (vec.h, vec_avx.h, parallel.h)"
    if rocm or cache.get("WITH_CUDA") == "ON":
        name += " and layer_norm, softmax kernels"
        add(name, kernel_notice("softmax").splitlines()[0], pytorch)
        add(
            "Adapted FasterTransformer and MarianNMT topk kernels",
            kernel_notice("topk"),
        )
    else:
        add(name, pytorch[pytorch.index("/*") :])
    add(
        "Adapted oneDNN bfloat16 (Apache-2.0)",
        "Copyright 2019-2021 Intel Corporation",
        "https://github.com/oneapi-src/oneDNN/blob/v3.0.1/src/common/bfloat16.hpp",
    )

    if cache.get("WITH_RUY") == "ON":
        module("ruy")
        module("ruy/third_party/cpuinfo", "cpuinfo")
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
        name = f"OpenBLAS {version} ({linkage}, BSD-3-Clause)"
        add(name, read(build / "OpenBLAS-LICENSE"))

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
            "end-user-license-agreement.html",
        )
        root = oneapi_toolkit.parent if oneapi_toolkit else include.parents[2]
        manifests = []
        for component in components:
            for path in sorted((root / component / "latest").rglob("*")):
                if oneapi_toolkit and is_intel_manifest(path):
                    manifests.append(path)
                elif path.is_file() and re.fullmatch(
                    r"(license|redist[^.]*|third.party[^.]*)(\.txt)?", path.name, re.I
                ):
                    notices.append(f"{path.relative_to(root)}\n{read(path)}")

        if oneapi_toolkit:
            # The Windows runtime comes from a versioned, shared toolkit tree.
            for directory in (oneapi_toolkit, root / "licensing", root / "licenses"):
                manifests.extend(
                    p for p in directory.rglob("*") if is_intel_manifest(p)
                )
            manifests.extend(p for p in root.iterdir() if is_intel_manifest(p))
            label = "Intel redistributable-file list"
            if not manifests:
                notices.append(
                    f"{label}: no redist.txt, redist-rt.txt or similar file found "
                    "in the searched oneAPI directories."
                )
            for path in sorted(manifests):
                relative = path.relative_to(root).as_posix()
                notices.append(f"{label}: {relative}\n{read(path)}")

    if cache.get("WITH_DNNL") == "ON":
        header = Path(cache["DNNL_INCLUDE_DIR"]) / "oneapi/dnnl/dnnl_version.h"
        version = ".".join(
            match(header, rf"DNNL_VERSION_{part}\s+(\d+)")
            for part in ("MAJOR", "MINOR", "PATCH")
        )
        name = f"oneDNN {version} (static, Apache-2.0)"
        prefix = Path(cache["DNNL_INCLUDE_DIR"]).parent
        docs = prefix / "share/doc/dnnl"
        if not docs.is_dir():  # oneDNN BUNDLE installation
            docs = prefix
        add(name, read(docs / "LICENSE"), read(docs / "THIRD-PARTY-PROGRAMS"))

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
        module("cpu_features")
        for name in ("avx_mathfun.h", "avx512_mathfun.h"):
            add(name, read("third_party/" + name).split("#include")[0])

        add(
            "SIMD_Utils (avx512_mathfun.h)",
            upstream(
                "JishinMaster/simd_utils/b3f3e45d9fa6356fd1eb5071d361c92c864182f2/LICENSE"
            ),
        )

    if sys.platform == "darwin" and cache.get("OPENMP_RUNTIME") != "NONE":
        prefix = Path(cache["OpenMP_omp_LIBRARY"]).parents[1]
        add(
            "LLVM OpenMP headers (Homebrew libomp)",
            openmp_license(prefix / "LICENSE.TXT"),
        )
    elif sys.platform == "linux" and rocm:
        doc = Path(os.environ["ROCM_PATH"]) / "share/doc/rocm-llvm/LICENSE.TXT"
        add(f"LLVM OpenMP (libomp.so, ROCm {rocm})", openmp_license(doc))
    elif sys.platform == "linux":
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
        module("thrust", "NVIDIA CCCL (Thrust, CUB, libcu++)")
        version = cmake("CUDACompiler", "CMAKE_CUDA_COMPILER_VERSION")
        add(
            f"NVIDIA CUDA runtime (static, toolkit compiler {version})",
            "https://docs.nvidia.com/cuda/eula/index.html",
        )
        if cache.get("WITH_TENSOR_PARALLEL") == "ON":
            add("Open MPI headers", read(build / "OpenMPI-LICENSE"))
            if not nccl:
                raise ValueError("--nccl is required for tensor parallel builds")
            license_file = Path("/usr/share/doc/libnccl-devel/LICENSE.txt")
            # Minimal container images may skip RPM documentation.
            add(
                f"NVIDIA NCCL {nccl} headers",
                read(license_file)
                if license_file.is_file()
                else upstream(f"NVIDIA/nccl/v{nccl}-1/LICENSE.txt"),
            )
        if cache.get("WITH_FLASH_ATTN") == "ON":
            module("cutlass", "NVIDIA CUTLASS", "LICENSE.txt")
            add(
                "FlashAttention-2 kernels",
                "Copyright (c) 2023-2024, Tri Dao.",
                upstream("Dao-AILab/flash-attention/v2.5.8/LICENSE"),
            )
    if cudnn:
        add(f"NVIDIA cuDNN {cudnn} (cudnn64_9.dll)", read(cudnn_root / "LICENSE"))

    for dll in sorted(Path("python/ctranslate2").glob("*.dll")):
        if dll.name != "ctranslate2.dll":
            digest = hashlib.sha256(dll.read_bytes()).hexdigest()
            entries.append(f"{dll.name} SHA-256 {digest}")

    summary = "\n".join(entries)
    return "\n\n".join(["Third-party components", summary, *notices]) + "\n"


def finish_notices():
    # cibuildwheel installs pybind11 per Python version, after the native build.
    from importlib.metadata import distribution

    pybind = distribution("pybind11")
    license_file = next(p for p in pybind.files if p.name == "LICENSE")
    text = read(NOTICES.with_suffix(".in"))
    if f"pybind11 {pybind.version} " not in text:
        raise ValueError("Installed pybind11 does not match pyproject.toml")
    license_text = license_file.read_text(encoding="utf-8").rstrip()
    text = text.replace("@PYBIND11_LICENSE@", license_text)
    NOTICES.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path, nargs="?")
    parser.add_argument("--oneapi")
    parser.add_argument("--oneapi-toolkit", type=Path)
    parser.add_argument("--rocm")
    parser.add_argument("--nccl")
    parser.add_argument("--cudnn")
    parser.add_argument("--cudnn-root", type=Path)
    args = parser.parse_args()
    if args.build:
        NOTICES.with_suffix(".in").write_text(generate(**vars(args)), encoding="utf-8")
    else:
        finish_notices()
