"""Regression checks for cases not covered by the installed wheel jobs."""

import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from check_wheel_notices import check_notices
from generate_notices import generate, kernel_notice, openmp_license, submodule_revision


class WheelNoticesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name)

    def test_submodules(self):
        status = "\n-123 unused\n+abc spdlog (tag)\n"
        self.assertEqual(submodule_revision(status, "spdlog"), "abc")
        for prefix in ("-", "U"):
            with self.assertRaisesRegex(ValueError, "spdlog"):
                submodule_revision(f"{prefix}abc spdlog", "spdlog")

    def test_kernel_comments(self):
        for op in ("topk", "layer_norm", "softmax"):
            source = Path(f"src/ops/{op}_gpu.cu").read_text()
            with patch("generate_notices.read", return_value=source + "\n/*unused*/"):
                notice = kernel_notice(op)
            self.assertNotIn("unused", notice)
        self.assertIn("MIT License", kernel_notice("topk"))

    @patch.object(sys, "platform", "darwin")
    def test_cross_compile(self):
        (self.build / "CMakeCache.txt").write_text(
            "CMAKE_OSX_ARCHITECTURES:STRING=arm64\nWITH_MPS:BOOL=ON\nOPENMP_RUNTIME:STRING=NONE\n"
        )
        text = generate(self.build)
        self.assertIn("NEON mathfun", text)
        self.assertIn("Apple MLX", text)
        self.assertNotIn("avx_mathfun", text)
        self.assertNotIn("LLVM OpenMP", text)

    @patch.object(sys, "platform", "win32")
    @patch("generate_notices.upstream", return_value="upstream license")
    def test_intel_manifests(self, upstream):
        root = self.build / "oneAPI"
        toolkit = root / "2025.3"
        include = root / "mkl/latest/include"
        include.mkdir(parents=True)
        (include / "mkl_version.h").write_text("#define INTEL_MKL_VERSION 20250300")
        (include.parent / "license.txt").write_text("MKL license")
        (self.build / "CMakeCache.txt").write_text(
            "WITH_MKL:BOOL=ON\nOPENMP_RUNTIME:STRING=INTEL\n"
            f"MKL_INCLUDE_DIR:PATH={include}\n"
        )
        cmake = self.build / "CMakeFiles/3.24"
        cmake.mkdir(parents=True)
        (cmake / "CMakeSystem.cmake").write_text('set(CMAKE_SYSTEM_PROCESSOR "x86_64")')
        old = root / "2024.2/redist.txt"
        old.parent.mkdir()
        old.write_text("old toolkit")
        toolkit.mkdir()
        (toolkit / "redist.dll").write_bytes(b"binary")
        text = generate(self.build, oneapi="installer.exe", oneapi_toolkit=toolkit)
        self.assertIn("no redist.txt", text)
        self.assertIn("end-user-license-agreement.html", text)
        self.assertIn("MKL license", text)
        self.assertNotIn("old toolkit", text)

        files = {
            "2025.3/share/doc/REDIST-RT.TXT": "libiomp5md.dll",
            "mkl/latest/redist.txt": "MKL files",
            "licensing/redist-base.txt": "toolkit files",
        }
        for name, contents in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        text = generate(self.build, oneapi="installer.exe", oneapi_toolkit=toolkit)
        self.assertNotIn("no redist.txt", text)
        for name, contents in files.items():
            self.assertEqual(text.count(f"{name}\n{contents}"), 1)

    @patch.object(sys, "platform", "win32")
    @patch("generate_notices.upstream", return_value="upstream license")
    def test_cuda(self, upstream):
        cmake = self.build / "CMakeFiles/3.24"
        cmake.mkdir(parents=True)
        (cmake / "CMakeSystem.cmake").write_text('set(CMAKE_SYSTEM_PROCESSOR "x86_64")')
        (cmake / "CMakeCUDACompiler.cmake").write_text(
            'set(CMAKE_CUDA_COMPILER_VERSION "12.8")'
        )
        (self.build / "CMakeCache.txt").write_text(
            "WITH_CUDA:BOOL=ON\nWITH_FLASH_ATTN:BOOL=ON\nWITH_TENSOR_PARALLEL:BOOL=ON\n"
        )
        (self.build / "OpenMPI-LICENSE").write_text("MPI license text")
        text = generate(self.build, nccl="2.26.2")
        for marker in (
            "MPI license text",
            "NVIDIA NCCL 2.26.2",
            "NVIDIA CUTLASS",
            "Tri Dao",
        ):
            self.assertIn(marker, text)

    @patch("generate_notices.upstream", return_value="upstream license")
    def test_openmp_license(self, upstream):
        path = self.build / "LICENSE.TXT"
        path.write_text("LLVM Exceptions")
        self.assertEqual(openmp_license(path), "upstream license")
        path.write_text("LLVM Exceptions, Copyright (c) 1997-2019 Intel Corporation")
        self.assertEqual(openmp_license(path), path.read_text())
        upstream.assert_called_once()

    def test_runtime_checks(self):
        notice = self.build / "THIRD_PARTY_NOTICES.txt"
        text = "spdlog Wenzel Jakob Adapted PyTorch CPU oneDNN bfloat16"
        for library, runtime in (
            ("libgomp-abcdef.so.1.0.0", "GNU OpenMP"),
            ("libomp.so.5", "LLVM OpenMP"),
            ("libiomp5.dylib", "Intel OpenMP"),
        ):
            files = [notice, Path(library)]
            notice.write_text(text)
            with self.assertRaisesRegex(SystemExit, runtime):
                check_notices(files)
            notice.write_text(text + runtime)
            check_notices(files)


if __name__ == "__main__":
    unittest.main()
