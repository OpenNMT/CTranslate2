"""Run from the repository root with recursive submodules checked out."""

import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from check_wheel_notices import check_notices
from generate_notices import generate, kernel_notice, submodule_revisions


class WheelNoticesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name)
        cmake = self.build / "CMakeFiles/3.24"
        cmake.mkdir(parents=True)
        for file, key, value in (
            ("System", "SYSTEM_PROCESSOR", "x86_64"),
            ("CXXCompiler", "CXX_COMPILER_VERSION", "14"),
            ("CUDACompiler", "CUDA_COMPILER_VERSION", "12.8"),
        ):
            (cmake / f"CMake{file}.cmake").write_text(f'set(CMAKE_{key} "{value}")')

    def notices(self, **options):
        (self.build / "CMakeCache.txt").write_text(
            "".join(f"{key}:STRING={value}\n" for key, value in options.items())
        )
        return generate(self.build)

    def test_cpu(self):
        text = self.notices()
        self.assertIn("Wenzel Jakob", text)
        self.assertIn("From PyTorch:", text)
        self.assertIn("oneDNN bfloat16", text)
        self.assertIn("Copyright (c) 2019, JishinMaster", text)
        self.assertNotIn("FlashAttention-2", text)
        self.assertNotIn("Open MPI headers", text)

    def test_submodules(self):
        status = "\n+abc third_party/spdlog (tag)\n def third_party/cpu_features\n"
        with patch("generate_notices.Path.exists", return_value=True), patch(
            "generate_notices.read", return_value=status
        ):
            self.assertEqual(submodule_revisions()["third_party/spdlog"], "abc")
        for prefix in ("-", "U"):
            with patch(
                "generate_notices.submodule_revisions",
                return_value={"third_party/spdlog": prefix + "abc"},
            ):
                with self.assertRaisesRegex(ValueError, "spdlog"):
                    self.notices()

    def test_library_licenses(self):
        include = self.build / "include"
        dnnl = include / "oneapi/dnnl"
        dnnl.mkdir(parents=True)
        (dnnl / "dnnl_version.h").write_text(
            "#define DNNL_VERSION_MAJOR 3\n#define DNNL_VERSION_MINOR 5\n"
            "#define DNNL_VERSION_PATCH 3"
        )
        (include / "openblas_config.h").write_text(
            '#define OPENBLAS_VERSION " OpenBLAS 0.3.34 "'
        )
        (self.build / "OpenBLAS-LICENSE").write_text("OpenBLAS license text")
        docs = self.build / "share/doc/dnnl"
        docs.mkdir(parents=True)
        (docs / "LICENSE").write_text("oneDNN license text")
        (docs / "THIRD-PARTY-PROGRAMS").write_text("Xbyak license text")
        text = self.notices(
            WITH_DNNL="ON",
            DNNL_INCLUDE_DIR=include,
            WITH_OPENBLAS="ON",
            OPENBLAS_INCLUDE_DIR=include,
            OPENBLAS_LIBRARY="libopenblas.a",
        )
        for name in ("OpenBLAS", "oneDNN", "Xbyak"):
            self.assertIn(f"{name} license text", text)

    def test_cuda(self):
        (self.build / "OpenMPI-LICENSE").write_text("MPI license text")
        text = self.notices(
            WITH_CUDA="ON", WITH_FLASH_ATTN="ON", WITH_TENSOR_PARALLEL="ON"
        )
        for marker in ("MPI license text", "NVIDIA NCCL", "NVIDIA CUTLASS", "Tri Dao"):
            self.assertIn(marker, text)

    @patch.object(sys, "platform", "darwin")
    def test_macos_target(self):
        text = self.notices(
            CMAKE_OSX_ARCHITECTURES="arm64",
            WITH_MPS="ON",
            OPENMP_RUNTIME="NONE",
            WITH_RUY="ON",
        )
        self.assertIn("NEON mathfun", text)
        self.assertIn("Apple MLX", text)
        self.assertIn("TERMS AND CONDITIONS FOR USE", text)
        self.assertNotIn("avx_mathfun", text)
        self.assertNotIn("LLVM OpenMP", text)
        self.assertIn("LLVM OpenMP headers", self.notices(OPENMP_RUNTIME="INTEL"))

    def test_kernel_comments(self):
        for op in ("topk", "layer_norm", "softmax"):
            source = Path(f"src/ops/{op}_gpu.cu").read_text()
            expected = kernel_notice(op)
            if op == "topk":
                self.assertIn("MIT License", expected)
            with patch("generate_notices.read", return_value=source + "\n/*unused*/"):
                self.assertEqual(kernel_notice(op), expected)

    def test_runtime_checks(self):
        notice = self.build / "THIRD_PARTY_NOTICES.txt"
        text = self.notices().replace("GNU OpenMP", "")
        for library, runtime in (
            ("ctranslate2.libs/libgomp-abcdef.so.1.0.0", "GNU OpenMP"),
            ("ctranslate2.libs/libomp.so.5", "LLVM OpenMP"),
            ("ctranslate2/.dylibs/libiomp5.dylib", "Intel OpenMP"),
        ):
            files = [notice, Path(library)]
            notice.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, runtime):
                check_notices(files)
            notice.write_text(text + runtime, encoding="utf-8")
            check_notices(files)


if __name__ == "__main__":
    unittest.main()
