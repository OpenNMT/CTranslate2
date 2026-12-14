import os
import platform
import sys

import numpy as np
import pytest

import ctranslate2


def get_data_dir():
    data_dir = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "..", "tests", "data"
    )

    # Verify that downloaded files are present.
    translit_model = os.path.join(data_dir, "models", "transliteration-aren-all")
    if not os.path.isdir(translit_model):
        pytest.skip("Data files are not available")

    return data_dir


def write_tokens(batch_tokens, path):
    with open(path, "w", encoding="utf-8") as f:
        for tokens in batch_tokens:
            f.write(" ".join(tokens))
            f.write("\n")


def array_equal(a, b):
    return a.dtype == b.dtype and np.array_equal(a, b)


skip_on_windows = pytest.mark.skipif(
    sys.platform == "win32", reason="Test case disabled on Windows"
)

only_on_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="Test case only running on Linux"
)

only_on_linux_and_intel = pytest.mark.skipif(
    sys.platform != "linux" or "Intel" not in platform.processor(),
    reason="Test case only running on Linux with Intel CPU",
)


def cpu_may_use_avx2_int8_kernels():
    """Returns True if the CPU INT8 GEMM may run on an AVX2 (not AVX-512) kernel.

    On x86 CPUs without AVX-512 (e.g. AMD EPYC 7763), oneDNN selects an AVX2
    INT8 kernel whose logits differ from the AVX-512 and MKL kernels by up to
    ~0.17 on the tiny random Gemma2 test model. Where the CPU features cannot
    be detected (non-Linux x86) we conservatively assume AVX2.
    """
    if platform.machine().lower() not in ("x86_64", "amd64", "i386", "i686", "x86"):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("flags"):
                        return "avx512f" not in line.split()
        except OSError:
            pass
    return True


require_cuda = pytest.mark.skipif(
    ctranslate2.get_cuda_device_count() == 0, reason="Test case requires a CUDA device"
)


def has_mps():
    if os.environ.get("CT2_TEST_MPS") != "1":
        return False
    # Asked for by name, as the MPS CI job does. A package without Metal has to fail
    # there: skipping would leave the job green with nothing run on the GPU.
    assert hasattr(ctranslate2, "get_mps_device_count")
    assert ctranslate2.get_mps_device_count() > 0
    return True


require_mps = pytest.mark.skipif(
    not has_mps(), reason="Test case requires CT2_TEST_MPS=1 and a Metal device"
)

on_available_devices = pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (["cuda"] if ctranslate2.get_cuda_device_count() > 0 else [])
    + (["mps"] if has_mps() else []),
)
