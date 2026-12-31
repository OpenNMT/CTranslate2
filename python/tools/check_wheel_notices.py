"""Check the third-party notices in an installed CTranslate2 wheel."""

import hashlib
import re

from importlib.metadata import distribution


def check_notices(files):
    notice = next((p for p in files if p.name == "THIRD_PARTY_NOTICES.txt"), None)
    if notice is None:
        raise SystemExit("Missing THIRD_PARTY_NOTICES.txt in the installed wheel")

    text = notice.read_text(encoding="utf-8")
    for marker in ("spdlog", "Wenzel Jakob", "Adapted PyTorch CPU", "oneDNN bfloat16"):
        if marker not in text:
            raise SystemExit(f"Missing {marker} notice")

    for component, marker in (
        ("OpenBLAS", "The OpenBLAS Project"),
        ("oneDNN", "XByak"),
        ("avx512_mathfun.h", "Copyright (c) 2019, JishinMaster"),
        ("Apple MLX", "TERMS AND CONDITIONS FOR USE"),
    ):
        if f"\n{component}" in text and marker not in text:
            raise SystemExit(f"Missing {component} license text")

    runtimes = {
        "libgomp": "GNU OpenMP",
        "libomp": "LLVM OpenMP",
        "libiomp5": "Intel OpenMP",
    }
    for path in files:
        if ".so" in path.suffixes or path.suffix == ".dylib":
            # auditwheel may append a hash before the extension.
            runtime = runtimes.get(re.split(r"[-.]", path.name)[0])
            if runtime and runtime not in text:
                raise SystemExit(f"Missing {runtime} notice for {path.name}")
        if path.suffix == ".dll" and path.name != "ctranslate2.dll":
            digest = hashlib.sha256(path.read_binary()).hexdigest()
            if f"{path.name} SHA-256 {digest}" not in text:
                raise SystemExit(f"Missing or incorrect SHA-256 for {path.name}")


if __name__ == "__main__":
    check_notices(distribution("ctranslate2").files)
