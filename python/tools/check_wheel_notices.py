"""Check the third-party notices in an installed CTranslate2 wheel."""

import hashlib

from importlib.metadata import distribution


def main():
    files = distribution("ctranslate2").files
    notice = next((p for p in files if p.name == "THIRD_PARTY_NOTICES.txt"), None)
    if notice is None:
        raise SystemExit("Missing THIRD_PARTY_NOTICES.txt in the installed wheel")

    text = notice.read_text(encoding="utf-8")
    if "spdlog" not in text:
        raise SystemExit("Missing spdlog notice")

    for path in files:
        if path.suffix == ".dll" and path.name != "ctranslate2.dll":
            digest = hashlib.sha256(path.read_binary()).hexdigest()
            if f"{path.name} SHA-256 {digest}" not in text:
                raise SystemExit(f"Missing or incorrect SHA-256 for {path.name}")


if __name__ == "__main__":
    main()
