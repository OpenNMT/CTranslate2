"""Regression checks for cases not covered by the installed wheel jobs."""

import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from generate_notices import openmp_license, submodule_revision


class WheelNoticesTest(unittest.TestCase):
    def test_submodules(self):
        status = "\n-123 unused\n+abc spdlog (tag)\n"
        self.assertEqual(submodule_revision(status, "spdlog"), "abc")
        for prefix in ("-", "U"):
            with self.assertRaisesRegex(ValueError, "spdlog"):
                submodule_revision(f"{prefix}abc spdlog", "spdlog")

    @patch("generate_notices.upstream", return_value="upstream license")
    def test_openmp_license(self, upstream):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "LICENSE.TXT"
            path.write_text("LLVM Exceptions")
            self.assertEqual(openmp_license(path), "upstream license")
            path.write_text(
                "LLVM Exceptions, Copyright (c) 1997-2019 Intel Corporation"
            )
            self.assertEqual(openmp_license(path), path.read_text())
        upstream.assert_called_once()


if __name__ == "__main__":
    unittest.main()
