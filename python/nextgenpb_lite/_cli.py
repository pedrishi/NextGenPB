"""CLI entry point for the bundled ngpb-lite executable."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def get_binary_path() -> Path:
    """Return the absolute path to the bundled ``ngpb-lite`` binary."""
    exe_name = "ngpb-lite.exe" if os.name == "nt" else "ngpb-lite"
    binary = Path(__file__).resolve().parent / "bin" / exe_name
    if not binary.is_file():
        raise FileNotFoundError(
            f"Bundled ngpb-lite binary not found at {binary}. "
            "Ensure nextgenpb-lite was built and installed properly."
        )
    return binary


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``ngpb-lite`` with the given CLI arguments."""
    args = list(sys.argv[1:] if argv is None else argv)
    binary = get_binary_path()
    result = subprocess.run([str(binary), *args], check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
