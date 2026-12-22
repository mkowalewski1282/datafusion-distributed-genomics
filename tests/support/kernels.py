"""The revision of genomics-interval-kernels pinned in Cargo.lock."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent


def locked_kernels_rev() -> str:
    lock = (REPO / "Cargo.lock").read_text()
    pattern = (
        r'name = "genomics-interval-kernels"\nversion = "[^"]+"\n'
        r'source = "git\+https://github\.com/mkowalewski1282/genomics-interval-kernels\?rev=([0-9a-f]{40})#([0-9a-f]{40})"'
    )
    found = re.search(pattern, lock)
    assert found, "genomics-interval-kernels is not a git dependency with a pinned rev in Cargo.lock"
    assert found.group(1) == found.group(2), found.group(0)
    return found.group(2)
