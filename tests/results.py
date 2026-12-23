"""The arguments of an operation for the client and the checks of what it returns."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import polars as pl

from tests.generic_oracle import read_intervals, reference
from tests.support.checksum import checksum_rows, format_checksum
from tests.support.ops import OUTPUT_COLUMNS, UNARY_OPS, describe_diff, row_multiset


def op_args(op: str, left: Path, right: Path, *extra: str) -> list[str]:
    args = ["--op", op, "--left", str(left)]
    return [*args, *extra] if op in UNARY_OPS else [*args, "--right", str(right), *extra]


def expected(op: str, left: Path, right: Path) -> Counter:
    """The result of polars-bio on the same files."""
    return row_multiset(op, reference(op, read_intervals(left), None if op in UNARY_OPS else read_intervals(right)))


def report(r: subprocess.CompletedProcess) -> dict:
    assert r.returncode == 0, f"exit code {r.returncode}\nstderr:\n{r.stderr[-3000:]}"
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 1, f"stdout must be one JSON line, got:\n{r.stdout}"
    return json.loads(lines[0])


def check_rows(op: str, got: dict, df: pl.DataFrame, want: Counter) -> None:
    """The rows `df` of the result are those of polars-bio and those the client reports."""
    assert tuple(df.columns) == OUTPUT_COLUMNS[op]
    actual = row_multiset(op, df)
    assert actual == want, f"{op}: mismatch with polars-bio - {describe_diff(want, actual)}"
    assert got["rows"] == df.height


def check_full(op: str, r: subprocess.CompletedProcess, out: Path, want: Counter) -> dict:
    got = report(r)
    check_rows(op, got, pl.read_parquet(out), want)
    assert got["checksum"] == format_checksum(checksum_rows(op, want.elements()))
    return got
