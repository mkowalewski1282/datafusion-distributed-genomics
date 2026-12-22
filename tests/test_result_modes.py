"""The result modes of the client: `full`, `count`, `checksum`, `parquet`, and its other uses."""

from __future__ import annotations

import json

import polars as pl
import pytest

from tests.cluster import client_env, run_client, start_cluster
from tests.results import check_rows, op_args, report
from tests.support.kernels import locked_kernels_rev
from tests.support.ops import OPS, UNARY_OPS

TASKS = 4


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    cluster = start_cluster(tmp_path_factory.mktemp("result_modes"), workers=2)
    yield cluster
    cluster.stop()


@pytest.fixture
def env(cluster, tmp_path):
    return client_env(cluster.urls, tmp_path / "index", tasks=TASKS)


@pytest.mark.parametrize("op", OPS)
def test_count_and_checksum_match_full(op, env, parquet_dirs):
    full = report(run_client(op_args(op, *parquet_dirs), env))
    count = report(run_client(op_args(op, *parquet_dirs, "--result-mode", "count"), env))
    checksum = report(run_client(op_args(op, *parquet_dirs, "--result-mode", "checksum"), env))
    assert count["rows"] == checksum["rows"] == full["rows"] > 0
    assert count["checksum"] is None
    assert checksum["checksum"] == full["checksum"]
    assert [r["extra"]["result_mode"] for r in (full, count, checksum)] == ["full", "count", "checksum"]
    assert checksum["extra"]["checksum_s"] == 0


@pytest.mark.parametrize("op", OPS)
def test_parquet_mode_writes_one_file_per_task(op, env, parquet_dirs, parquet_expected, tmp_path):
    """The last phase of merge is one task (in the client), so its result is one file."""
    out = tmp_path / "out"
    out.mkdir()
    got = report(run_client(op_args(op, *parquet_dirs, "--result-mode", "parquet", "--parquet-dir", str(out)), env))
    files = sorted(out.iterdir())
    assert len(files) == (1 if op in UNARY_OPS else TASKS), files
    assert all(f.suffix == ".parquet" for f in files)
    check_rows(op, got, pl.read_parquet(files), parquet_expected[op])
    assert got["checksum"] is None
    assert got["extra"]["result_mode"] == "parquet"
    assert got["extra"]["sync_s"] >= 0


@pytest.mark.parametrize("op", OPS)
def test_explain_analyze_shows_the_stages(op, env, parquet_dirs, tmp_path):
    plan = tmp_path / "plan.txt"
    r = run_client(op_args(op, *parquet_dirs, "--result-mode", "count", "--explain-analyze", str(plan)), env)
    assert r.returncode == 0, r.stderr
    text = plan.read_text()
    assert json.loads(r.stdout) == {"explain_bytes": len(text.encode())}
    assert f"NetworkCoalesceExec: output_partitions={TASKS}, input_tasks={TASKS}" in text, text
    node = "PartialMergeExec" if op in UNARY_OPS else "IndexedProbeExec"
    assert node in text and "output_rows=" in text, text


def test_checksum_of_a_file(env, parquet_dirs, tmp_path):
    out = tmp_path / "out.parquet"
    full = report(run_client(op_args("overlap", *parquet_dirs, "--output", str(out)), env))
    r = run_client(["--op", "overlap", "--checksum", str(out)], {})
    assert report(r) == {"rows": full["rows"], "checksum": full["checksum"]}


def test_version_info(env):
    info = report(run_client(["--version-info"], {}))
    assert info == {
        "datafusion_distributed": "5.0.0", "datafusion": "55.2.0", "compression": "none",
        "coitrees_variant": "avx", "kernels_source": f"git:{locked_kernels_rev()}",
    }


OVERLAP = ["--op", "overlap", "--left", "A", "--right", "B"]


@pytest.mark.parametrize(
    "args, extra_env, message",
    [
        ([], {}, "--op"),
        (["--op", "join", "--left", "A"], {}, "unknown operation: join"),
        (["--op", "overlap", "--left", "A"], {}, "requires --right"),
        (["--op", "merge", "--left", "A", "--right", "B"], {}, "single table"),
        (["--op", "merge", "--left", "A", "--cols", "contig,,pos_end"], {}, "empty column name"),
        (["--op", "merge", "--left", "A", "--left", "B"], {}, "repeated argument"),
        ([*OVERLAP, "--lef", "A"], {}, "unknown argument"),
        ([*OVERLAP, "--result-mode", "rows"], {}, "unknown result mode: rows"),
        ([*OVERLAP, "--result-mode", "stream-count"], {}, "stream"),
        ([*OVERLAP, "--result-mode", "count", "--output", "x.parquet"], {}, "cannot be combined with --output"),
        ([*OVERLAP, "--result-mode", "parquet"], {}, "--parquet-dir"),
        ([*OVERLAP, "--result-mode", "count", "--parquet-dir", "."], {}, "--parquet-dir"),
        ([*OVERLAP, "--result-mode", "parquet", "--parquet-dir", "NOT_EMPTY"], {}, "not empty"),
        ([*OVERLAP, "--explain-analyze", "p.txt", "--output", "x.parquet"], {}, "cannot be combined with --output"),
        (["--op", "overlap", "--checksum", "f.parquet", "--left", "A"], {}, "cannot be combined with --left"),
        (["--version-info", "--op", "overlap"], {}, "cannot be combined with --op"),
        (OVERLAP, {"DFD_WORKERS": ""}, "DFD_WORKERS"),
        (OVERLAP, {"DFD_WORKERS": "127.0.0.1:9001"}, "DFD_WORKERS"),
        (OVERLAP, {"BIO_TARGET_PARTITIONS": "1"}, "BIO_TARGET_PARTITIONS"),
        (OVERLAP, {"BIO_INDEX_MODE": "global"}, "BIO_INDEX_MODE"),
    ],
)
def test_bad_arguments_are_usage_errors(args, extra_env, message, env, tmp_path):
    not_empty = tmp_path / "not_empty"
    not_empty.mkdir()
    (not_empty / "old.parquet").write_bytes(b"")
    r = run_client([str(not_empty) if a == "NOT_EMPTY" else a for a in args], {**env, **extra_env})
    assert r.returncode == 2, f"exit code {r.returncode}, stderr: {r.stderr}"
    assert message in r.stderr and "usage" in r.stderr
    assert r.stdout == ""


def test_missing_data_is_reported(env, tmp_path):
    missing = tmp_path / "no_such_dir"
    r = run_client(["--op", "merge", "--left", str(missing), "--result-mode", "count"], env)
    assert r.returncode == 1, r.stderr
    assert str(missing) in r.stderr
    assert r.stdout == ""
