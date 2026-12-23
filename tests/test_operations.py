"""The five operations on worker processes: every row compared with polars-bio."""

from __future__ import annotations

import subprocess

import pytest

from tests.cluster import client_env, run_client, start_cluster
from tests.parquet_fixture import FIXTURE_A, FIXTURE_B, write_parts
from tests.results import check_full, expected, op_args, report
from tests.support.ops import OPS


@pytest.mark.parametrize("workers", [1, 2, 3])
@pytest.mark.parametrize("op", OPS)
def test_operation_matches_polars_bio(op, workers, clusters, parquet_dirs, parquet_expected, tmp_path):
    """One worker is the case P = 1 of the benchmark: two tasks on it."""
    out = tmp_path / "out.parquet"
    env = client_env(clusters(workers).urls, tmp_path / "index", tasks=max(workers, 2))
    r = run_client(op_args(op, *parquet_dirs, "--output", str(out)), env)
    got = check_full(op, r, out, parquet_expected[op])
    assert got["extra"]["result_mode"] == "full"


@pytest.mark.parametrize("op", OPS)
def test_parts_inside_files_and_row_groups(op, clusters, parquet_expected, tmp_path):
    """Files of 6 rows in row groups of 3, 5 tasks: the parts start and end inside row groups."""
    a = write_parts(FIXTURE_A, tmp_path / "a", n_files=2, row_group_size=3)
    b = write_parts(FIXTURE_B, tmp_path / "b", n_files=2, row_group_size=3)
    out = tmp_path / "out.parquet"
    r = run_client(op_args(op, a, b, "--output", str(out)), client_env(clusters(2).urls, tmp_path / "index", tasks=5))
    check_full(op, r, out, parquet_expected[op])


@pytest.mark.parametrize("op", OPS)
def test_more_tasks_than_rows(op, clusters, tmp_path):
    """A task without rows of the probe input returns its summary row like the others."""
    left = write_parts(FIXTURE_A[:3], tmp_path / "a")
    right = write_parts(FIXTURE_B[:2], tmp_path / "b")
    out = tmp_path / "out.parquet"
    env = client_env(clusters(2).urls, tmp_path / "index", tasks=4)
    want = expected(op, left, right)
    check_full(op, run_client(op_args(op, left, right, "--output", str(out)), env), out, want)
    count = report(run_client(op_args(op, left, right, "--result-mode", "count"), env))
    assert count["rows"] == want.total()


def test_empty_indexed_side(clusters, tmp_path):
    left = write_parts(FIXTURE_A, tmp_path / "a")
    right = write_parts([], tmp_path / "b", n_files=1)
    out = tmp_path / "out.parquet"
    r = run_client(op_args("overlap", left, right, "--output", str(out)), client_env(clusters(2).urls, tmp_path / "index"))
    check_full("overlap", r, out, expected("overlap", left, right))


@pytest.mark.parametrize("mode, side", [("local", "smaller"), ("shared", "right"), ("local", "right")])
def test_index_options(mode, side, clusters, parquet_dirs, parquet_expected, tmp_path):
    out = tmp_path / "out.parquet"
    env = client_env(clusters(2).urls, tmp_path / "index", BIO_INDEX_MODE=mode, BIO_OVERLAP_INDEX_SIDE=side)
    r = run_client(op_args("overlap", *parquet_dirs, "--output", str(out)), env)
    check_full("overlap", r, out, parquet_expected["overlap"])


def test_two_clients_share_the_workers(clusters, parquet_dirs, parquet_expected, tmp_path):
    """Two queries at the same time on the same workers: an index and a result of its own for each."""
    a, b = parquet_dirs
    cluster = clusters(2)
    want = {"ab": parquet_expected["overlap"], "ba": expected("coverage", b, a)}

    def start(name: str, round_: int) -> tuple[subprocess.Popen, object]:
        out = tmp_path / f"{name}{round_}.parquet"
        args = op_args("overlap", a, b) if name == "ab" else op_args("coverage", b, a)
        env = client_env(cluster.urls, tmp_path / "index", tasks=4)
        return run_client([*args, "--output", str(out)], env, wait=False), out

    for round_ in range(4):
        started = {name: start(name, round_) for name in want}
        for name, (client, out) in started.items():
            stdout, stderr = client.communicate(timeout=60)
            done = subprocess.CompletedProcess(client.args, client.returncode, stdout, stderr)
            check_full("overlap" if name == "ab" else "coverage", done, out, want[name])


def test_paths_with_quotes_and_other_column_names(clusters, tmp_path):
    import polars as pl

    from tests.generic_oracle import read_intervals
    from tests.support.ops import row_multiset

    left = write_parts(FIXTURE_A, tmp_path / "it's a")
    renamed = tmp_path / "renamed.parquet"
    frame = read_intervals(left)
    frame.rename({"contig": "Chrom", "pos_start": "start", "pos_end": "end"}).write_parquet(renamed)
    env = client_env(clusters(2).urls, tmp_path / "index")
    plain, other = tmp_path / "plain.parquet", tmp_path / "other.parquet"
    assert run_client(op_args("merge", left, left, "--output", str(plain)), env).returncode == 0
    r = run_client(op_args("merge", renamed, renamed, "--cols", "Chrom,start,end", "--output", str(other)), env)
    assert r.returncode == 0, r.stderr
    assert row_multiset("merge", pl.read_parquet(other)) == row_multiset("merge", pl.read_parquet(plain))


@pytest.fixture(scope="module")
def clusters(tmp_path_factory):
    """Clusters of 1, 2 and 3 workers, started when a test first asks for one."""
    started = {}

    def get(workers: int):
        if workers not in started:
            started[workers] = start_cluster(tmp_path_factory.mktemp(f"workers_{workers}"), workers)
        return started[workers]

    yield get
    for cluster in started.values():
        cluster.stop()
