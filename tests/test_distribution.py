"""Where the work of a query is done: the tasks on the workers, one index per query, nothing left
behind. Every test has its own workers, so their logs hold only its queries."""

from __future__ import annotations

import pytest

from tests.cluster import client_env, run_client, start_cluster
from tests.results import op_args, report
from tests.support.ops import OPS, UNARY_OPS

INDEXED_OPS = [op for op in OPS if op not in UNARY_OPS]


@pytest.fixture
def workers(tmp_path):
    started = []

    def start(n: int):
        log_dir = tmp_path / f"cluster_{len(started)}"
        log_dir.mkdir()
        started.append(start_cluster(log_dir, n))
        return started[-1]

    yield start
    for cluster in started:
        cluster.stop()


def count(op, cluster, dirs, tmp_path, tasks, **env):
    env = client_env(cluster.urls, tmp_path / "index", tasks=tasks, RUST_LOG="info", **env)
    r = run_client(op_args(op, *dirs, "--result-mode", "count"), env)
    return report(r)["rows"], r.stderr


@pytest.mark.parametrize("op", OPS)
def test_every_worker_gets_its_tasks(op, workers, parquet_dirs, parquet_expected, tmp_path):
    """Four tasks on two workers: task k on worker k mod 2, for merge too (its first phase)."""
    cluster = workers(2)
    rows, _ = count(op, cluster, parquet_dirs, tmp_path, tasks=4)
    assert rows == parquet_expected[op].total()
    assert [sorted(tasks) for tasks in cluster.tasks()] == [[(0, 4), (2, 4)], [(1, 4), (3, 4)]]


@pytest.mark.parametrize("op", INDEXED_OPS)
def test_index_is_built_once_per_query(op, workers, parquet_dirs, tmp_path):
    cluster = workers(2)
    for queries in (1, 2):
        _, client_log = count(op, cluster, parquet_dirs, tmp_path, tasks=4)
        assert cluster.index_builds() == queries, cluster.logs()
        assert " INFO " in client_log and "index_build_ms" not in client_log


def test_local_index_is_built_once_per_worker(workers, parquet_dirs, tmp_path):
    cluster = workers(2)
    count("overlap", cluster, parquet_dirs, tmp_path, tasks=4, BIO_INDEX_MODE="local")
    assert [log.count("index_build_ms=") for log in cluster.logs()] == [1, 1]


@pytest.mark.parametrize("op", OPS)
def test_one_worker_does_the_work_of_both_tasks(op, workers, parquet_dirs, tmp_path):
    """P = 1: datafusion-distributed would run a single task in the client, so there are two."""
    cluster = workers(1)
    _, client_log = count(op, cluster, parquet_dirs, tmp_path, tasks=2)
    assert sorted(cluster.tasks()[0]) == [(0, 2), (1, 2)]
    assert cluster.index_builds() == (0 if op in UNARY_OPS else 1)
    assert " INFO " in client_log and "index_build_ms" not in client_log


@pytest.mark.parametrize("op", OPS)
def test_index_directory_is_empty_after_the_query(op, workers, parquet_dirs, tmp_path):
    count(op, workers(2), parquet_dirs, tmp_path, tasks=2)
    index = tmp_path / "index"
    assert not index.exists() or list(index.iterdir()) == []
