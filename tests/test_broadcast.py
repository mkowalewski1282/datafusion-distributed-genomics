"""Index mode `broadcast` on worker processes: the index is built by one worker and sent to the
others, which use one file per host."""

from __future__ import annotations

import re
import subprocess
import time

import pytest

from tests.cluster import WORKER, client_env, require, run_client, start_cluster
from tests.results import check_full, expected, op_args, report
from tests.support.ops import OPS, UNARY_OPS
from tests.parquet_fixture import FIXTURE_A, write_parts

INDEXED_OPS = [op for op in OPS if op not in UNARY_OPS]


def broadcast_env(cluster, tmp_path, tasks=2, **extra):
    return client_env(cluster.urls, tmp_path / "index", tasks=tasks, BIO_INDEX_MODE="broadcast", **extra)


def received_by_worker(cluster) -> list[list[int]]:
    """The size of every index each worker received and wrote."""
    return [[int(n) for n in re.findall(r"index_receive_ms=\d+ index_bytes=(\d+)", log)] for log in cluster.logs()]


def received(cluster) -> list[int]:
    return [size for sizes in received_by_worker(cluster) for size in sizes]


@pytest.fixture
def hosts3(tmp_path):
    """Three workers, each on a host of its own."""
    log_dir = tmp_path / "hosts"
    log_dir.mkdir()
    cluster = start_cluster(log_dir, workers=3, hosts=True)
    yield cluster
    cluster.stop()


@pytest.mark.parametrize("workers", [1, 2, 3])
@pytest.mark.parametrize("op", INDEXED_OPS)
def test_broadcast_matches_shared(op, workers, clusters, parquet_dirs, parquet_expected, tmp_path):
    """Every row, in both: the expected result is the one of polars-bio."""
    for tasks in {max(workers, 2), 5}:
        out = tmp_path / f"out-{tasks}.parquet"
        r = run_client(op_args(op, *parquet_dirs, "--output", str(out)), broadcast_env(clusters(workers), tmp_path, tasks))
        check_full(op, r, out, parquet_expected[op])


@pytest.mark.parametrize("op", INDEXED_OPS)
def test_index_is_built_by_one_worker(op, cluster2, parquet_dirs, parquet_expected, tmp_path):
    for queries in (1, 2):
        env = broadcast_env(cluster2, tmp_path, tasks=4, RUST_LOG="info")
        r = run_client(op_args(op, *parquet_dirs, "--result-mode", "count"), env)
        assert report(r)["rows"] == parquet_expected[op].total()
        # Built by the only task of its stage, on worker 0; written once for the whole host.
        builds = [log.count("index_build_ms=") for log in cluster2.logs()]
        assert builds == [queries, 0], cluster2.logs()
        assert len(received(cluster2)) == queries, cluster2.logs()
        assert [tasks.count((0, 1)) for tasks in cluster2.tasks()] == [queries, 0]
        assert " INFO " in r.stderr and "index_" not in r.stderr
    index = tmp_path / "index"
    assert not index.exists() or list(index.iterdir()) == []


def test_every_byte_of_a_large_index_arrives(cluster2, large_dirs, tmp_path):
    """An index of several chunks: the bytes built are the bytes written."""
    a, b = large_dirs
    env = broadcast_env(cluster2, tmp_path, tasks=4)
    rows = report(run_client(op_args("nearest", a, b, "--result-mode", "count"), env))["rows"]
    built = [int(n) for n in re.findall(r"index_build_ms=\d+ index_rows=\d+ index_bytes=(\d+)", cluster2.logs()[0])]
    assert len(built) == 1 and built[0] > 2 * 4 * 1024 * 1024, built
    assert received(cluster2) == built
    shared = client_env(cluster2.urls, tmp_path / "index", tasks=4)
    assert report(run_client(op_args("nearest", a, b, "--result-mode", "count"), shared))["rows"] == rows


def test_empty_index_is_broadcast(clusters, tmp_path):
    left, right = write_parts(FIXTURE_A, tmp_path / "a"), write_parts([], tmp_path / "b", n_files=1)
    out = tmp_path / "out.parquet"
    r = run_client(op_args("overlap", left, right, "--output", str(out)), broadcast_env(clusters(2), tmp_path))
    check_full("overlap", r, out, expected("overlap", left, right))


def test_merge_ignores_the_broadcast_mode(cluster2, parquet_dirs, parquet_expected, tmp_path):
    out = tmp_path / "out.parquet"
    r = run_client(op_args("merge", *parquet_dirs, "--output", str(out)), broadcast_env(cluster2, tmp_path))
    check_full("merge", r, out, parquet_expected["merge"])
    assert received(cluster2) == [] and cluster2.index_builds() == 0


@pytest.mark.parametrize("killed", [0, 1])
def test_killed_worker_fails_the_query(killed, cluster2, large_dirs, tmp_path):
    """Worker 0 builds the index and sends it; worker 1 only probes. Killed while the index is built."""
    a, b = large_dirs
    client = run_client(op_args("nearest", b, a, "--result-mode", "count"), broadcast_env(cluster2, tmp_path), wait=False)
    deadline = time.monotonic() + 30
    while not all(cluster2.tasks()) and time.monotonic() < deadline:
        time.sleep(0.002)
    assert client.poll() is None and cluster2.index_builds() == 0, "too late: use more data"
    cluster2.procs[killed].kill()
    stdout, stderr = client.communicate(timeout=60)
    assert client.returncode == 1, f"exit code {client.returncode}, stderr: {stderr}"
    assert stdout == ""
    assert cluster2.urls[killed] in stderr, stderr


@pytest.mark.parametrize("op", INDEXED_OPS)
def test_every_host_receives_its_own_copy(op, hosts3, parquet_dirs, parquet_expected, tmp_path):
    """Several receivers at the same time, five tasks: two workers have two, which share a copy."""
    out = tmp_path / "out.parquet"
    r = run_client(op_args(op, *parquet_dirs, "--output", str(out)), broadcast_env(hosts3, tmp_path, tasks=5))
    check_full(op, r, out, parquet_expected[op])
    assert [log.count("index_build_ms=") for log in hosts3.logs()] == [1, 0, 0]
    sizes = received_by_worker(hosts3)
    assert [len(s) for s in sizes] == [1, 1, 1] and len(set(received(hosts3))) == 1, sizes
    # On one machine the client finds and removes the copies of all of them.
    assert list((tmp_path / "index").iterdir()) == []


def test_every_host_gets_every_byte_of_a_large_index(hosts3, large_dirs, tmp_path):
    a, b = large_dirs
    args = op_args("nearest", b, a, "--result-mode", "count")
    rows = report(run_client(args, broadcast_env(hosts3, tmp_path, tasks=3)))["rows"]
    built = [int(n) for n in re.findall(r"index_build_ms=\d+ index_rows=\d+ index_bytes=(\d+)", hosts3.logs()[0])]
    assert built[0] > 4 * 4 * 1024 * 1024 and received_by_worker(hosts3) == [built] * 3
    shared = client_env(hosts3.urls, tmp_path / "index", tasks=3)
    assert report(run_client(args, shared))["rows"] == rows
    # The other modes have one file for all workers of the client's index directory.
    assert received_by_worker(hosts3) == [built] * 3 and hosts3.index_builds() == 2


@pytest.mark.parametrize("killed", [0, 2])
def test_killed_host_fails_the_query(killed, hosts3, large_dirs, tmp_path):
    """The host that builds the index, or one that receives it."""
    a, b = large_dirs
    env = broadcast_env(hosts3, tmp_path, tasks=3)
    client = run_client(op_args("nearest", b, a, "--result-mode", "count"), env, wait=False)
    deadline = time.monotonic() + 30
    while not all(hosts3.tasks()) and time.monotonic() < deadline:
        time.sleep(0.002)
    assert client.poll() is None and received(hosts3) == [], "too late: use more data"
    hosts3.procs[killed].kill()
    stdout, stderr = client.communicate(timeout=60)
    assert (client.returncode, stdout) == (1, ""), stderr
    assert hosts3.urls[killed] in stderr, stderr


def test_workers_remove_the_index_of_a_client_that_is_gone(hosts3, large_dirs, tmp_path):
    """The client removes the index directory at its end; a killed one cannot, nor one on another host."""
    a, b = large_dirs
    env = broadcast_env(hosts3, tmp_path, tasks=3)
    client = run_client(op_args("overlap", a, b, "--result-mode", "count"), env, wait=False)
    deadline = time.monotonic() + 30
    while len(received(hosts3)) < 3 and time.monotonic() < deadline:
        time.sleep(0.002)
    assert client.poll() is None, "too late: use more data"
    index = tmp_path / "index"
    assert len(list(index.rglob("index.arrow"))) == 3
    client.kill()
    client.communicate(timeout=10)
    deadline = time.monotonic() + 20
    while list(index.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert list(index.iterdir()) == []


@pytest.mark.parametrize("name", ["", "..", "a/b", "a b"])
def test_host_name_is_checked(name):
    """It becomes the name of a directory."""
    r = subprocess.run([str(require(WORKER)), "--listen", "127.0.0.1:0", "--host", name], capture_output=True, text=True, timeout=10)
    assert r.returncode == 2 and "--host" in r.stderr, (r.returncode, r.stderr)
