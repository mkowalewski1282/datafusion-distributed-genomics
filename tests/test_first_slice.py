"""Overlap in result mode `count` on two worker processes: the result, where the tasks ran, and
what happens when a worker is missing or dies."""

from __future__ import annotations

import json
import random
import subprocess
import time

import pytest

from tests.cluster import CLIENT, REPO, client_env, free_port, require, run_client
from tests.parquet_fixture import write_parts


def overlap_args(dirs) -> list[str]:
    a, b = dirs
    return ["--op", "overlap", "--left", str(a), "--right", str(b), "--result-mode", "count"]


def test_overlap_count_matches_polars_bio(cluster2, parquet_dirs, parquet_expected, tmp_path):
    r = run_client(overlap_args(parquet_dirs), client_env(cluster2.urls, tmp_path / "index"))
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 1, r.stdout
    report = json.loads(lines[0])
    assert report["rows"] == parquet_expected["overlap"].total()
    assert report["checksum"] is None
    assert report["extra"]["result_mode"] == "count"
    assert report["extra"]["target_partitions"] == 2
    assert 0 < report["phases"]["first_batch_s"] <= report["t_total_s"]


def test_each_worker_got_one_task(cluster2, parquet_dirs, tmp_path):
    r = run_client(overlap_args(parquet_dirs), client_env(cluster2.urls, tmp_path / "index", RUST_LOG="info"))
    assert r.returncode == 0, r.stderr
    # Task k on worker k, in the order of DFD_WORKERS.
    assert cluster2.tasks() == [[(0, 2)], [(1, 2)]], cluster2.logs()
    # The index is built once, on a worker and not in the client.
    assert cluster2.index_builds() == 1, cluster2.logs()
    assert " INFO " in r.stderr, "the client's log is empty, so it proves nothing"
    assert "index_build_ms" not in r.stderr


def test_unreachable_worker_fails_with_its_address(cluster2, parquet_dirs, tmp_path):
    missing = f"http://127.0.0.1:{free_port()}"
    started = time.monotonic()
    r = run_client(overlap_args(parquet_dirs), client_env([cluster2.urls[0], missing], tmp_path / "index"))
    assert r.returncode == 1, f"exit code {r.returncode}, stderr: {r.stderr}"
    assert time.monotonic() - started < 30
    assert missing in r.stderr
    assert r.stdout == ""


@pytest.fixture(scope="session")
def large_dirs(tmp_path_factory):
    """Enough work for a worker to be killed in the middle of a query."""
    root = tmp_path_factory.mktemp("large")
    rng = random.Random(7)

    def rows(n: int) -> list[tuple[str, int, int]]:
        starts = (rng.randrange(20_000_000) for _ in range(n))
        return [(f"chr{rng.randrange(1, 6)}", s, s + rng.randrange(1, 5_000)) for s in starts]

    return write_parts(rows(400_000), root / "a", n_files=4), write_parts(rows(200_000), root / "b", n_files=4)


def test_killed_worker_fails_the_query(cluster2, large_dirs, tmp_path):
    client = subprocess.Popen(
        [str(require(CLIENT)), *overlap_args(large_dirs)], cwd=REPO, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=client_env(cluster2.urls, tmp_path / "index"),
    )
    deadline = time.monotonic() + 30
    while not cluster2.tasks()[1] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.poll() is None, "the query ended before the worker was killed: use more data"
    cluster2.procs[1].kill()
    stdout, stderr = client.communicate(timeout=60)
    assert client.returncode == 1, f"exit code {client.returncode}, stderr: {stderr}"
    assert stdout == ""
    # The worker that is gone is named, not the one that is still there.
    assert cluster2.urls[1] in stderr, stderr
    assert cluster2.urls[0] not in stderr, stderr
