"""Overlap in result mode `count` on two worker processes: the result, where the tasks ran, and
what happens when a worker is missing or dies."""

from __future__ import annotations

import json
import random
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.cluster import client_env, free_port, run_client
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


@pytest.mark.parametrize("mode", ["count", "parquet"])
@pytest.mark.parametrize("op", ["overlap", "merge"])
def test_killed_worker_fails_the_query(op, mode, cluster2, large_dirs, tmp_path):
    a, b = large_dirs
    args = ["--op", op, "--left", str(a), "--result-mode", mode]
    if op != "merge":
        args += ["--right", str(b)]
    out = tmp_path / "out"
    # The tasks write a file each; the only file of merge is written by the client.
    files = {"part-local-0.parquet"} if op == "merge" else {"part-task-0-0.parquet", "part-task-1-0.parquet"}
    if mode == "parquet":
        out.mkdir()
        args += ["--parquet-dir", str(out)]
    client = run_client(args, client_env(cluster2.urls, tmp_path / "index"), wait=False)

    def running() -> bool:
        return bool(cluster2.tasks()[1]) if mode == "count" else {f.name for f in out.iterdir()} == files

    deadline = time.monotonic() + 30
    while not running() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert client.poll() is None, "the query ended before the worker was killed: use more data"
    cluster2.procs[1].kill()
    stdout, stderr = client.communicate(timeout=60)
    assert client.returncode == 1, f"exit code {client.returncode}, stderr: {stderr}"
    assert stdout == ""
    # The worker that is gone is named, not the one that is still there.
    assert cluster2.urls[1] in stderr, stderr
    assert cluster2.urls[0] not in stderr, stderr
    if mode == "parquet":
        # Only the killed process could not remove the file it had not finished.
        left = files & {"part-task-1-0.parquet"}
        deadline = time.monotonic() + 10  # the other worker stops its task after the client has the error
        while unreadable_files(out) != left and time.monotonic() < deadline:
            time.sleep(0.05)
        assert unreadable_files(out) == left


def unreadable_files(directory) -> set[str]:
    """The names of the files without a Parquet footer."""
    unreadable = set()
    for path in directory.iterdir():
        try:
            pq.read_metadata(path)
        except pa.ArrowInvalid:
            unreadable.add(path.name)
        except FileNotFoundError:  # removed in the meantime
            pass
    return unreadable
