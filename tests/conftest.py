"""Shared test configuration."""

import os

# Without this, every polars-bio import in the tests waits ~270 s for an X server from DISPLAY
# (matplotlib backend selection). Set before importing anything that loads polars-bio; child
# processes started by the tests inherit the variable.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

#: Variables read by the client and the workers: a value exported in the shell must not change
#: what a test runs. The tests pass their own values to every process.
CLIENT_ENV_VARS = (
    "DFD_WORKERS", "BIO_TARGET_PARTITIONS", "BIO_INDEX_MODE", "BIO_OVERLAP_INDEX_SIDE", "BIO_INDEX_DIR", "RUST_LOG",
)


@pytest.fixture(autouse=True, scope="session")
def _isolate_client_env():
    for name in CLIENT_ENV_VARS:
        os.environ.pop(name, None)


@pytest.fixture(scope="session")
def parquet_dirs(tmp_path_factory):
    """Test dataset in the databio-8p layout (tests/parquet_fixture.py): directories A and B."""
    from tests.parquet_fixture import FIXTURE_A, FIXTURE_B, write_parts

    root = tmp_path_factory.mktemp("parquet_fixture")
    return write_parts(FIXTURE_A, root / "a"), write_parts(FIXTURE_B, root / "b")


@pytest.fixture(scope="session")
def parquet_expected(parquet_dirs):
    """polars-bio result on the test dataset: operation -> row multiset.
    Computed once per session and shared by the tests."""
    from tests.generic_oracle import read_intervals, reference
    from tests.support.ops import OPS, UNARY_OPS, row_multiset

    a, b = (read_intervals(d) for d in parquet_dirs)
    return {
        op: row_multiset(op, reference(op, a, None if op in UNARY_OPS else b)) for op in OPS
    }


@pytest.fixture
def cluster2(tmp_path):
    """Two workers of one test (their logs hold only its queries)."""
    from tests.cluster import start_cluster

    log_dir = tmp_path / "cluster"
    log_dir.mkdir()
    cluster = start_cluster(log_dir, workers=2)
    yield cluster
    cluster.stop()
