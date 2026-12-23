"""datafusion-distributed as separate processes: workers (`dfd_worker`) and the client
(`dfd_bench_client`), which is also the coordinator - there is no scheduler process.

A missing binary is an ERROR, not a skip. Build:
CARGO_BUILD_JOBS=1 cargo build --bins
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO / "target" / "debug"
WORKER = TARGET_DIR / "dfd_worker"
CLIENT = TARGET_DIR / "dfd_bench_client"
BUILD_HINT = "CARGO_BUILD_JOBS=1 cargo build --bins"


def require(binary: Path) -> Path:
    if not binary.exists():
        pytest.fail(f"missing binary {binary.name} - build it: {BUILD_HINT}")
    return binary


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Cluster:
    log_dir: Path
    urls: list[str] = field(default_factory=list)
    procs: list[subprocess.Popen] = field(default_factory=list)

    def logs(self) -> list[str]:
        """The log of every worker, in the order of their addresses."""
        return [(self.log_dir / f"worker_{i}.log").read_text() for i in range(len(self.procs))]

    def tasks(self) -> list[list[tuple[int, int]]]:
        """The tasks every worker started: (index, number of tasks of the stage)."""
        found = [re.findall(r"dfd_task index=(\d+) count=(\d+)", log) for log in self.logs()]
        return [[(int(k), int(n)) for k, n in tasks] for tasks in found]

    def index_builds(self) -> int:
        return sum(log.count("index_build_ms=") for log in self.logs())

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def start_cluster(log_dir: Path, workers: int, hosts: bool = False) -> Cluster:
    """`hosts`: every worker as if it were on a host of its own."""
    require(WORKER)
    cluster = Cluster(log_dir)
    ports = [free_port() for _ in range(workers)]
    try:
        for i, port in enumerate(ports):
            with (log_dir / f"worker_{i}.log").open("w") as log:
                cluster.procs.append(subprocess.Popen(
                    [str(WORKER), "--listen", f"127.0.0.1:{port}", *(["--host", f"host-{i}"] if hosts else [])],
                    cwd=log_dir, stdout=log, stderr=subprocess.STDOUT,
                ))
            cluster.urls.append(f"http://127.0.0.1:{port}")
        for proc, port in zip(cluster.procs, ports):
            wait_until_listening(proc, port, log_dir)
    except BaseException:
        cluster.stop()
        raise
    return cluster


def wait_until_listening(proc: subprocess.Popen, port: int, log_dir: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"a worker exited early (code {proc.returncode}); logs in {log_dir}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.05)
    pytest.fail(f"a worker did not listen on port {port} in {timeout:.0f} s; logs in {log_dir}")


def client_env(urls: list[str], index_dir: Path, tasks: int = 2, **extra: str) -> dict[str, str]:
    return {
        **os.environ,
        "DFD_WORKERS": ",".join(urls),
        "BIO_TARGET_PARTITIONS": str(tasks),
        "BIO_INDEX_DIR": str(index_dir),
        **extra,
    }


def run_client(args: list[str], env: dict[str, str], timeout: int = 120, wait: bool = True):
    """The finished client (`CompletedProcess`), or with `wait=False` the running one (`Popen`)."""
    argv, options = [str(require(CLIENT)), *args], {"cwd": REPO, "text": True, "env": env}
    if not wait:
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    return subprocess.run(argv, capture_output=True, timeout=timeout, **options)
