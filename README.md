# datafusion-distributed-genomics

The five genomic interval operations of [polars-bio](https://github.com/biodatageeks/polars-bio)
(overlap, nearest, coverage, merge, subtract) running distributed on
[datafusion-distributed](https://github.com/datafusion-contrib/datafusion-distributed) 5.0.0, with
the kernels of
[genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels), which
ballista-genomics and sail-genomics use too.

Work in progress: overlap with result mode `count` (the number of result rows).

## How a query runs

datafusion-distributed is a library, not a server. The client's process is the coordinator: it plans
the query, sends every task its plan and adds up what the tasks return. The workers are gRPC servers
that run the tasks.

```
client = coordinator                               workers (task k on worker k mod P)
  dist_overlap(...) -> plan of the query    ---->    ResultSinkExec          one row {rows, checksum}
  CoalescePartitionsExec                              IndexedProbeExec       the index: one file per host
    NetworkCoalesceExec      <---- 1 row per task       DataSourceExec       range k of the probe input
```

- **Equal parts of the probe input, no shuffle.** The input that is not indexed (for overlap the
  larger one) is split into `BIO_TARGET_PARTITIONS` equal row ranges, the same split as in
  ballista-genomics; every range is one task of one partition (`src/handlers.rs`).
- **One index per query.** The first task on the host builds it into a file in `BIO_INDEX_DIR`, the
  others map that file.
- **A query that would run in the client is an error.** datafusion-distributed returns the plan of a
  query it did not distribute unchanged; the client checks the plan before it runs it
  (`src/plan_check.rs`), and counts the rows the tasks return.

## Running

```bash
CARGO_BUILD_JOBS=1 cargo build --bins

target/debug/dfd_worker --listen 127.0.0.1:9001 &
target/debug/dfd_worker --listen 127.0.0.1:9002 &
DFD_WORKERS=http://127.0.0.1:9001,http://127.0.0.1:9002 BIO_TARGET_PARTITIONS=2 \
  target/debug/dfd_bench_client --op overlap --left A.parquet --right B.parquet --result-mode count
```

The input is a Parquet file or a directory of them (a CSV input is an error). The workers have no
authentication and no TLS: listen on the loopback interface or in a private network.

A worker that is missing, does not accept its task within 60 s, dies during the query or whose task
fails ends the query with an error (exit code 1, nothing on stdout). A worker that freezes in the
middle of a query without dying (`SIGSTOP`, a host that disappears from the network) is not
detected: the client waits for it.

## Tests

```bash
cargo test --locked                       # workers inside the test process
uv sync --locked
uv run --locked pytest                    # separate processes, compared with polars-bio
```

## Licence

Apache License 2.0 (`LICENSE`).
