# datafusion-distributed-genomics

The five genomic interval operations of [polars-bio](https://github.com/biodatageeks/polars-bio)
(overlap, nearest, coverage, merge, subtract) running distributed on
[datafusion-distributed](https://github.com/datafusion-contrib/datafusion-distributed) 5.0.0, used as
released. The kernels, the index, the planning of an operation, the codecs and the parts of the
benchmark client come from
[genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels), which
[ballista-genomics](https://github.com/mkowalewski1282/ballista-genomics) and
[sail-genomics](https://github.com/mkowalewski1282/sail-genomics) use too, so the engines run the same
algorithms. This repository holds only what belongs to datafusion-distributed.

## How a query runs

datafusion-distributed is a library, not a server: there is no scheduler process. The client's
process is the coordinator - it plans the query, sends every task its plan and combines what the tasks
return. The workers are gRPC servers that run the tasks.

```
client = coordinator                               workers (task k on worker k mod P)
  dist_overlap(...) -> plan of the query    ---->    ResultSinkExec          one row {rows, checksum}
  CoalescePartitionsExec                              IndexedProbeExec       the index: one file per host
    NetworkCoalesceExec      <---- 1 row per task       DataSourceExec       range k of the probe input
```

Merge has two phases: `PartialMergeExec` on the workers, then `SortPreservingMergeExec`,
`FinalMergeExec` and the node of the result mode in the client.

- **Equal parts of the probe input, no shuffle** (`src/handlers.rs`). The input that is not indexed is
  split into N = `BIO_TARGET_PARTITIONS` equal row ranges, the same split as in ballista-genomics; every
  range is one task of one partition, on worker `k mod P`. The defaults of datafusion-distributed (the
  number of tasks from the size of the files, several partitions per task, a random first worker) are not
  used.
- **One index per query**, or one per worker, by `BIO_INDEX_MODE` ([below](#where-the-index-comes-from)).
  The client removes the index file when the query ends.
- **One connection per worker, wide enough for its tasks** (`src/connections.rs`). With the default window
  merge never ended when four or more tasks with large partial results ran on one worker.
- **No warm caches between queries.** Every task gets a runtime environment of its own, so a worker does
  not keep the Parquet footers read by an earlier query.

| Operation | Indexed input | Split into parts | Last phase |
|---|---|---|---|
| overlap | the smaller one (`BIO_OVERLAP_INDEX_SIDE=smaller`) or df2 (`right`) | the other one | on the workers |
| nearest, coverage, subtract | df2 | df1 | on the workers |
| merge | - | the table | one task in the client |

## Where the index comes from

| `BIO_INDEX_MODE` | The index is built | The others get it from | `BIO_INDEX_DIR` |
|---|---|---|---|
| `shared` (default) | once, by the first task that asks for it | the file it wrote, mapped into memory | one directory for all workers |
| `broadcast` | once, by a task of its own on worker 0 | the network: one task per host writes the bytes to a file, the others on that host map it | a directory of each host |
| `local` | by every worker | - | not used |

In mode `broadcast` the plan has one more stage below the one that probes (`src/broadcast.rs`):

```
worker 0:  IndexBuildExec (1 task) -> BroadcastExec
                                          |  the index file in chunks of 4 MiB
every worker:  NetworkBroadcastExec <-----+
               IndexedProbeExec (N tasks): the first task on the host writes the file, the rest drop
                                           their streams and map it
```

- It is meant for workers on several hosts. On one host `shared` does the same work without sending the
  index; with several hosts `shared` does not work, not even in a directory on a shared file system (the
  lock that lets one task build the index needs a local one).
- The input files must be there for every worker, under the same paths: every worker reads its part of the
  probe input, and worker 0 the indexed input. Only the index is sent.
- One copy of the index per host, not per worker. On the host of worker 0 the task of worker 0 usually
  asks first and gets the chunks in memory; every other host gets its copy over the network.
- `dfd_worker --host NAME` gives a worker a host name. Workers with different names on one machine keep a
  copy each, in `BIO_INDEX_DIR/<query>/NAME`: a cluster on one machine, for tests and measurements. Without
  names all workers of a machine share one copy, and with all of them on one machine usually nothing goes
  over the network.
- Memory of worker 0: while other hosts receive the index it may hold the whole serialized index once more,
  next to the one in the file. `BroadcastExec` takes the chunks as fast as they are built, without a limit,
  and keeps each until every task has read it or dropped its stream. So a task that waits for the file drops
  its stream first. In
  datafusion-distributed 5.0.0 the sender does not learn of a stream dropped before it was read from (the
  request that should tell it is stopped by the same drop); every index stream therefore starts with an
  empty chunk that each task reads.
- The file is opened, and with it checked to be complete, before any task probes it: a broken stream
  fails the query.
- Merge has no index and runs the same in every mode.
- The workers remove the index file of a query when the query ends, on every host and also when the client
  was killed. (In mode `shared` the client removes it.)

## No partial result without an error

- The plan is checked before it runs (`src/plan_check.rs`): one stage of exactly N tasks on the workers,
  no part of the operation in the client. datafusion-distributed returns the plan of a query it did not
  distribute unchanged, and the client would compute it alone.
- In datafusion-distributed 5.0.0 the stream of a task that panics ends like the stream of a task that
  finished ([fixed upstream](https://github.com/datafusion-contrib/datafusion-distributed/pull/989) after
  5.0.0). Every task therefore has to return its summary row, and the last phase of merge has to find
  every input row counted in the partial results (`src/merge_rows.rs`; the number of rows is known from
  the Parquet footers). Result mode `full` has no such check and is meant for tests.
- A worker that is missing, does not accept its task within 60 s, dies during the query or whose task
  fails ends the query with an error (exit code 1, nothing on stdout). A worker that freezes in the middle
  of a query without dying (`SIGSTOP`, a host that disappears from the network) is not detected: the client
  waits for it.
- After a failed query in result mode `parquet` the directory may hold the files of the tasks that had
  finished, each of them complete. The failed task and the ones stopped with it remove theirs; only a
  worker that was killed leaves a file without a Parquet footer. Do not read the directory of a failed
  query.

## Running

```bash
CARGO_BUILD_JOBS=1 cargo build --bins

target/debug/dfd_worker --listen 127.0.0.1:9001 &
target/debug/dfd_worker --listen 127.0.0.1:9002 &
DFD_WORKERS=http://127.0.0.1:9001,http://127.0.0.1:9002 BIO_TARGET_PARTITIONS=2 \
  target/debug/dfd_bench_client --op overlap --left A.parquet --right B.parquet --result-mode count
```

`--result-mode` says what the client has when the clock stops: `full` - the whole result in memory
(`--output` writes it to a file), `count` and `checksum` - only numbers (the result is nowhere),
`parquet` - closed Parquet files in `--parquet-dir`, one per task of the last phase. The client prints
one JSON line; `--explain-analyze FILE` writes the plan with the metrics of its nodes instead.

Limits: the input is a Parquet file or a directory of them (a CSV input is an error); the index
directory (in mode `shared`) and `--parquet-dir` are paths every worker can use (on one host: any local
directory). The
workers have no authentication and no TLS: listen on the loopback interface or in a private network.

## Differences from ballista-genomics and sail-genomics

- Planning runs in the client's process, inside the measured time (in Ballista in the scheduler).
- The last phase of merge runs in the client's process, so outside the CPUs of the workers, and it may
  overlap in time with the first phase; in Ballista it is a task of one of the executors.
- N is at least 2: datafusion-distributed runs a stage of a single task in the client. With one worker
  (P = 1) its two tasks are sent to it at the same time; Ballista runs its two tasks one after the other.
- The result is not delivered to the client as a stream (no counterpart of `--result-mode stream-*`).

## Tests

```bash
cargo test --locked                       # workers inside the test process
uv sync --locked
uv run --locked pytest                    # worker processes, compared with polars-bio
```

## Licence

Apache License 2.0 (`LICENSE`).
