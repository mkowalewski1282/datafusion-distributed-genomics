//! A task that fails on a worker fails the query: an error, never a result without its rows.

mod support;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use datafusion::parquet::file::reader::SerializedFileReader;
use datafusion_distributed_genomics::handlers::IndexRoute;
use datafusion_distributed_genomics::session::{coordinator_context, coordinator_context_with, run_summary};
use genomics_interval_kernels::test_util::parquet_dir;
use genomics_interval_kernels::types::{DistOp, ResultMode};

use support::{
    Failure, TASKS, broadcast, options, overlap, scenario, start_failing_workers, start_workers_without_index,
};

const MODES: [ResultMode; 2] = [ResultMode::Count, ResultMode::Parquet];

/// Every operation in the two measured result modes, the second task of the stage failing after its
/// first batch of the probe input; `check` gets the error of the query and the result directory.
async fn with_a_failing_task(failure: Failure, check: impl AsyncFn(DistOp, ResultMode, String, &Path)) {
    let tmp = tempfile::tempdir().unwrap();
    // Several batches in every part, so that the failure comes in the middle of a part.
    let a = parquet_dir(&tmp.path().join("a"), 200_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    let workers = start_failing_workers(2, failure).await;
    for op in DistOp::ALL {
        for mode in MODES {
            let out = tmp.path().join(format!("{}-{}", op.as_str(), mode.as_str()));
            std::fs::create_dir(&out).unwrap();
            let mut options = options(&tmp.path().join("index"), mode);
            if mode == ResultMode::Parquet {
                options = options.with_parquet_dir(out.clone());
            }
            let ctx = coordinator_context(workers.urls(), options).unwrap();
            match run_summary(&ctx, &scenario(op, &a, &b), TASKS, Instant::now()).await {
                Ok(totals) => panic!("{op:?} {mode:?} returned {totals:?} although a task failed"),
                Err(e) => check(op, mode, e.to_string(), &out).await,
            }
        }
    }
}

/// datafusion-distributed 5.0.0 ends the stream of a panicking task like the stream of a finished
/// one. The missing summary row tells them apart, and for merge, whose summary row is computed above
/// its last phase, the input rows its partial results do not count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn panicking_task_fails_the_query() {
    with_a_failing_task(Failure::Panic, async |op, mode, err, _| {
        let expected =
            if op == DistOp::Merge { "of 200000 input rows" } else { "3 of 4 tasks returned a summary row" };
        assert!(err.contains(expected), "{op:?} {mode:?}: {err}");
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failing_task_fails_the_query_with_its_error() {
    with_a_failing_task(Failure::Error, async |op, mode, err, _| {
        assert!(err.contains("the disk of the worker is gone"), "{op:?} {mode:?}: {err}");
    })
    .await;
}

/// What a failed query leaves in the result directory are whole files: those of the tasks that had
/// finished. The failed task and the ones stopped with it remove theirs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_parquet_task_leaves_no_partial_file() {
    for failure in [Failure::Panic, Failure::Error] {
        with_a_failing_task(failure, async |op, mode, _, out| {
            if mode != ResultMode::Parquet {
                return;
            }
            // The other tasks are stopped after the client has its error.
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let partial = partial_files(out);
                if partial.is_empty() {
                    break;
                }
                assert!(Instant::now() < deadline, "{op:?} after {failure:?}: {partial:?}");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let files = std::fs::read_dir(out).unwrap().count();
            assert!(files < TASKS, "{op:?} after {failure:?}: the failed task left its file");
        })
        .await;
    }
}

/// The files of `dir` without a readable Parquet footer.
fn partial_files(dir: &Path) -> Vec<PathBuf> {
    let files = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path());
    files
        .filter(|path| match File::open(path) {
            Ok(file) => SerializedFileReader::new(file).is_err(),
            // Removed since the directory was read.
            Err(_) => false,
        })
        .collect()
}

/// The task that builds the broadcast index fails after it opened its stream. After a panic the stream
/// ends like a complete one: the file written from it (empty here) shows that the end is missing, and no
/// task probes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_index_build_fails_the_query() {
    let tmp = tempfile::tempdir().unwrap();
    let a = parquet_dir(&tmp.path().join("a"), 4_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    for (failure, expected) in
        [(Failure::Panic, "the index stream is not complete (0 bytes)"), (Failure::Error, "the disk of the worker is gone")]
    {
        let workers = start_workers_without_index(2, failure).await;
        for op in [DistOp::Overlap, DistOp::Nearest, DistOp::Coverage, DistOp::Subtract] {
            let options = broadcast(options(&tmp.path().join("index"), ResultMode::Count));
            let ctx = coordinator_context(workers.urls(), options).unwrap();
            let query = scenario(op, &a, &b);
            let run = run_summary(&ctx, &query, TASKS, Instant::now());
            let result = tokio::time::timeout(Duration::from_secs(20), run).await.expect("the query does not end");
            let err = result.unwrap_err().to_string();
            assert!(err.contains(expected), "{op:?} after {failure:?}: {err}");
        }
    }
}

/// A port that accepts connections and never answers (a frozen worker, another program): the query
/// ends with the address of that worker instead of waiting for it without a limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn silent_worker_fails_the_query_with_its_address() {
    let tmp = tempfile::tempdir().unwrap();
    let a = parquet_dir(&tmp.path().join("a"), 4_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}/", silent.local_addr().unwrap());
    let route = IndexRoute { dial_timeout: Duration::from_secs(1) };
    let options = options(&tmp.path().join("index"), ResultMode::Count);
    let ctx = coordinator_context_with(vec![address.parse().unwrap()], options, route).unwrap();
    let query = overlap(&a, &b);
    let run = run_summary(&ctx, &query, TASKS, Instant::now());
    let result = tokio::time::timeout(Duration::from_secs(20), run).await.expect("the query waits for a silent worker");
    let err = result.unwrap_err().to_string();
    assert!(err.contains(&address) && err.contains("did not answer"), "{err}");
}
