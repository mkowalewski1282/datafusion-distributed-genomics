//! A task that fails on a worker fails the query: an error, never a result without its rows.

mod support;

use std::time::Instant;

use datafusion_distributed_genomics::session::{coordinator_context, run_summary};
use genomics_interval_kernels::test_util::parquet_dir;
use genomics_interval_kernels::types::ResultMode;

use support::{Failure, TASKS, options, overlap, start_failing_workers};

/// Overlap with the second task failing after its first batch; the error of the query.
async fn error_of_the_query(failure: Failure) -> String {
    let tmp = tempfile::tempdir().unwrap();
    // Several batches in every part, so that the failure comes in the middle of a part.
    let a = parquet_dir(&tmp.path().join("a"), 200_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    let workers = start_failing_workers(2, failure).await;
    let ctx = coordinator_context(workers.urls(), options(&tmp.path().join("index"), ResultMode::Count)).unwrap();
    match run_summary(&ctx, &overlap(&a, &b), TASKS, Instant::now()).await {
        Ok(totals) => panic!("the query returned {totals:?} although a task failed"),
        Err(e) => e.to_string(),
    }
}

/// datafusion-distributed 5.0.0 ends the stream of a panicking task like the stream of a finished
/// one; the missing summary row is what tells them apart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn panicking_task_fails_the_query() {
    let err = error_of_the_query(Failure::Panic).await;
    assert!(err.contains("3 of 4 tasks returned a summary row"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failing_task_fails_the_query_with_its_error() {
    let err = error_of_the_query(Failure::Error).await;
    assert!(err.contains("the disk of the worker is gone"), "{err}");
}
