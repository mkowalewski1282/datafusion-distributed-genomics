//! A task that fails on a worker fails the query: an error, never a result without its rows.

mod support;

use std::time::{Duration, Instant};

use datafusion_distributed_genomics::handlers::IndexRoute;
use datafusion_distributed_genomics::session::{coordinator_context, coordinator_context_with, run_summary};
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
