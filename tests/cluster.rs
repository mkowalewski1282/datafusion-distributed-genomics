//! The coordinator with workers in this process, each behind its own gRPC server.

mod support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion_distributed_genomics::plan_check::check_distributed;
use datafusion_distributed_genomics::session::{coordinator_context, run_summary};
use genomics_interval_kernels::indexed_probe::index_builds_in_process;
use genomics_interval_kernels::test_util::parquet_dir;
use genomics_interval_kernels::types::ResultMode;

use support::{TASKS, local_rows, merge, options, overlap, sorted_table, start_workers};

async fn physical_plan(ctx: &datafusion::prelude::SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overlap_count_runs_on_two_workers() {
    let tmp = tempfile::tempdir().unwrap();
    let a = parquet_dir(&tmp.path().join("a"), 4_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    let scenario = overlap(&a, &b);
    let workers = start_workers(2).await;
    let options = options(&tmp.path().join("index"), ResultMode::Count);
    let ctx = coordinator_context(workers.urls(), options).unwrap();

    let plan = physical_plan(&ctx, &scenario.result_mode_sql()).await;
    let text = displayable(plan.as_ref()).indent(false).to_string();
    check_distributed(&plan, TASKS).unwrap_or_else(|e| panic!("{e}\n{text}"));
    // The whole operation is below the network boundary; the client only collects the rows.
    let nodes: Vec<&str> = text.lines().map(|line| line.trim().split(':').next().unwrap()).collect();
    let expected = [
        "DistributedExec", "CoalescePartitionsExec", "[Stage 1] => NetworkCoalesceExec", "ResultSinkExec",
        "IndexedProbeExec", "DistributedLeafExec",
    ];
    assert_eq!(nodes, expected, "{text}");
    // Asking for another number of tasks than the plan has is an error.
    assert!(check_distributed(&plan, TASKS + 1).is_err());

    let expected = local_rows(&scenario, &tmp.path().join("local_index")).await;
    assert!(expected > 0);
    let builds = index_builds_in_process();
    let totals =
        run_summary(&ctx, &scenario, TASKS, std::time::Instant::now()).await.unwrap();
    assert_eq!(totals.rows, expected);
    // One summary row per task, one index for both.
    assert_eq!(totals.summary_rows, TASKS);
    assert_eq!(index_builds_in_process() - builds, 1);
}

/// A plan that datafusion-distributed left local (the whole query in the client's process) must
/// not be measured as a distributed one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_plan_is_rejected() {
    let workers = start_workers(2).await;
    let tmp = tempfile::tempdir().unwrap();
    let ctx = coordinator_context(workers.urls(), options(tmp.path(), ResultMode::Count)).unwrap();
    let plan = physical_plan(&ctx, "SELECT 1").await;
    let err = check_distributed(&plan, TASKS).unwrap_err().to_string();
    assert!(err.contains("not distributed"), "{err}");
}

/// The probe input is split into row ranges of Parquet files; a CSV input has no such split. A CSV
/// file on either side is named in the error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn csv_probe_is_rejected() {
    let workers = start_workers(2).await;
    let tmp = tempfile::tempdir().unwrap();
    let csv = |name: &str| {
        let path = tmp.path().join(name);
        std::fs::write(&path, "contig,pos_start,pos_end\nchr1,1,10\nchr1,5,20\n").unwrap();
        path.to_string_lossy().into_owned()
    };
    let parquet = parquet_dir(&tmp.path().join("parquet"), 400, 1);
    let csv = csv("input.csv");
    let ctx = coordinator_context(workers.urls(), options(tmp.path(), ResultMode::Count)).unwrap();
    for scenario in [overlap(&csv, &csv), overlap(&csv, &parquet), overlap(&parquet, &csv)] {
        let err = run_summary(&ctx, &scenario, TASKS, std::time::Instant::now()).await.unwrap_err().to_string();
        assert!(err.contains("needs Parquet") && err.contains(&csv), "{scenario:?}: {err}");
    }
}

/// Merge: the first phase on the workers, the last one in the client with the number of input rows
/// its partial results must count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merge_counts_every_input_row() {
    let tmp = tempfile::tempdir().unwrap();
    let scenario = merge(&parquet_dir(&tmp.path().join("a"), 4_000, 1));
    let workers = start_workers(2).await;
    let ctx = coordinator_context(workers.urls(), options(tmp.path(), ResultMode::Count)).unwrap();
    let plan = physical_plan(&ctx, &scenario.result_mode_sql()).await;
    let text = displayable(plan.as_ref()).indent(false).to_string();
    check_distributed(&plan, TASKS).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let line = |node: &str| text.lines().position(|line| line.contains(node)).unwrap_or_else(|| panic!("{node}\n{text}"));
    assert!(text.contains("FinalMergeExec: min_dist=0, strict=true, expected_rows=4000"), "{text}");
    assert!(line("FinalMergeExec") < line("NetworkCoalesceExec"), "{text}");
    assert!(line("NetworkCoalesceExec") < line("PartialMergeExec"), "{text}");
    let totals = run_summary(&ctx, &scenario, TASKS, std::time::Instant::now()).await.unwrap();
    assert_eq!(totals.summary_rows, 1);
    assert_eq!(totals.rows, local_rows(&scenario, tmp.path()).await);
}

/// Every task of the stage on one worker, so on one connection. On an input sorted by position merge
/// reads the partial results of one task after another, and the client stops reading a task whose
/// buffer is full: what such tasks have in flight must not use up the connection, or the task whose
/// rows merge is waiting for never sends them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merge_with_every_task_on_one_worker_ends() {
    // About 10 MB of partial results per task, several times the window of a stream.
    let rows = 1_000_000;
    let tmp = tempfile::tempdir().unwrap();
    let scenario = merge(&sorted_table(&tmp.path().join("a"), rows));
    let workers = start_workers(1).await;
    let ctx = coordinator_context(workers.urls(), options(tmp.path(), ResultMode::Count)).unwrap();
    // The default buffer is 64 MiB per task; a small one gives the same state with little data.
    ctx.sql("SET distributed.worker_connection_buffer_budget_bytes = 65536").await.unwrap();
    let totals = tokio::time::timeout(Duration::from_secs(40), run_summary(&ctx, &scenario, TASKS, Instant::now()))
        .await
        .expect("merge does not end")
        .unwrap();
    assert_eq!(totals.rows, rows as u64);
}
