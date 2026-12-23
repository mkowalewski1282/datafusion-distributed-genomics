//! The coordinator with workers in this process, each behind its own gRPC server.

mod support;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use datafusion::execution::SessionStateBuilder;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion::prelude::SessionContext;
use datafusion_distributed_genomics::plan_check::check_distributed;
use datafusion_distributed_genomics::session::{coordinator_context, run_summary};
use genomics_interval_kernels::indexed_probe::index_builds_in_process;
use genomics_interval_kernels::test_util::parquet_dir;
use genomics_interval_kernels::types::{DistOp, ResultMode};

use support::{
    HeldChunks, TASKS, broadcast, local_rows, merge, options, overlap, scenario, sorted_table, start_workers,
    start_workers_counting_chunks,
};

/// Held by every test that builds an index: `index_builds_in_process` counts the builds of the whole
/// test process, and its tests run in parallel.
static BUILDS_INDEXES: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn physical_plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overlap_count_runs_on_two_workers() {
    let _serial = BUILDS_INDEXES.lock().await;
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

/// Index mode `broadcast`: the index is built by one task of a stage of its own, and its bytes go to
/// every task of the probe stage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broadcast_index_is_built_in_a_stage_of_its_own() {
    let _serial = BUILDS_INDEXES.lock().await;
    let tmp = tempfile::tempdir().unwrap();
    let a = parquet_dir(&tmp.path().join("a"), 4_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 2_000, 9);
    for workers in [1, 2, 3] {
        let workers = start_workers(workers).await;
        for op in [DistOp::Overlap, DistOp::Nearest, DistOp::Coverage, DistOp::Subtract] {
            let scenario = scenario(op, &a, &b);
            let options = options(&tmp.path().join("index"), ResultMode::Count);
            let ctx = coordinator_context(workers.urls(), broadcast(options)).unwrap();
            let plan = physical_plan(&ctx, &scenario.result_mode_sql()).await;
            let text = displayable(plan.as_ref()).indent(false).to_string();
            check_distributed(&plan, TASKS).unwrap_or_else(|e| panic!("{op:?}: {e}\n{text}"));
            let nodes: Vec<&str> = text.lines().map(|line| line.trim().split(':').next().unwrap()).collect();
            let expected = [
                "DistributedExec", "CoalescePartitionsExec", "[Stage 2] => NetworkCoalesceExec", "ResultSinkExec",
                "IndexedProbeExec", "DistributedLeafExec", "[Stage 1] => NetworkBroadcastExec", "BroadcastExec",
                "IndexBuildExec",
            ];
            assert_eq!(nodes, expected, "{op:?}:\n{text}");
            let sent = format!("partitions_per_consumer=1, stage_partitions={TASKS}, input_tasks=1");
            assert!(text.contains(&sent), "{op:?}:\n{text}");

            let expected = local_rows(&scenario, &tmp.path().join("local_index")).await;
            let builds = index_builds_in_process();
            let run = run_summary(&ctx, &scenario, TASKS, Instant::now());
            let totals = tokio::time::timeout(Duration::from_secs(30), run).await.expect("the query does not end").unwrap();
            assert_eq!((totals.rows, totals.summary_rows), (expected, TASKS), "{op:?}");
            assert_eq!(index_builds_in_process() - builds, 1, "{op:?}");
            // Removed by the workers: the client can reach only the directories of its own host, and here
            // it does not remove any (`dfd_bench_client` does).
            let index_dir = tmp.path().join("index");
            let deadline = Instant::now() + Duration::from_secs(10);
            while std::fs::read_dir(&index_dir).unwrap().next().is_some() {
                assert!(Instant::now() < deadline, "{op:?}: the index is still in {}", index_dir.display());
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }
}

/// The sender keeps a chunk until every task has read it or let go of its stream. Only one task on the
/// host reads the index, so the others have to let go in a way the sender notices, or it holds the whole
/// index until the query ends. (The chunks are sent more slowly than they are read: with a faster sender
/// the ones not read yet add up.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sender_notices_the_tasks_that_let_go() {
    let _serial = BUILDS_INDEXES.lock().await;
    let tmp = tempfile::tempdir().unwrap();
    let a = parquet_dir(&tmp.path().join("a"), 4_000, 1);
    let b = parquet_dir(&tmp.path().join("b"), 20_000, 9);
    for round in 0..3 {
        let held = Arc::new(HeldChunks::default());
        let workers = start_workers_counting_chunks(4, Arc::clone(&held)).await;
        let options = broadcast(options(&tmp.path().join("index"), ResultMode::Count));
        let ctx = coordinator_context(workers.urls(), options).unwrap();
        run_summary(&ctx, &scenario(DistOp::Nearest, &a, &b), TASKS, Instant::now()).await.unwrap();
        let (sent, most) = (held.sent.load(Ordering::SeqCst), held.most.load(Ordering::SeqCst));
        assert!(sent > 80, "round {round}: only {sent} chunks");
        assert!(most < sent / 2, "round {round}: the sender held {most} of {sent} chunks");
    }
}

/// Without the stage that builds the index the tasks would fail one by one; the plan is refused before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broadcast_plan_without_its_index_stage_is_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let scenario = overlap(&parquet_dir(&tmp.path().join("a"), 400, 1), &parquet_dir(&tmp.path().join("b"), 200, 9));
    let workers = start_workers(2).await;
    let options = broadcast(options(tmp.path(), ResultMode::Count));
    let state = coordinator_context(workers.urls(), options).unwrap().state();
    let rules = state.physical_optimizers().iter().filter(|rule| rule.name() != "broadcast_index").cloned().collect();
    let state = SessionStateBuilder::new_from_existing(state.clone()).with_physical_optimizer_rules(rules).build();
    let plan = physical_plan(&SessionContext::new_with_state(state), &scenario.result_mode_sql()).await;
    let err = check_distributed(&plan, TASKS).unwrap_err().to_string();
    assert!(err.contains("expected the index"), "{err}");
}

/// Merge has no index: the mode changes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merge_ignores_the_broadcast_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let scenario = merge(&parquet_dir(&tmp.path().join("a"), 4_000, 1));
    let workers = start_workers(2).await;
    let options = options(tmp.path(), ResultMode::Count);
    let mut plans = Vec::new();
    for options in [options.clone(), broadcast(options)] {
        let ctx = coordinator_context(workers.urls(), options).unwrap();
        let plan = physical_plan(&ctx, &scenario.result_mode_sql()).await;
        check_distributed(&plan, TASKS).unwrap();
        plans.push(displayable(plan.as_ref()).indent(false).to_string());
    }
    assert_eq!(plans[0], plans[1]);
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
