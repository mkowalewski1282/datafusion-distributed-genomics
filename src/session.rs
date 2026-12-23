//! The coordinator's session, a worker, and running a query whose result stays with the tasks.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::common::{DataFusionError, Result, exec_err, plan_err};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::physical_plan::{ExecutionPlan, collect, execute_stream};
use datafusion::prelude::SessionContext;
use datafusion_distributed::{
    DistributedExt, DistributedGetterExt, DistributedTaskContext, SessionStateBuilderExt, Worker, WorkerPlanRewriteEvent,
    WorkerPlanRewriteEventResponse, WorkerQueryContext, WorkerResolver,
};
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use genomics_interval_kernels::datafusion_bio_function_ranges::{BioConfig, BioSessionExt};
use genomics_interval_kernels::distributed::bench::{
    Report, SummaryTotals, add_up_summary_rows, collect_result, explain_text,
};
use genomics_interval_kernels::distributed::bio_phys_codec::BioRangesPhysicalCodec;
use genomics_interval_kernels::distributed::config::bio_session_config;
use genomics_interval_kernels::distributed::dist_options::DistOptions;
use genomics_interval_kernels::distributed::dist_payload::{DistOp, DistOpCodec};
use genomics_interval_kernels::distributed::dist_udtf::DistTableFunction;
use genomics_interval_kernels::distributed::scenario::Scenario;
use genomics_interval_kernels::session::is_parquet_source;
use genomics_interval_kernels::task_label::TaskLabel;
use url::Url;

use crate::broadcast::{BroadcastIndex, own_index_dir, remove_index_file};
use crate::connections::Connections;
use crate::handlers::{IndexRoute, desired_task_count, scale_up_leaf};
use crate::merge_rows::ExpectMergeRows;
use crate::plan_check::check_distributed;

/// The addresses of the workers: `http://<host>:<port>`, separated by commas. Task k runs on
/// worker `k mod P`, in this order.
pub const WORKERS_ENV: &str = "DFD_WORKERS";

/// The workers of `DFD_WORKERS`.
pub fn worker_urls() -> std::result::Result<Vec<Url>, String> {
    parse_worker_urls(&std::env::var(WORKERS_ENV).unwrap_or_default())
}

fn parse_worker_urls(value: &str) -> std::result::Result<Vec<Url>, String> {
    if value.is_empty() {
        return Err(format!("{WORKERS_ENV}: expected the addresses of the workers (http://HOST:PORT,...)"));
    }
    value
        .split(',')
        .map(|address| {
            Url::parse(address)
                .ok()
                .filter(|url| {
                    url.scheme() == "http" && url.has_host() && url.port().is_some() && url.path() == "/"
                })
                .ok_or_else(|| format!("{WORKERS_ENV}: expected http://HOST:PORT, got {address:?}"))
        })
        .collect()
}

/// The codec of the plans sent to the workers: the nodes of the operations; the nodes of
/// datafusion-distributed are encoded by its own codec, which it puts before this one.
pub fn physical_codec() -> Arc<dyn PhysicalExtensionCodec> {
    Arc::new(BioRangesPhysicalCodec::default())
}

struct Workers(Vec<Url>);

impl WorkerResolver for Workers {
    fn get_urls(&self) -> Result<Vec<Url>> {
        Ok(self.0.clone())
    }
}

/// The session of the client, which is the coordinator: a bio session (its planner stays inside the
/// distributed one) with the `dist_*` table functions, `workers` and the handlers of this crate.
/// A stage has `BIO_TARGET_PARTITIONS` tasks.
pub fn coordinator_context(workers: Vec<Url>, options: DistOptions) -> Result<SessionContext> {
    coordinator_context_with(workers, options, IndexRoute::default())
}

/// `coordinator_context` with the given routing (its time limit).
pub fn coordinator_context_with(workers: Vec<Url>, options: DistOptions, route: IndexRoute) -> Result<SessionContext> {
    // As Ballista's own settings do: the parts of the probe input are the parallelism, a
    // round-robin repartition above them would only mix them.
    let config = bio_session_config().with_round_robin_repartition(false);
    let tasks = config.target_partitions();
    let bio = SessionContext::new_with_bio(config).state();
    let state = SessionStateBuilder::new_from_existing(bio)
        .with_physical_optimizer_rule(Arc::new(ExpectMergeRows))
        .with_physical_optimizer_rule(Arc::new(BroadcastIndex))
        .with_distributed_channel_resolver(Connections::new(&workers, tasks))
        .with_distributed_worker_resolver(Workers(workers))
        .with_distributed_planner()
        .with_distributed_user_codec_arc(physical_codec())
        .with_distributed_desired_task_count_handler(desired_task_count)
        .with_distributed_scale_up_leaf_node_handler(scale_up_leaf)
        .with_distributed_route_task_handler(route)
        // Only the summary rows, the partial results of merge and a broadcast index cross the network,
        // on one host: compressing them saves nothing (ballista-genomics does not compress its shuffle
        // either).
        .with_distributed_compression(None)?
        // The number of tasks is the planned one, not one chosen while the query runs.
        .with_distributed_dynamic_task_count(false)?
        // More tasks than workers are allowed (the default limit is the number of workers).
        .with_distributed_max_tasks_per_stage(tasks)?
        .with_distributed_metrics_collection(true)?
        .build();
    let ctx = SessionContext::new_with_state(state);
    for op in DistOp::ALL {
        ctx.register_udtf(op.udtf_name(), Arc::new(DistTableFunction::new(op, options.clone())));
    }
    Ok(ctx)
}

/// A worker: a gRPC service that runs the tasks the coordinator sends it.
///
/// Every task gets a `RuntimeEnv` of its own, as in ballista-genomics: a shared one would keep the
/// Parquet footers read by earlier queries, and a measured query would start with a warm cache.
pub fn worker() -> Worker {
    Worker::from_session_builder(worker_session)
}

/// A worker that receives a broadcast index into a directory of `host`, apart from workers with another
/// host name on the same machine (`own_index_dir`).
pub fn worker_on_host(host: String) -> Worker {
    Worker::from_session_builder(move |ctx: WorkerQueryContext| {
        let host = host.clone();
        async move {
            let state = worker_session(ctx).await?;
            let rewrite = move |event: WorkerPlanRewriteEvent<'_>| {
                Ok(WorkerPlanRewriteEventResponse::new(own_index_dir(event.plan, &host)?))
            };
            Ok(SessionStateBuilder::new_from_existing(state)
                .with_distributed_worker_plan_rewrite_handler(rewrite)
                .build())
        }
    })
}

/// The session of one task on a worker (`worker`).
pub async fn worker_session(ctx: WorkerQueryContext) -> Result<SessionState> {
    let mut builder = ctx.builder.with_runtime_env(Arc::new(RuntimeEnv::default()));
    let config = std::mem::take(builder.config()).unwrap_or_default();
    let config = config.with_option_extension(BioConfig::default());
    let config = match config.get_extension::<DistributedTaskContext>() {
        Some(task) => {
            tracing::info!("dfd_task index={} count={}", task.task_index, task.task_count);
            // datafusion-distributed does not set `TaskContext::task_id()`; the result nodes name
            // their files and streams after the label.
            config.with_extension(Arc::new(TaskLabel(format!("task-{}", task.task_index))))
        }
        None => config,
    };
    Ok(builder
        .with_config(config)
        .with_distributed_user_codec_arc(physical_codec())
        .with_distributed_task_finished_handler(remove_index_file)
        .build())
}

/// The plan of `sql`, checked to run on the workers in `tasks` tasks.
pub async fn distributed_plan(ctx: &SessionContext, sql: &str, tasks: usize) -> Result<Arc<dyn ExecutionPlan>> {
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    check_distributed(&plan, tasks)?;
    Ok(plan)
}

/// Every input must be Parquet: the probe input is split into row ranges of its files. Checked by the
/// paths, before planning (a missing path is reported by the planning).
fn check_parquet_inputs(scenario: &Scenario) -> Result<()> {
    for input in std::iter::once(&scenario.left).chain(&scenario.right) {
        let path = Path::new(input);
        if path.exists() && !is_parquet_source(path) {
            return plan_err!("a distributed operation needs Parquet files, got {input}");
        }
    }
    Ok(())
}

/// Runs `scenario` in a result mode that leaves the result with the tasks and adds up their
/// summary rows; `t0` is the start of the clock (taken before this call: planning and connecting to
/// the workers are parts of the query).
///
/// In datafusion-distributed 5.0.0 a task that panics ends its stream like a task that finished, so
/// the number of summary rows is checked: a task that did not return its row is an error.
pub async fn run_summary(ctx: &SessionContext, scenario: &Scenario, tasks: usize, t0: Instant) -> Result<SummaryTotals> {
    check_parquet_inputs(scenario)?;
    let totals = match summary_totals(ctx, scenario, tasks, t0).await {
        Ok(totals) => totals,
        Err(e) => return Err(with_dead_workers(ctx, e).await),
    };
    let expected = summary_rows(scenario.op, tasks);
    if totals.summary_rows != expected {
        return exec_err!("{} of {expected} tasks returned a summary row", totals.summary_rows);
    }
    Ok(totals)
}

/// The summary rows of a complete query: one per task of the last phase - for merge that is one,
/// computed in the client (its first phase is checked by `ExpectMergeRows`).
fn summary_rows(op: DistOp, tasks: usize) -> usize {
    if op == DistOp::Merge { 1 } else { tasks }
}

/// Runs `scenario` in result mode `full`: the whole result to the client, with `output` also into that
/// Parquet file.
///
/// For tests, which compare every row: nothing here tells the result of a panicked task from a
/// complete one.
pub async fn run_full(
    ctx: &SessionContext,
    scenario: &Scenario,
    tasks: usize,
    t0: Instant,
    output: Option<&str>,
) -> Result<Report> {
    check_parquet_inputs(scenario)?;
    let run = async {
        let plan = distributed_plan(ctx, &scenario.sql(), tasks).await?;
        collect_result(execute_stream(plan, ctx.task_ctx())?, t0, scenario.op, tasks, output).await
    };
    match run.await {
        Ok(report) => Ok(report),
        Err(e) => Err(with_dead_workers(ctx, e).await),
    }
}

/// The plan of `sql` with the metrics of its nodes, after running it (EXPLAIN ANALYZE).
pub async fn explain_analyze(ctx: &SessionContext, scenario: &Scenario, sql: &str, tasks: usize) -> Result<String> {
    check_parquet_inputs(scenario)?;
    let plan = ctx.sql(&format!("EXPLAIN ANALYZE {sql}")).await?.create_physical_plan().await?;
    match plan.children()[..] {
        [query] => check_distributed(query, tasks)?,
        _ => return plan_err!("EXPLAIN ANALYZE without a query: {}", plan.name()),
    }
    Ok(explain_text(&collect(plan, ctx.task_ctx()).await?))
}

async fn summary_totals(ctx: &SessionContext, scenario: &Scenario, tasks: usize, t0: Instant) -> Result<SummaryTotals> {
    let plan = distributed_plan(ctx, &scenario.result_mode_sql(), tasks).await?;
    add_up_summary_rows(execute_stream(plan, ctx.task_ctx())?, t0).await
}

/// `error` of a query with the addresses of the workers that no longer accept a connection: the error
/// of a broken connection (a killed worker) does not say whose it was.
async fn with_dead_workers(ctx: &SessionContext, error: DataFusionError) -> DataFusionError {
    let Ok(urls) = ctx.state().config().get_distributed_worker_resolver().and_then(|workers| workers.get_urls())
    else {
        return error;
    };
    let mut dead = Vec::new();
    for url in urls {
        let address = (url.host_str().unwrap_or_default(), url.port().unwrap_or_default());
        let connected = tokio::time::timeout(Duration::from_secs(1), tokio::net::TcpStream::connect(address)).await;
        if !matches!(connected, Ok(Ok(_))) {
            dead.push(url.as_str().trim_end_matches('/').to_string());
        }
    }
    if dead.is_empty() {
        return error;
    }
    error.context(format!("no connection to the workers {}", dead.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A runtime environment shared by the queries of a worker would keep the Parquet footers read by
    /// earlier ones: a measured query would start with a warm cache.
    #[tokio::test]
    async fn every_task_has_its_own_runtime_environment() {
        let shared = Arc::new(RuntimeEnv::default());
        let session = || {
            let builder = SessionStateBuilder::new().with_runtime_env(Arc::clone(&shared));
            worker_session(WorkerQueryContext { builder, ..Default::default() })
        };
        let (first, second) = (session().await.unwrap(), session().await.unwrap());
        assert!(!Arc::ptr_eq(first.runtime_env(), second.runtime_env()));
        assert!(!Arc::ptr_eq(first.runtime_env(), &shared));
    }

    #[test]
    fn worker_addresses_are_checked() {
        let urls = parse_worker_urls("http://127.0.0.1:9001,http://node-2:9002").unwrap();
        let addresses: Vec<&str> = urls.iter().map(Url::as_str).collect();
        assert_eq!(addresses, ["http://127.0.0.1:9001/", "http://node-2:9002/"]);
        for bad in ["", "127.0.0.1:9001", "http://127.0.0.1", "grpc://127.0.0.1:9001", "http://a:1,", "http://a:1/x"] {
            let err = parse_worker_urls(bad).unwrap_err();
            assert!(err.contains(WORKERS_ENV), "{bad:?}: {err}");
        }
    }
}
