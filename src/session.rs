//! The coordinator's session, a worker, and running a query whose result stays with the tasks.

use std::sync::Arc;
use std::time::Instant;

use datafusion::common::{Result, exec_err};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::physical_plan::{ExecutionPlan, execute_stream};
use datafusion::prelude::SessionContext;
use datafusion_distributed::{
    DistributedExt, DistributedTaskContext, SessionStateBuilderExt, Worker, WorkerQueryContext, WorkerResolver,
};
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use genomics_interval_kernels::datafusion_bio_function_ranges::{BioConfig, BioSessionExt};
use genomics_interval_kernels::distributed::bench::{SummaryTotals, add_up_summary_rows};
use genomics_interval_kernels::distributed::bio_phys_codec::BioRangesPhysicalCodec;
use genomics_interval_kernels::distributed::config::bio_session_config;
use genomics_interval_kernels::distributed::dist_options::DistOptions;
use genomics_interval_kernels::distributed::dist_payload::{DistOp, DistOpCodec};
use genomics_interval_kernels::distributed::dist_udtf::DistTableFunction;
use genomics_interval_kernels::distributed::scenario::Scenario;
use genomics_interval_kernels::task_label::TaskLabel;
use url::Url;

use crate::handlers::{IndexRoute, desired_task_count, scale_up_leaf};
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
    // As Ballista's own settings do: the parts of the probe input are the parallelism, a
    // round-robin repartition above them would only mix them.
    let config = bio_session_config().with_round_robin_repartition(false);
    let tasks = config.target_partitions();
    let bio = SessionContext::new_with_bio(config).state();
    let state = SessionStateBuilder::new_from_existing(bio)
        .with_distributed_worker_resolver(Workers(workers))
        .with_distributed_planner()
        .with_distributed_user_codec_arc(physical_codec())
        .with_distributed_desired_task_count_handler(desired_task_count)
        .with_distributed_scale_up_leaf_node_handler(scale_up_leaf)
        .with_distributed_route_task_handler(IndexRoute)
        // Only the summary rows and the partial results of merge cross the network, on one host:
        // compressing them saves nothing (ballista-genomics does not compress its shuffle either).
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
    Ok(builder.with_config(config).with_distributed_user_codec_arc(physical_codec()).build())
}

/// The plan of `sql`, checked to run on the workers in `tasks` tasks.
pub async fn distributed_plan(ctx: &SessionContext, sql: &str, tasks: usize) -> Result<Arc<dyn ExecutionPlan>> {
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    check_distributed(&plan, tasks)?;
    Ok(plan)
}

/// Runs `scenario` in a result mode that leaves the result with the tasks and adds up their
/// summary rows; `t0` is the start of the clock (taken before this call: planning is part of the
/// query).
///
/// In datafusion-distributed 5.0.0 a task that panics ends its stream like a task that finished, so
/// the number of summary rows is checked: a task that did not return its row is an error.
pub async fn run_summary(ctx: &SessionContext, scenario: &Scenario, tasks: usize, t0: Instant) -> Result<SummaryTotals> {
    let plan = distributed_plan(ctx, &scenario.result_mode_sql(), tasks).await?;
    let totals = add_up_summary_rows(execute_stream(plan, ctx.task_ctx())?, t0).await?;
    if totals.summary_rows != tasks {
        return exec_err!("{} of {tasks} tasks returned a summary row", totals.summary_rows);
    }
    Ok(totals)
}

#[cfg(test)]
mod tests {
    use super::*;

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
