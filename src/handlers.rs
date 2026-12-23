//! The decisions datafusion-distributed leaves to its user: how many tasks a stage has, which part
//! of the input each of them reads, and on which worker it runs.
//!
//! The probe scan of an operation is planned in N equal row ranges (`row_range.rs` of
//! genomics-interval-kernels, N = `BIO_TARGET_PARTITIONS`), the same split as in ballista-genomics.
//! The stage above it gets exactly N tasks of one partition each: task k reads range k and runs on
//! worker `k mod P`. The defaults of datafusion-distributed differ in all three: the number of
//! tasks follows the size of the files, a task has several partitions, and the first worker is
//! random.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use datafusion::common::{Result, exec_err, plan_err};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DesiredTaskCountEvent, DesiredTaskCountEventResponse, DistributedLeafExec, RouteTaskEvent,
    RouteTaskEventResponse, RouteTaskHandler, ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse,
};
use genomics_interval_kernels::distributed::row_range::single_partition_scans;
use genomics_interval_kernels::index_build::IndexBuildExec;

/// The probe scan of an operation split into one scan per task; `None` for a node that is not a
/// file scan, an error for a file scan without row ranges (a CSV input: it would otherwise be
/// planned as one task, in the client's process).
fn probe_scans(plan: &Arc<dyn ExecutionPlan>) -> Option<Result<Vec<Arc<dyn ExecutionPlan>>>> {
    if let Some(scans) = single_partition_scans(plan) {
        return Some(scans);
    }
    let scan = plan.downcast_ref::<DataSourceExec>()?.data_source().downcast_ref::<FileScanConfig>()?;
    Some(plan_err!(
        "the distributed probe input needs Parquet files, got a {} scan",
        scan.file_source().file_type()
    ))
}

/// Exactly one task per planned part of the probe input, and one for an index that is broadcast.
pub fn desired_task_count(event: DesiredTaskCountEvent) -> Option<Result<DesiredTaskCountEventResponse>> {
    if event.plan.is::<IndexBuildExec>() {
        return Some(Ok(DesiredTaskCountEventResponse::exact(NonZeroUsize::MIN, 1.0)));
    }
    let tasks = match probe_scans(event.plan)? {
        Ok(scans) => scans.len(),
        Err(e) => return Some(Err(e)),
    };
    Some(match NonZeroUsize::new(tasks) {
        Some(tasks) => Ok(DesiredTaskCountEventResponse::exact(tasks, tasks.get() as f64)),
        None => plan_err!("the probe input has no parts"),
    })
}

/// The scan of part k for task k.
pub fn scale_up_leaf(event: ScaleUpLeafNodeEvent) -> Option<Result<ScaleUpLeafNodeEventResponse>> {
    let scans = match probe_scans(event.plan)? {
        Ok(scans) => scans,
        Err(e) => return Some(Err(e)),
    };
    if scans.len() != event.task_count {
        return Some(plan_err!("{} tasks planned for {} parts of the probe input", event.task_count, scans.len()));
    }
    Some(
        DistributedLeafExec::try_new(Arc::clone(event.plan), scans)
            .map(|leaf| ScaleUpLeafNodeEventResponse::new(Arc::new(leaf))),
    )
}

/// Task k runs on worker `k mod P`. One connection attempt: a worker that does not answer is an
/// error of the query, not a reason to put its task on another worker (two tasks on one CPU would
/// be measured as if they had one each).
///
/// datafusion-distributed waits for a connected worker without a limit; here a worker has
/// `dial_timeout` to accept its task (decode the plan, before anything is computed).
pub struct IndexRoute {
    pub dial_timeout: Duration,
}

/// Generous: a worker on one CPU answers between the steps of the queries it is already running, and
/// building an index is one such step (seconds for the largest inputs).
pub const DIAL_TIMEOUT: Duration = Duration::from_secs(60);

impl Default for IndexRoute {
    fn default() -> Self {
        Self { dial_timeout: DIAL_TIMEOUT }
    }
}

#[async_trait]
impl RouteTaskHandler for IndexRoute {
    async fn handle(&self, event: RouteTaskEvent<'_>) -> Option<Result<RouteTaskEventResponse>> {
        let urls = match event.worker_resolver.get_urls() {
            Ok(urls) if urls.is_empty() => return Some(exec_err!("no workers")),
            Ok(urls) => urls,
            Err(e) => return Some(Err(e)),
        };
        let url = urls[event.task_key.task_number % urls.len()].clone();
        let dialed = tokio::time::timeout(self.dial_timeout, event.dialer.dial(url.clone())).await;
        Some(dialed.unwrap_or_else(|_| {
            exec_err!("the worker on {url} did not answer within {} s", self.dial_timeout.as_secs())
        }))
    }
}
