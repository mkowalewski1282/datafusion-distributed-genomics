//! Index mode `broadcast`: the index of a query built once, by one task, and sent to every task of
//! the probe stage.
//!
//! ```text
//! IndexBuildExec (1 task, worker 0) -> BroadcastExec ==> NetworkBroadcastExec -> IndexedProbeExec (N tasks)
//! ```
//!
//! In mode `shared` the first task on the workers' common file system builds the index there. Here the
//! workers may be on different hosts: one task per host writes the bytes it receives to a file that the
//! others on that host map, and `BIO_INDEX_DIR` is a directory of each host (`index_build.rs` of
//! genomics-interval-kernels). The task that writes the file is the first one that asks; on the host of
//! worker 0 that is usually the one of worker 0, which gets the chunks in memory, so with all workers on
//! one host nothing goes over the network. Workers with different host names (`dfd_worker --host`) keep
//! their files apart (`own_index_dir`): a cluster on one machine.
//!
//! `BroadcastExec` has no limit on what it holds. A chunk stays in the memory of the building worker until
//! every task has read it or dropped its stream, and is then forgotten only when a later chunk comes or a
//! stream ends. The tasks that do not write the file drop their streams before they start to wait, so that
//! only the writing ones hold anything back. Building is faster than sending over a network: while remote
//! hosts receive, the building worker may hold the whole serialized index once more.
//!
//! The worker removes the file when the query ends (`remove_index_file`), since the client reaches only the
//! directories of its own host.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion_distributed::{BroadcastExec, TaskFinishedEvent, TaskFinishedEventResponse};
use genomics_interval_kernels::index_build::IndexBuildExec;
use genomics_interval_kernels::index_registry::query_dir;
use genomics_interval_kernels::indexed_probe::IndexedProbeExec;
use genomics_interval_kernels::types::IndexMode;

/// Gives every `IndexedProbeExec` in index mode `broadcast` its index input. One of the last physical
/// optimizer rules: the planner of datafusion-distributed then makes a stage below `BroadcastExec` and
/// sets the number of tasks it sends to.
#[derive(Debug, Default)]
pub struct BroadcastIndex;

impl PhysicalOptimizerRule for BroadcastIndex {
    fn optimize(&self, plan: Arc<dyn ExecutionPlan>, _config: &ConfigOptions) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some(probe) = node.downcast_ref::<IndexedProbeExec>() else {
                return Ok(Transformed::no(node));
            };
            if probe.index_mode != IndexMode::Broadcast || probe.index_input.is_some() {
                return Ok(Transformed::no(node));
            }
            let build = IndexBuildExec::new(
                probe.op,
                probe.indexed.clone(),
                probe.indexed_cols.clone(),
                Arc::clone(&probe.template),
            );
            let broadcast = Arc::new(BroadcastExec::new(Arc::new(build), 1));
            Ok(Transformed::yes(Arc::new(probe.with_index_input(broadcast)?)))
        })
        .data()
    }

    fn name(&self) -> &str {
        "broadcast_index"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The plan of a task on the host `host`: a broadcast index goes to a directory of that host inside the
/// index directory of the query, which the client removes as a whole. In the other index modes the
/// file belongs to all workers.
pub fn own_index_dir(plan: Arc<dyn ExecutionPlan>, host: &str) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some(probe) = node.downcast_ref::<IndexedProbeExec>() else {
            return Ok(Transformed::no(node));
        };
        let (IndexMode::Broadcast, Some(index_input)) = (probe.index_mode, &probe.index_input) else {
            return Ok(Transformed::no(node));
        };
        let own = IndexedProbeExec::try_new(
            probe.op,
            probe.query_id,
            probe.index_mode,
            query_dir(&probe.index_dir, probe.query_id).join(host),
            probe.indexed.clone(),
            probe.indexed_cols.clone(),
            Arc::clone(&probe.probe),
            probe.probe_cols.clone(),
            Arc::clone(&probe.schema),
            Arc::clone(&probe.template),
        )?;
        Ok(Transformed::yes(Arc::new(own.with_index_input(Arc::clone(index_input))?)))
    })
    .data()
}

/// Removes the index a finished task received, with the directories made for it. For every task when its
/// query ends, also when the client was killed (datafusion-distributed calls it as the coordinator closes
/// its channel to the task); the first one on the host finds the file. The processes that map it keep its
/// memory until their next query, so nothing is freed, or waited for, inside the time of the query.
pub fn remove_index_file(event: TaskFinishedEvent<'_>) -> Result<TaskFinishedEventResponse> {
    event.plan.apply(|node| {
        if let Some(probe) = node.downcast_ref::<IndexedProbeExec>()
            && probe.index_mode == IndexMode::Broadcast
        {
            let query = query_dir(&probe.index_dir, probe.query_id);
            // Removed already, by another task or by the client.
            let _ = std::fs::remove_dir_all(&query);
            // `own_index_dir`: `<index dir>/<query>/<host>/<query>`. Other hosts may still be there.
            if let Some(outer) = probe.index_dir.parent().filter(|dir| dir.file_name() == query.file_name()) {
                let _ = std::fs::remove_dir(&probe.index_dir).and_then(|()| std::fs::remove_dir(outer));
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(TaskFinishedEventResponse::new(MetricsSet::new()))
}

/// A host name becomes the name of a directory.
pub fn check_host_name(name: String) -> std::result::Result<String, String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    if name.is_empty() || name.starts_with('.') || !name.chars().all(allowed) {
        return Err(format!("--host: expected letters, digits, '-', '_' and '.', got {name:?}"));
    }
    Ok(name)
}
