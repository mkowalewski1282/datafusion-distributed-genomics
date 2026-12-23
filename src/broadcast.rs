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
//! genomics-interval-kernels).
//!
//! `BroadcastExec` has no limit on what it holds: a chunk stays in the memory of the building worker
//! until every task has read it or dropped its stream. The tasks that do not write the file drop theirs
//! before they start to wait, so what is held is what the writing tasks have not read yet.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::BroadcastExec;
use genomics_interval_kernels::index_build::IndexBuildExec;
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
