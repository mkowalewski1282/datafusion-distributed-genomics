//! The plan of a measured query is checked before it runs: datafusion-distributed returns the
//! plan of a query it did not distribute unchanged, and such a plan would compute everything in the
//! client's process, without any error.

use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedExec, NetworkBoundary, NetworkBoundaryExt, NetworkCoalesceExec};

/// `plan` runs on the workers in one stage of exactly `tasks` tasks.
pub fn check_distributed(plan: &Arc<dyn ExecutionPlan>, tasks: usize) -> Result<()> {
    if !plan.is::<DistributedExec>() {
        return plan_err!(
            "the query is not distributed: its plan ({}) would run in the client's process",
            plan.name()
        );
    }
    let mut stages = Vec::new();
    let mut other_boundaries = Vec::new();
    plan.apply(|node| {
        match node.downcast_ref::<NetworkCoalesceExec>() {
            Some(coalesce) => stages.push(coalesce.input_stage().task_count()),
            None if node.is_network_boundary() => other_boundaries.push(node.name().to_string()),
            None => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if stages != [tasks] || !other_boundaries.is_empty() {
        return plan_err!(
            "expected one stage of {tasks} tasks on the workers, got stages of {stages:?} tasks and \
             the exchanges {other_boundaries:?}"
        );
    }
    Ok(())
}
