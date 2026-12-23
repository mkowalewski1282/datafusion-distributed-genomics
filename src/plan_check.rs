//! The plan of a measured query is checked before it runs: datafusion-distributed returns the
//! plan of a query it did not distribute unchanged, and such a plan would compute everything in the
//! client's process, without any error.

use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedExec, NetworkBoundary, NetworkBoundaryExt, NetworkCoalesceExec};
use genomics_interval_kernels::indexed_probe::IndexedProbeExec;
use genomics_interval_kernels::two_phase_merge::PartialMergeExec;

/// `plan` runs on the workers in one stage of exactly `tasks` tasks, and the client neither reads the
/// input nor computes on it: above the stage there is only what combines the results of the tasks.
pub fn check_distributed(plan: &Arc<dyn ExecutionPlan>, tasks: usize) -> Result<()> {
    if !plan.is::<DistributedExec>() {
        return plan_err!(
            "the query is not distributed: its plan ({}) would run in the client's process",
            plan.name()
        );
    }
    let mut stages = Vec::new();
    let mut other_boundaries = Vec::new();
    let mut in_client = Vec::new();
    plan.apply(|node| {
        if let Some(coalesce) = node.downcast_ref::<NetworkCoalesceExec>() {
            stages.push(coalesce.input_stage().task_count());
            return below_the_boundary(coalesce, &mut other_boundaries);
        }
        if node.is_network_boundary() {
            other_boundaries.push(node.name().to_string());
        } else if node.children().is_empty() || node.is::<IndexedProbeExec>() || node.is::<PartialMergeExec>() {
            in_client.push(node.name().to_string());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if stages != [tasks] || !other_boundaries.is_empty() {
        return plan_err!(
            "expected one stage of {tasks} tasks on the workers, got stages of {stages:?} tasks and \
             the exchanges {other_boundaries:?}"
        );
    }
    if !in_client.is_empty() {
        return plan_err!("a part of the operation would run in the client's process: {in_client:?}");
    }
    Ok(())
}

/// Another exchange inside the stage is not expected either; the rest of the stage is not looked at.
fn below_the_boundary(stage: &NetworkCoalesceExec, exchanges: &mut Vec<String>) -> Result<TreeNodeRecursion> {
    for child in stage.children() {
        child.apply(|node| {
            if node.is_network_boundary() {
                exchanges.push(node.name().to_string());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(TreeNodeRecursion::Jump)
}
