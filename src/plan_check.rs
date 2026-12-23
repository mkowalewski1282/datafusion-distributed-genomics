//! The plan of a measured query is checked before it runs: datafusion-distributed returns the
//! plan of a query it did not distribute unchanged, and such a plan would compute everything in the
//! client's process, without any error.

use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DistributedExec, NetworkBoundary, NetworkBoundaryExt, NetworkBroadcastExec, NetworkCoalesceExec,
};
use genomics_interval_kernels::indexed_probe::IndexedProbeExec;
use genomics_interval_kernels::two_phase_merge::PartialMergeExec;
use genomics_interval_kernels::types::IndexMode;

/// `plan` runs on the workers in one stage of exactly `tasks` tasks, and the client neither reads the
/// input nor computes on it: above the stage there is only what combines the results of the tasks. In
/// index mode `broadcast`, and only then, the stage has one more below it: the task that builds the index.
pub fn check_distributed(plan: &Arc<dyn ExecutionPlan>, tasks: usize) -> Result<()> {
    if !plan.is::<DistributedExec>() {
        return plan_err!(
            "the query is not distributed: its plan ({}) would run in the client's process",
            plan.name()
        );
    }
    let mut stages = Vec::new();
    let mut other_boundaries = Vec::new();
    let mut index = Index::default();
    let mut in_client = Vec::new();
    plan.apply(|node| {
        if let Some(coalesce) = node.downcast_ref::<NetworkCoalesceExec>() {
            stages.push(coalesce.input_stage().task_count());
            return below_the_boundary(coalesce, &mut other_boundaries, &mut index);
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
    if index.sent_by_tasks != index.expected {
        return plan_err!(
            "expected the index from stages of {:?} tasks (index mode broadcast: one), got {:?}",
            index.expected,
            index.sent_by_tasks
        );
    }
    if !in_client.is_empty() {
        return plan_err!("a part of the operation would run in the client's process: {in_client:?}");
    }
    Ok(())
}

/// Where the probe stage gets a broadcast index from: the number of tasks of every stage that sends one.
#[derive(Default)]
struct Index {
    expected: Vec<usize>,
    sent_by_tasks: Vec<usize>,
}

/// Inside the stage only a broadcast of the index is expected; the rest of the stage is not looked at.
fn below_the_boundary(
    stage: &NetworkCoalesceExec,
    exchanges: &mut Vec<String>,
    index: &mut Index,
) -> Result<TreeNodeRecursion> {
    for child in stage.children() {
        child.apply(|node| {
            if let Some(probe) = node.downcast_ref::<IndexedProbeExec>()
                && probe.index_mode == IndexMode::Broadcast
            {
                index.expected.push(1);
            }
            if let Some(broadcast) = node.downcast_ref::<NetworkBroadcastExec>() {
                index.sent_by_tasks.push(broadcast.input_stage().task_count());
            } else if node.is_network_boundary() {
                exchanges.push(node.name().to_string());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(TreeNodeRecursion::Jump)
}
