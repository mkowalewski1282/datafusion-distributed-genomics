//! Merge knows how many input rows its partial results must count.
//!
//! For the other operations a missing task shows in the number of summary rows. The summary row of
//! merge is computed in the client, above its last phase, and says nothing about the tasks of the
//! first phase - and datafusion-distributed 5.0.0 ends the stream of a panicking task like the stream
//! of a finished one. So the last phase gets the number of rows of the input, known from the Parquet
//! footers since the scan was planned, and fails when the partial results count fewer.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Result, plan_err};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use genomics_interval_kernels::distributed::row_range::planned_rows;
use genomics_interval_kernels::two_phase_merge::FinalMergeExec;

/// Sets `FinalMergeExec::expected_rows` to the rows of the scan below it. The last of the physical
/// optimizer rules: after it the plan is only cut into stages.
#[derive(Debug, Default)]
pub struct ExpectMergeRows;

impl PhysicalOptimizerRule for ExpectMergeRows {
    fn optimize(&self, plan: Arc<dyn ExecutionPlan>, _config: &ConfigOptions) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some(merge) = node.downcast_ref::<FinalMergeExec>() else {
                return Ok(Transformed::no(node));
            };
            // Without the number of rows the check would be off without a word.
            let Some(rows) = planned_rows(&node) else {
                return plan_err!("merge: the number of input rows is not known (it needs Parquet files)");
            };
            let checked =
                FinalMergeExec::try_new(Arc::clone(&merge.input), merge.columns.clone(), merge.min_dist, merge.strict)?
                    .with_expected_rows(Some(rows));
            Ok(Transformed::yes(Arc::new(checked)))
        })
        .data()
    }

    fn name(&self) -> &str {
        "expect_merge_rows"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::physical_plan::empty::EmptyExec;
    use genomics_interval_kernels::two_phase_merge::merge_schema;
    use genomics_interval_kernels::types::Cols;

    #[test]
    fn merge_over_an_unknown_input_is_an_error() {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let input = Arc::new(EmptyExec::new(merge_schema(&cols)));
        let merge = Arc::new(FinalMergeExec::try_new(input, cols, 0, true).unwrap());
        let err = ExpectMergeRows.optimize(merge, &ConfigOptions::new()).unwrap_err().to_string();
        assert!(err.contains("not known"), "{err}");
    }
}
