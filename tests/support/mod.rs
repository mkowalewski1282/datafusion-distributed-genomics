//! Workers in the test process and the scenarios of the tests.

// Every test binary uses its own part of this module.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::common::runtime::JoinSet;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, exec_err};
use datafusion::execution::{SendableRecordBatchStream, SessionStateBuilder, TaskContext};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, execute_stream};
use datafusion::prelude::SessionContext;
use datafusion_distributed::{
    DistributedExt, DistributedTaskContext, Worker, WorkerPlanRewriteEvent, WorkerPlanRewriteEventResponse,
    WorkerQueryContext,
};
use datafusion_distributed_genomics::session::{worker, worker_session};
use futures::{StreamExt, TryStreamExt};
use genomics_interval_kernels::distributed::config::bio_session_config;
use genomics_interval_kernels::distributed::dist_options::DistOptions;
use genomics_interval_kernels::distributed::dist_payload::{DistOp, DistOpCodec};
use genomics_interval_kernels::distributed::dist_udtf::DistTableFunction;
use genomics_interval_kernels::distributed::scenario::Scenario;
use genomics_interval_kernels::datafusion_bio_function_ranges::BioSessionExt;
use genomics_interval_kernels::index_build::IndexBuildExec;
use genomics_interval_kernels::types::{IndexMode, ResultMode};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use url::Url;

/// `BIO_TARGET_PARTITIONS` is not set in the tests: its default.
pub const TASKS: usize = genomics_interval_kernels::distributed::config::DEFAULT_TARGET_PARTITIONS;

/// Workers in this process, each with its own gRPC server; dropping it stops them.
pub struct Workers {
    urls: Vec<Url>,
    _servers: JoinSet<()>,
}

impl Workers {
    pub fn urls(&self) -> Vec<Url> {
        self.urls.clone()
    }
}

pub async fn start_workers(n: usize) -> Workers {
    serve(n, worker).await
}

/// Workers on which the second task (index 1) of every stage fails after the first batch of its
/// part of the probe input.
pub async fn start_failing_workers(n: usize, failure: Failure) -> Workers {
    serve(n, || {
        Worker::from_session_builder(move |ctx: WorkerQueryContext| async move {
            let state = worker_session(ctx).await?;
            let rewrite = move |event: WorkerPlanRewriteEvent<'_>| fail_second_task(event, failure);
            Ok(SessionStateBuilder::new_from_existing(state)
                .with_distributed_worker_plan_rewrite_handler(rewrite)
                .build())
        })
    })
    .await
}

fn fail_second_task(event: WorkerPlanRewriteEvent<'_>, failure: Failure) -> Result<WorkerPlanRewriteEventResponse> {
    let task = event.session_config.get_extension::<DistributedTaskContext>().unwrap();
    if task.task_index != 1 {
        return Ok(WorkerPlanRewriteEventResponse::new(event.plan));
    }
    let plan = event.plan.transform_down(|node| {
        if !node.children().is_empty() {
            return Ok(Transformed::no(node));
        }
        Ok(Transformed::yes(Arc::new(FailingScan { scan: node, batches: 1, failure }) as Arc<dyn ExecutionPlan>))
    });
    Ok(WorkerPlanRewriteEventResponse::new(plan.data()?))
}

#[derive(Debug, Clone, Copy)]
pub enum Failure {
    Panic,
    Error,
}

/// The leaf of a task that gives its first `batches` batches and then fails.
#[derive(Debug)]
struct FailingScan {
    scan: Arc<dyn ExecutionPlan>,
    batches: usize,
    failure: Failure,
}

impl DisplayAs for FailingScan {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailingScan: {:?}", self.failure)
    }
}

impl ExecutionPlan for FailingScan {
    fn name(&self) -> &str {
        "FailingScan"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.scan.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(self: Arc<Self>, _children: Vec<Arc<dyn ExecutionPlan>>) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let failure = self.failure;
        let end = futures::stream::once(async move {
            match failure {
                Failure::Panic => panic!("a test panic in a task"),
                Failure::Error => exec_err!("the disk of the worker is gone"),
            }
        });
        let batches = self.scan.execute(partition, context)?.take(self.batches).chain(end);
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.scan.schema(), batches)))
    }
}

async fn serve(n: usize, worker: impl Fn() -> Worker) -> Workers {
    let mut urls = Vec::new();
    let mut servers = JoinSet::new();
    for _ in 0..n {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        urls.push(Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap());
        let worker = worker();
        servers.spawn(async move {
            Server::builder()
                .add_service(worker.into_worker_server())
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
                .unwrap();
        });
    }
    Workers { urls, _servers: servers }
}

/// Workers on which building the index in index mode `broadcast` fails before its first chunk.
pub async fn start_workers_without_index(n: usize, failure: Failure) -> Workers {
    serve(n, || {
        Worker::from_session_builder(move |ctx: WorkerQueryContext| async move {
            let state = worker_session(ctx).await?;
            let rewrite = move |event: WorkerPlanRewriteEvent<'_>| {
                let plan = event.plan.transform_down(|node| {
                    if !node.is::<IndexBuildExec>() {
                        return Ok(Transformed::no(node));
                    }
                    let failing = FailingScan { scan: node, batches: 0, failure };
                    Ok(Transformed::yes(Arc::new(failing) as Arc<dyn ExecutionPlan>))
                });
                Ok(WorkerPlanRewriteEventResponse::new(plan.data()?))
            };
            Ok(SessionStateBuilder::new_from_existing(state)
                .with_distributed_worker_plan_rewrite_handler(rewrite)
                .build())
        })
    })
    .await
}

pub fn options(index_dir: &Path, mode: ResultMode) -> DistOptions {
    let mut options = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(mode);
    options.index_dir = index_dir.to_path_buf();
    options
}

/// `options` in index mode `broadcast`.
pub fn broadcast(options: DistOptions) -> DistOptions {
    DistOptions { index_mode: IndexMode::Broadcast, ..options }
}

pub fn overlap(left: &str, right: &str) -> Scenario {
    scenario(DistOp::Overlap, left, right)
}

pub fn merge(table: &str) -> Scenario {
    scenario(DistOp::Merge, table, table)
}

pub fn scenario(op: DistOp, left: &str, right: &str) -> Scenario {
    let right = (op != DistOp::Merge).then(|| right.to_string());
    Scenario { op, left: left.to_string(), right, cols: ["contig", "pos_start", "pos_end"].map(String::from) }
}

/// A Parquet directory with `rows` intervals of one contig, sorted by position and apart from each other:
/// every one of them is a row of the result of merge.
pub fn sorted_table(dir: &Path, rows: usize) -> String {
    let starts = || (0..rows as i32).map(|i| i * 100);
    let batch = RecordBatch::try_from_iter([
        ("contig", Arc::new(StringArray::from(vec!["chr1"; rows])) as _),
        ("pos_start", Arc::new(Int32Array::from_iter_values(starts())) as _),
        ("pos_end", Arc::new(Int32Array::from_iter_values(starts().map(|start| start + 50))) as _),
    ])
    .unwrap();
    std::fs::create_dir_all(dir).unwrap();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(dir.join("part-0.parquet")).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    dir.to_string_lossy().into_owned()
}

/// The number of result rows of the scenario computed in this process, without the distributed
/// planner: the same table function in a plain bio session.
pub async fn local_rows(scenario: &Scenario, index_dir: &Path) -> u64 {
    let ctx = SessionContext::new_with_bio(bio_session_config());
    for op in DistOp::ALL {
        let function = DistTableFunction::new(op, options(index_dir, ResultMode::Full));
        ctx.register_udtf(op.udtf_name(), Arc::new(function));
    }
    let plan = ctx.sql(&scenario.sql()).await.unwrap().create_physical_plan().await.unwrap();
    let batches: Vec<_> = execute_stream(plan, ctx.task_ctx()).unwrap().try_collect().await.unwrap();
    batches.iter().map(|batch| batch.num_rows() as u64).sum()
}
