//! The interval operations of polars-bio (overlap, nearest, coverage, merge, subtract) distributed
//! with datafusion-distributed, on the kernels of genomics-interval-kernels.
//!
//! datafusion-distributed is a library, not a server: the client's process is the coordinator (it
//! plans the query, sends every task its plan and combines what the tasks return), and the workers
//! are gRPC servers that run the tasks. This crate holds only what belongs to
//! datafusion-distributed; the options of a query, the table functions, the split of the input, the
//! codecs and the kernels are shared with ballista-genomics.
//!
//! Module map:
//! - `broadcast`   - index mode `broadcast`: the index built by one task and sent to the others
//! - `session`     - the coordinator's session, a worker, running a query of the result modes
//! - `connections` - one connection per worker, wide enough for the tasks it runs
//! - `handlers`    - the number of tasks, the input of every task, the worker of every task
//! - `merge_rows`  - the input rows merge must count (a missing task of its first phase)
//! - `plan_check`  - a query must run on the workers, in exactly the planned number of tasks

pub mod broadcast;
pub mod connections;
pub mod handlers;
pub mod merge_rows;
pub mod plan_check;
pub mod session;
