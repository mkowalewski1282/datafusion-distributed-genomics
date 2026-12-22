//! datafusion-distributed runner for the benchmark tool, and the coordinator of its query.
//!
//! Runs ONE scenario on Parquet data on the workers of `DFD_WORKERS` and prints ONE JSON line to
//! stdout, the protocol of the benchmark harness (`bench::Report` of genomics-interval-kernels),
//! the same as `bench_client` of ballista-genomics.
//!
//! Result mode `count`: the result stays with the tasks, every task returns one row with its row
//! count, and the client adds them up. The time runs from sending the query to the end of the stream
//! of these rows; the result is nowhere afterwards. Planning (in this process), the connections to
//! the workers and, after the last row, the metrics every worker sends when its task ends are inside
//! the time.
//!
//! Exit codes: 0 - success, 1 - execution error, 2 - bad arguments or environment.

use std::time::Instant;

use datafusion::error::Result;
use datafusion_distributed_genomics::session::{coordinator_context, run_summary, worker_urls};
use genomics_interval_kernels::distributed::bench::{
    Report, peak_rss_bytes, reset_peak_rss, scenario_from_flags,
};
use genomics_interval_kernels::distributed::cli::{optional, parse_flags, required};
use genomics_interval_kernels::distributed::config::target_partitions;
use genomics_interval_kernels::distributed::dist_options::{DistOptions, ResultMode, result_mode_from_cli};
use genomics_interval_kernels::distributed::dist_udtf::remove_issued_index_dirs;
use genomics_interval_kernels::distributed::scenario::Scenario;
use genomics_interval_kernels::types::DistOp;
use url::Url;

const USAGE: &str = "usage:
  dfd_bench_client --op overlap --left <PATH> --right <PATH> [--cols <contig,start,end>]
                   --result-mode count
  PATH: a Parquet file or a directory of them.
  Default --cols: contig,pos_start,pos_end (databio-8p datasets).
  Environment: DFD_WORKERS (http://HOST:PORT,...), BIO_TARGET_PARTITIONS (the number of tasks, >= 2,
  default 4), BIO_INDEX_MODE (shared|local), BIO_OVERLAP_INDEX_SIDE (smaller|right), BIO_INDEX_DIR.";

struct Run {
    scenario: Scenario,
    options: DistOptions,
    workers: Vec<Url>,
    tasks: usize,
}

fn parse(args: &[String]) -> std::result::Result<Run, String> {
    let flags = parse_flags(args, &["--op", "--left", "--right", "--cols", "--result-mode"], &[])?;
    let name: String = required(&flags, "--op")?;
    let op = DistOp::from_cli(&name).ok_or_else(|| format!("unknown operation: {name}"))?;
    if op != DistOp::Overlap {
        return Err(format!("{name} is not supported yet"));
    }
    let mode = optional::<String>(&flags, "--result-mode")?.unwrap_or_else(|| "full".into());
    match result_mode_from_cli(&mode) {
        Some((ResultMode::Count, _)) => {}
        Some(_) => return Err(format!("--result-mode {mode} is not supported yet")),
        None => return Err(format!("unknown result mode: {mode}")),
    }
    Ok(Run {
        scenario: scenario_from_flags(op, &flags)?,
        options: DistOptions::from_env()?.with_result_mode(ResultMode::Count),
        workers: worker_urls()?,
        tasks: target_partitions()?,
    })
}

async fn run(run: Run) -> Result<Report> {
    let mode = run.options.result_mode;
    let ctx = coordinator_context(run.workers, run.options)?;
    reset_peak_rss()?;
    let t0 = Instant::now();
    let totals = run_summary(&ctx, &run.scenario, run.tasks, t0).await?;
    let total = t0.elapsed();
    Ok(Report::of_summary(run.scenario.op, mode, &totals, total, run.tasks, peak_rss_bytes()?))
}

/// Logs on stderr only when `RUST_LOG` is set (stdout is the protocol, and by default stderr should
/// contain only the error message).
fn init_logging() {
    if std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .init();
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Parsing ONLY first (exit code 2), then running (exit code 1).
    let parsed = parse(&args).unwrap_or_else(|e| {
        eprintln!("error: {e}\n{USAGE}");
        std::process::exit(2);
    });
    init_logging();
    let report = run(parsed).await;
    // The query has finished: its index file is no longer needed.
    remove_issued_index_dirs();
    match report {
        Ok(report) => println!("{}", report.to_json()),
        Err(e) => {
            eprintln!("dfd_bench_client: {e}");
            std::process::exit(1);
        }
    }
}
