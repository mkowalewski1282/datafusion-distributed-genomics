//! datafusion-distributed runner for the benchmark tool, and the coordinator of its query.
//!
//! Runs ONE scenario on Parquet data on the workers of `DFD_WORKERS` and prints ONE JSON line to
//! stdout, the protocol of the benchmark harness (`bench::Report` of genomics-interval-kernels),
//! the same as `bench_client` of ballista-genomics.
//!
//! The time runs from sending the query to the end of the stream it returns. Planning (in this
//! process), the connections to the workers and, after the last row, the metrics every worker sends
//! when its task ends are inside the time. What the client has then depends on `--result-mode`:
//! - `full` (the default): the whole result, held in memory; its checksum is computed after the
//!   clock, `--output` writes it to a Parquet file. For tests that compare every row;
//! - `count`, `checksum`: the number of rows (and the checksum). The result stays with the tasks:
//!   every task of the last phase returns one row with its row count (and partial checksum), the
//!   client adds them up, and the result is nowhere afterwards;
//! - `parquet`: the number of rows; the result is in the closed Parquet files of `--parquet-dir` (an
//!   existing, empty directory), one per task of the last phase. `sync` after the clock writes them
//!   to the disk, its time is `extra.sync_s`.
//!
//! The last phase of merge is one task and runs in this process.
//!
//! `--checksum FILE --op OP` computes only the checksum of a Parquet file in the normalized schema;
//! `--explain-analyze FILE` runs the query and writes its plan with the metrics of every node
//! instead of measuring; `--version-info` prints the versions and settings of this build.
//!
//! Exit codes: 0 - success, 1 - execution error, 2 - bad arguments or environment.

use std::time::Instant;

use datafusion::error::Result;
use datafusion_distributed::DistributedConfig;
use datafusion_distributed_genomics::session::{
    coordinator_context, explain_analyze, run_full, run_summary, worker_urls,
};
use genomics_interval_kernels::distributed::bench::{
    Report, checksum_file, kernels_source, parquet_dir, peak_rss_bytes, reset_peak_rss, scenario_from_flags,
    sync_files,
};
use genomics_interval_kernels::distributed::cli::{optional, parse_flags, required};
use genomics_interval_kernels::distributed::config::target_partitions;
use genomics_interval_kernels::distributed::dist_options::{DistOptions, ResultMode, result_mode_from_cli};
use genomics_interval_kernels::distributed::dist_udtf::remove_issued_index_dirs;
use genomics_interval_kernels::distributed::scenario::Scenario;
use genomics_interval_kernels::types::DistOp;
use url::Url;

const USAGE: &str = "usage:
  dfd_bench_client --op <overlap|nearest|coverage|merge|subtract> --left <PATH> [--right <PATH>]
                   [--cols <contig,start,end>] [--result-mode <full|count|checksum|parquet>]
                   [--output <FILE.parquet>] [--parquet-dir <DIR>] [--explain-analyze <FILE.txt>]
  dfd_bench_client --op <OPERATION> --checksum <FILE.parquet>
  dfd_bench_client --version-info
  PATH: a Parquet file or a directory of them; --right for operations other than merge.
  Default --cols: contig,pos_start,pos_end (databio-8p datasets).
  --result-mode: full (default) - the whole result to the client, for tests: a task that panics is not
  noticed in this mode; count / checksum - the row count
  (and the checksum) of what every task computed; parquet - every task writes its part of the result
  to its own file in --parquet-dir (an existing, empty directory).
  --output: write the result of mode full to a Parquet file.
  --checksum: checksum of a file in the normalized schema, without running an operation.
  --explain-analyze: write the plan with the metrics of its nodes to a file instead of measuring;
  stdout: {\"explain_bytes\": N}.
  Environment: DFD_WORKERS (http://HOST:PORT,...), BIO_TARGET_PARTITIONS (the number of tasks, >= 2,
  default 4), BIO_INDEX_MODE (shared|local|broadcast), BIO_OVERLAP_INDEX_SIDE (smaller|right),
  BIO_INDEX_DIR.";

struct Query {
    scenario: Scenario,
    options: DistOptions,
    workers: Vec<Url>,
    tasks: usize,
}

enum Mode {
    Run { query: Query, output: Option<String> },
    Explain { query: Query, file: String },
    Checksum { op: DistOp, file: String },
    VersionInfo,
}

const FLAGS: [&str; 9] = [
    "--op", "--left", "--right", "--cols", "--result-mode", "--output", "--parquet-dir", "--explain-analyze",
    "--checksum",
];

fn parse(args: &[String]) -> std::result::Result<Mode, String> {
    let flags = parse_flags(args, &FLAGS, &["--version-info"])?;
    let alone = |flag: &str, allowed: &[&str]| match FLAGS
        .iter()
        .find(|f| **f != flag && !allowed.contains(f) && flags.contains_key(**f))
    {
        Some(other) => Err(format!("{flag} cannot be combined with {other}")),
        None => Ok(()),
    };
    if flags.contains_key("--version-info") {
        alone("--version-info", &[])?;
        // Read by every session, also the one `version_info` asks for the settings.
        target_partitions()?;
        return Ok(Mode::VersionInfo);
    }
    let name: String = required(&flags, "--op")?;
    let op = DistOp::from_cli(&name).ok_or_else(|| format!("unknown operation: {name}"))?;
    if let Some(file) = optional::<String>(&flags, "--checksum")? {
        alone("--checksum", &["--op"])?;
        return Ok(Mode::Checksum { op, file });
    }
    let mode = match optional::<String>(&flags, "--result-mode")? {
        None => ResultMode::Full,
        Some(name) => match result_mode_from_cli(&name) {
            Some((ResultMode::Stream, _)) => {
                return Err(format!("--result-mode {name}: this engine does not deliver the result as a stream"));
            }
            Some((mode, _)) => mode,
            None => return Err(format!("unknown result mode: {name}")),
        },
    };
    let mut options = DistOptions::from_env()?.with_result_mode(mode);
    if let Some(dir) = parquet_dir(&flags, mode)? {
        options = options.with_parquet_dir(dir);
    }
    options.validate().map_err(|e| e.to_string())?;
    let query = Query {
        scenario: scenario_from_flags(op, &flags)?,
        options,
        workers: worker_urls()?,
        tasks: target_partitions()?,
    };
    let output = optional::<String>(&flags, "--output")?;
    if output.is_some() && mode.returns_summary() {
        return Err(format!("--result-mode {} cannot be combined with --output", mode.as_str()));
    }
    match optional::<String>(&flags, "--explain-analyze")? {
        Some(_) if output.is_some() => Err("--explain-analyze cannot be combined with --output".into()),
        Some(file) => Ok(Mode::Explain { query, file }),
        None => Ok(Mode::Run { query, output }),
    }
}

async fn run(query: Query, output: Option<&str>) -> Result<Report> {
    let Query { scenario, options, workers, tasks } = query;
    let mode = options.result_mode;
    let ctx = coordinator_context(workers, options)?;
    reset_peak_rss()?;
    let t0 = Instant::now();
    if mode == ResultMode::Full {
        return run_full(&ctx, &scenario, tasks, t0, output).await;
    }
    let totals = run_summary(&ctx, &scenario, tasks, t0).await?;
    let total = t0.elapsed();
    let report = Report::of_summary(scenario.op, mode, &totals, total, tasks, peak_rss_bytes()?);
    let sync_s = if mode == ResultMode::Parquet { Some(sync_files()?) } else { None };
    Ok(Report { sync_s, ..report })
}

async fn explain(query: Query, file: &str) -> Result<usize> {
    let Query { scenario, options, workers, tasks } = query;
    let sql = if options.result_mode.returns_summary() { scenario.result_mode_sql() } else { scenario.sql() };
    let ctx = coordinator_context(workers, options)?;
    let text = explain_analyze(&ctx, &scenario, &sql, tasks).await?;
    std::fs::write(file, &text)?;
    Ok(text.len())
}

/// The settings are read from a session as the queries get it, not from constants.
fn version_info() -> Result<String> {
    let options = DistOptions::from_lookup(|_| None).map_err(datafusion::error::DataFusionError::Configuration)?;
    let state = coordinator_context(Vec::new(), options)?.state();
    let settings = DistributedConfig::from_session_config(state.config())?;
    Ok(format!(
        "{{\"datafusion_distributed\": \"{}\", \"datafusion\": \"{}\", \"compression\": \"{}\", \
         \"coitrees_variant\": \"{}\", \"kernels_source\": \"{}\"}}",
        env!("DFD_LOCK_VERSION"),
        datafusion::DATAFUSION_VERSION,
        settings.compression,
        genomics_interval_kernels::COITREE_VARIANT,
        kernels_source(env!("KERNELS_LOCK_SOURCE")),
    ))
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
    let mode = parse(&args).unwrap_or_else(|e| {
        eprintln!("error: {e}\n{USAGE}");
        std::process::exit(2);
    });
    init_logging();
    let line = match mode {
        Mode::Run { query, output } => run(query, output.as_deref()).await.map(|report| report.to_json()),
        Mode::Explain { query, file } => {
            explain(query, &file).await.map(|bytes| format!("{{\"explain_bytes\": {bytes}}}"))
        }
        Mode::Checksum { op, file } => checksum_file(op, &file)
            .await
            .map(|c| format!("{{\"rows\": {}, \"checksum\": \"{}\"}}", c.rows(), c.hex())),
        Mode::VersionInfo => version_info(),
    };
    // The query has finished: its index file is no longer needed.
    remove_issued_index_dirs();
    match line {
        Ok(line) => println!("{line}"),
        Err(e) => {
            eprintln!("dfd_bench_client: {e}");
            std::process::exit(1);
        }
    }
}
